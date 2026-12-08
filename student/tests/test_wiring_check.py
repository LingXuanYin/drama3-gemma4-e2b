"""接线自检（student/wiring_check.py）与输入拼装（student/inputs.py）的外部行为。

教师是 teacher/tests/fake_checkpoint.py 的小号假教师；假 checkpoint 没有 codec.pth，也没有认得特殊 token 的
tokenizer，所以 codec 由测试替身给出（只替换加载 codec 这一步），tokenizer.json 在测试目录里换成认得三个特殊 token 的。
码本下标的测试要 vq_backbone_codebooks = 1 的模型，假 checkpoint 是 0，所以用 test_engine 的 make_engine 建内存模型。
"""

import json

import numpy as np
import pytest
import soundfile as sf
import torch
from tokenizers import Tokenizer, models
from torch import nn

from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt
from student import wiring_check
from student.inputs import training_inputs
from teacher.tests.fake_checkpoint import build_fake_checkpoint, write_checkpoint
from teacher.tests.test_engine import HOP, HEAD_WIDTH, NUM_CODEBOOKS, CharTokenizer, FakeDecoder, FakeQuantizer, make_engine

ABILITIES = ("voice_cloning", "multi_speaker", "point_tag", "continuation_editing")
SAMPLE_RATE = 16000


class FakeCodec(nn.Module):
    """假 codec：参考音频每 HOP 个样本一帧，码 = (帧号 + 码本号) 对头宽取余；解码用 test_engine 的假 quantizer 和 decoder。"""

    sample_rate = SAMPLE_RATE

    def __init__(self, width: int, codebooks: int) -> None:
        super().__init__()
        self.width = width
        self.codebooks = codebooks
        self.quantizer = FakeQuantizer()
        self.decoder = FakeDecoder()

    def encode(self, audio: torch.Tensor, lengths: torch.Tensor):
        frames = -(-audio.shape[-1] // HOP)
        frame = torch.arange(frames)
        book = torch.arange(self.codebooks)[:, None]
        return ((frame + book) % self.width)[None].long(), lengths


@pytest.fixture(scope="module")
def fake_teacher(tmp_path_factory):
    """小号教师 checkpoint 的目录和它的 config。"""
    fake = build_fake_checkpoint(seed=7, dtype=torch.float32, variant="v1")
    directory = write_checkpoint(tmp_path_factory.mktemp("teacher"), fake.tensors, fake.config)
    config = fake.config
    vocab = {
        "[UNK]": 0,
        "<|semantic:0|>": config["semantic_start_token_id"],
        "<|semantic:7|>": config["semantic_end_token_id"],
        "<|im_end|>": config["eos_token_id"],
    }
    Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]")).save(str(directory / "tokenizer.json"))
    return directory, config


@pytest.fixture
def fake_codec(monkeypatch, fake_teacher):
    _, config = fake_teacher
    width = config["audio_decoder_config"]["vocab_size"]
    books = config["audio_decoder_config"]["num_codebooks"]
    monkeypatch.setattr(wiring_check, "load_codec", lambda path, device, dtype: FakeCodec(width, books))


@pytest.fixture(scope="module")
def reference_audio(tmp_path_factory):
    directory = tmp_path_factory.mktemp("audio")
    t = np.arange(SAMPLE_RATE // 4) / SAMPLE_RATE
    voice = directory / "voice.wav"
    other = directory / "other.wav"
    sf.write(voice, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SAMPLE_RATE)
    sf.write(other, (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), SAMPLE_RATE)
    return voice, other


@pytest.fixture
def four_requests(reference_audio):
    voice, other = reference_audio
    ref = {"audio_path": str(voice), "text": "reference text"}
    return [
        {"id": "clone", "ability": "voice_cloning", "text": "hello there", "references": [ref], "previous_takes": [], "max_new_tokens": 6},
        {
            "id": "multi",
            "ability": "multi_speaker",
            "text": "<|speaker:0|>hi<|speaker:1|>yo",
            "references": [ref, {"audio_path": str(other), "text": "<|speaker:1|>other"}],
            "previous_takes": [],
            "max_new_tokens": 6,
        },
        {"id": "tag", "ability": "point_tag", "text": "well [laughs] yes", "references": [ref], "previous_takes": [], "max_new_tokens": 6},
        {"id": "edit", "ability": "continuation_editing", "text": "again please", "references": [ref], "previous_takes": [ref], "max_new_tokens": 6},
    ]


def _run_main(tmp_path, teacher_dir, requests, *extra_args):
    requests_path = tmp_path / "requests.json"
    requests_path.write_text(json.dumps(requests, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    code = wiring_check.main(
        [
            "--checkpoint", str(teacher_dir),
            "--requests", str(requests_path),
            "--out", str(out),
            "--device", "cpu",
            *extra_args,
        ]
    )
    return code, json.loads((out / "wiring_check.json").read_text(encoding="utf-8"))


def test_a_missing_ability_is_refused_before_the_teacher_loads(tmp_path, monkeypatch):
    loads = []
    monkeypatch.setattr(wiring_check, "load_teacher", lambda *args, **kwargs: loads.append(args))
    requests = [
        {"id": ability, "ability": ability, "text": "hi", "references": [], "previous_takes": [], "max_new_tokens": 4}
        for ability in ABILITIES
        if ability != "point_tag"
    ]
    requests_path = tmp_path / "requests.json"
    requests_path.write_text(json.dumps(requests), encoding="utf-8")

    with pytest.raises(ValueError, match="point_tag"):
        wiring_check.main(
            [
                "--checkpoint", str(tmp_path),
                "--requests", str(requests_path),
                "--out", str(tmp_path / "out"),
                "--device", "cpu",
            ]
        )
    assert loads == []


def test_the_passthrough_student_matches_the_teacher_on_all_four_abilities(
    tmp_path, fake_teacher, fake_codec, four_requests
):
    teacher_dir, _ = fake_teacher
    code, result = _run_main(tmp_path, teacher_dir, four_requests)

    assert code == 0
    assert result["complete"] is True and result["pass"] is True
    assert [record["ability"] for record in result["requests"]] == list(ABILITIES)
    assert all(record["frames_equal"] for record in result["requests"])
    assert all(record["inputs"]["pass"] for record in result["requests"])


def test_the_two_negative_controls_are_caught_on_every_request(tmp_path, fake_teacher, fake_codec, four_requests):
    teacher_dir, _ = fake_teacher
    _, result = _run_main(tmp_path, teacher_dir, four_requests)

    for record in result["requests"]:
        assert record["controls"]["shifted_input"]["caught"] is True
        assert record["controls"]["no_final_norm"]["caught"] is True


def test_the_teacher_is_loaded_once_for_all_requests(tmp_path, fake_teacher, fake_codec, four_requests, monkeypatch):
    teacher_dir, _ = fake_teacher
    real_load = wiring_check.load_teacher
    loads = []

    def counting_load(*args, **kwargs):
        loads.append(args)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(wiring_check, "load_teacher", counting_load)
    _run_main(tmp_path, teacher_dir, four_requests)
    assert len(loads) == 1


def test_a_tolerance_no_difference_can_meet_fails_the_check_and_prints_it(
    tmp_path, fake_teacher, fake_codec, four_requests, capsys
):
    teacher_dir, _ = fake_teacher
    code, result = _run_main(tmp_path, teacher_dir, four_requests, "--tol", "-1")

    assert code == 1
    assert result["pass"] is False
    assert "总结论：不过" in capsys.readouterr().out


def test_each_request_is_written_as_it_finishes(tmp_path, fake_teacher, fake_codec, four_requests):
    teacher_dir, _ = fake_teacher
    broken = dict(four_requests[1], references=[{"audio_path": str(tmp_path / "missing.wav"), "text": "x"}])
    requests = [four_requests[0], broken, *four_requests[2:]]

    with pytest.raises(Exception):
        _run_main(tmp_path, teacher_dir, requests)
    partial = json.loads((tmp_path / "out" / "wiring_check.json").read_text(encoding="utf-8"))
    assert [record["id"] for record in partial["requests"]] == ["clone"]
    assert partial["complete"] is False and partial["pass"] is False


def test_training_inputs_follow_the_hand_formula_and_a_wrong_codebook_row_is_refused():
    engine = make_engine(tokenizer=CharTokenizer())
    model = engine.model
    assert model.config.audio_decoder.vq_backbone_codebooks == 1  # 公式 (embed + 码本1) / √2
    prompt = build_drama3_prompt(
        "hi there", engine.tokenizer, model.config, ["ref"], [torch.arange(NUM_CODEBOOKS * 2).reshape(NUM_CODEBOOKS, 2) % HEAD_WIDTH]
    )
    gen = torch.Generator().manual_seed(4)
    codes = torch.randint(0, HEAD_WIDTH, (NUM_CODEBOOKS, 5), generator=gen)

    inputs = training_inputs(model, prompt, codes)
    assert inputs.shape == (prompt.shape[0] + 5, model.config.text.hidden_size)
    assert wiring_check.check_inputs(model, prompt, codes)["pass"] is True
    wrong = wiring_check.check_inputs(model, prompt, codes, codebook_row=lambda i, c: (i + 1) * HEAD_WIDTH + c)
    assert wrong["pass"] is False
