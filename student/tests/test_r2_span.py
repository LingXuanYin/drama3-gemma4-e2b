"""R2：生成帧输入的跨度掩码。"""
import pytest
import torch

from student.tests.test_v2_input import _make_v2_adapter
from student.tests.tiny import random_decoder
from student.trainer import TrainConfig, span_mask
from teacher.tests.test_engine import tiny_config


def _runs(mask):
    runs, start = [], None
    for i, value in enumerate(mask.tolist() + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    return runs


def test_span_mask_covers_ratio_of_frames_in_long_spans_and_never_the_prompt():
    torch.manual_seed(0)
    for _ in range(20):
        mask = span_mask(prompt_rows=50, length=250, ratio=0.45, lo=8, hi=16)
        assert not mask[:50].any()
        assert 0.45 * 200 - 1 <= int(mask.sum()) <= 0.45 * 200 + 16
        for start, end in _runs(mask):
            assert end - start >= 8 or end == 250  # 只有末尾截断的段可以短于最短跨度


def test_span_mask_short_utterance_still_masks_something():
    torch.manual_seed(0)
    mask = span_mask(prompt_rows=10, length=15, ratio=0.45, lo=8, hi=16)
    assert not mask[:10].any() and mask[10:].any()


def test_span_mask_config_is_checked():
    with pytest.raises(ValueError):
        TrainConfig(total_steps=10, warmup_steps=1, span_mask=(1.5, 8, 16))
    with pytest.raises(ValueError):
        TrainConfig(total_steps=10, warmup_steps=1, span_mask=(0.4, 16, 8))


def test_adapter_zeroes_only_masked_audio_rows():
    config = tiny_config()
    decoder = random_decoder(0, torch.float64)
    adapter, text_ids, _ = _make_v2_adapter(config, decoder.config, dtype=torch.float32, buffer_dtype=torch.float32)
    sem = config.semantic_start_token_id + 1
    rows = torch.tensor([[[text_ids[0], 0, 0], [text_ids[1], 0, 0], [sem, 1, 2], [sem, 3, 4]]])
    mask = torch.tensor([[False, True, True, False]])  # 文本行被标了也不掩
    clean_e, clean_p = adapter(rows)
    e, p = adapter(rows, None, mask)
    assert torch.equal(e[0, 1], clean_e[0, 1])
    assert torch.equal(e[0, 2], torch.zeros_like(e[0, 2]))
    assert torch.equal(e[0, 3], clean_e[0, 3])
    assert torch.equal(p, clean_p)  # PLE 保留
