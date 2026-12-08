"""什么都不学的基线（student/baselines.py）的外部行为：手造三条样本，按公式手算三个数，和函数的结果对。

手算的依据（语义段是 4、5、6，两端都含；码本词表 V = 3，段宽与词表宽相同，同真配置）：
- 训练集 A、B 的文字行 hidden 是 [1, 0]、[2, 0]，均值 [1.5, 0]；音频行是 [0, 1]、[0, 3]、[0, 2]，均值 [0, 2]；
- 训练集每行的 main 分布都是均匀的，所以 code0 的边缘分布是均匀的；
- code 1 在训练集上的码是 1, 1, 0：计数 [1, 2, 0]，加一平滑后 [2, 3, 1] / 6；验证集 C 的 code 1 是 2, 1。
"""

import hashlib
import math
from types import SimpleNamespace

import pytest
import torch

from student.baselines import trivial_baseline
from student.data import Sample

SEMANTIC = range(4, 7)  # 语义段 4、5、6（两端都含）
VOCAB = 3  # 码本词表宽度，与段宽相同


class Stub:
    """TargetSet 的最小替身：有 entries（带 id），按下标取样本。"""

    def __init__(self, samples):
        self.entries = [SimpleNamespace(id=f"s{i}") for i in range(len(samples))]
        self._samples = samples

    def __getitem__(self, index):
        return self._samples[index]


def make_sample(prompt, codes, hidden, logits) -> Sample:
    return Sample(
        prompt=torch.tensor(prompt, dtype=torch.long),
        codes=torch.tensor(codes, dtype=torch.long),
        hidden=torch.tensor(hidden, dtype=torch.float32),
        main_logits=torch.tensor(logits, dtype=torch.float32),
    )


TRAIN_A = make_sample(
    prompt=[[1, 0, 0]],  # 一行文字，主 token 1
    codes=[[0, 2], [1, 1]],  # 两帧：主 token 4 和 6（都在语义段内）；code 1 是 1、1
    hidden=[[1, 0], [0, 1], [0, 3]],
    logits=[[0, 0, 0, 0]] * 3,
)
TRAIN_B = make_sample(
    prompt=[[2, 0, 0]],
    codes=[[1], [0]],  # 一帧，主 token 5；code 1 是 0
    hidden=[[2, 0], [0, 2]],
    logits=[[0, 0, 0, 0]] * 2,
)
VAL_C = make_sample(
    prompt=[[3, 0, 0]],
    codes=[[2, 0], [2, 1]],  # 两帧：主 token 6 和 4；code 1 是 2、1
    hidden=[[1, 1], [0, 4], [0, 1]],
    logits=[[math.log(2), 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
)


def test_the_three_numbers_and_the_code_match_are_the_hand_computed_ones():
    result = trivial_baseline(
        Stub([TRAIN_A, TRAIN_B, VAL_C]), train_idx=[0, 1], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB
    )
    # 验证集 3 行的 cos：1/√2（文字行）、1、1（音频行）
    assert result["cos"] == pytest.approx((1 / math.sqrt(2) + 1 + 1) / 3, abs=1e-6)
    # KL(p ‖ 均匀)：只有第 0 行非均匀，p = [0.4, 0.2, 0.2, 0.2]
    assert result["code0"] == pytest.approx((0.4 * math.log(1.6) + 0.6 * math.log(0.8)) / 3, abs=1e-6)
    # 验证集 code 1 的 CE：−ln(1/6) 与 −ln(1/2)
    assert result["codebook"] == pytest.approx((math.log(6) + math.log(2)) / 2, abs=1e-6)
    # 训练集最常见的码是 1；验证集 2 个码里命中 1 个
    assert result["codebook_match"] == pytest.approx(0.5)


def test_a_train_set_over_the_cap_keeps_the_samples_with_the_smallest_id_digests():
    stub = Stub([TRAIN_A, TRAIN_B, VAL_C])
    digest = lambda index: hashlib.sha256(f"s{index}".encode("utf-8")).digest()
    kept = min([0, 1], key=digest)  # 上限是 1：按 id 的 sha256 排序取前面的
    capped = trivial_baseline(stub, train_idx=[0, 1], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB, max_samples=1)
    alone = trivial_baseline(stub, train_idx=[kept], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB)
    full = trivial_baseline(stub, train_idx=[0, 1], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB)
    assert capped == pytest.approx(alone)
    assert capped != pytest.approx(full)  # 上限确实生效了：码频率只来自留下的那一条


def test_no_main_logits_recomputes_identical_baseline_from_main_weight():
    weight = torch.tensor([[1.0, -0.5], [0.0, 0.25], [-0.5, 1.0], [0.5, 0.5]], dtype=torch.float32)

    def with_stored(s: Sample) -> Sample:
        p = int(s.prompt.shape[0])
        logits = torch.nn.functional.linear(s.hidden[p - 1 :], weight)
        return Sample(prompt=s.prompt, codes=s.codes, hidden=s.hidden, main_logits=logits)

    def lean(s: Sample) -> Sample:
        return Sample(prompt=s.prompt, codes=s.codes, hidden=s.hidden, main_logits=None)

    stored_res = trivial_baseline(
        Stub([with_stored(TRAIN_A), with_stored(TRAIN_B), with_stored(VAL_C)]),
        train_idx=[0, 1], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB,
    )
    lean_res = trivial_baseline(
        Stub([lean(TRAIN_A), lean(TRAIN_B), lean(VAL_C)]),
        train_idx=[0, 1], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB, main_weight=weight,
    )
    assert lean_res == pytest.approx(stored_res, abs=1e-6)
    with pytest.raises(ValueError, match="main_weight"):
        trivial_baseline(Stub([lean(TRAIN_A), lean(TRAIN_B), lean(VAL_C)]), train_idx=[0, 1], val_idx=[2], semantic=SEMANTIC, codebook_size=VOCAB)
