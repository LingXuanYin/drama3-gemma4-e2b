"""蒸馏 loss 的外部行为：手算的小例子给出的总和、计数和均值。"""

import math

import pytest
import torch

from student import loss
from teacher import teacher_forced as tf
from teacher.check_teacher_forced import fake_engine
from teacher.tests.test_teacher_forced import greedy, prompt_of, reference_codes


def sample(*, length=2, frames=0, num_codebooks=10, cols=3, vocab=8, **parts):
    """一条样本的全部输入。默认彼此一致（hidden 相同，两边的 main 和 codebook 相同，码全为 0），
    各项都是 0；测试只传关心的那一项。"""
    inputs = dict(
        student_hidden=torch.ones(length, 4),
        teacher_hidden=torch.ones(length, 4),
        student_main=torch.zeros(frames + 1, cols),
        teacher_main=torch.zeros(frames + 1, cols),
        student_codebook=torch.zeros(frames, num_codebooks - 1, vocab),
        codes=torch.zeros(num_codebooks, frames, dtype=torch.long),
    )
    inputs.update(parts)
    return loss.sample_sums(**inputs)


def test_counts_depend_only_on_length_frames_and_codebooks():
    assert loss.counts_of(7, 3, 10) == loss.Counts(hidden=7, code0=4, codebook=27)
    assert loss.counts_of(5, 0, 10) == loss.Counts(hidden=5, code0=1, codebook=0)


def test_hidden_term_is_one_minus_cosine_over_every_row():
    # 每一行的 cos 都是 1 / √2
    teacher = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    student = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    sums, counts = sample(length=2, student_hidden=student, teacher_hidden=teacher)
    assert counts.hidden == 2
    means = loss.means(sums, counts)
    assert means["cos"] == pytest.approx(1 / math.sqrt(2))
    assert means["hidden"] == pytest.approx(1 - 1 / math.sqrt(2))


def test_code0_term_is_kl_from_teacher_to_student_and_covers_the_row_after_the_last_frame():
    # 第 0 行两边相同；第 1 行是最后一帧之后的那一行：教师 [.5, .5]，学生 [.9, .1]。
    # KL(教师 ‖ 学生) = ln(5/3)；反过来算是 0.9 ln9 − ln5 ≈ 0.368，二者不同。
    teacher_main = torch.zeros(2, 2)
    student_main = torch.tensor([[0.0, 0.0], [math.log(9), 0.0]])
    sums, counts = sample(frames=1, cols=2, student_main=student_main, teacher_main=teacher_main)
    assert counts.code0 == 2
    assert float(sums.code0) == pytest.approx(math.log(5 / 3))
    assert loss.means(sums, counts)["code0"] == pytest.approx(math.log(5 / 3) / 2)


def test_codebook_term_scores_code_j_plus_1_of_frame_k_over_the_full_width():
    # N - 1 = 3 与 T = 2 不相等：下标写错，要么形状对不上，要么标签对不上
    codes = torch.tensor([[0, 1], [2, 3], [4, 0], [1, 2]])  # [N, T]
    labels = torch.tensor([[2, 4, 1], [3, 0, 2]])  # labels[k, j] = codes[j + 1, k]
    # 每个位置的 logits 在峰上是 ln2、其余为 0：峰的概率 1/3，其余四列各 1/6。
    # 峰就是标签时 CE = ln3，否则 CE = ln6。只有 (k=1, j=2) 的峰错开了一列。
    peak = labels.clone()
    peak[1, 2] = 3
    student_codebook = torch.zeros(2, 3, 5).scatter_(-1, peak[..., None], math.log(2))
    sums, counts = sample(
        frames=2, num_codebooks=4, cols=3, vocab=5, codes=codes, student_codebook=student_codebook
    )
    means = loss.means(sums, counts)
    assert counts.codebook == 6
    assert float(sums.codebook) == pytest.approx(5 * math.log(3) + math.log(6))
    assert means["codebook_match"] == pytest.approx(5 / 6)
    assert means["residual_over"] == 0.0


def test_codebook_term_uses_the_full_width_and_counts_labels_at_or_above_1024():
    # 头宽 1030，标签 1025 超过 1024：CE 要在全宽上算，argmax 也要选得中它
    codes = torch.tensor([[0], [1025]])
    logits = torch.zeros(1, 1, 1030)
    logits[0, 0, 1025] = 1.0  # 标签的概率是 e / (e + 1029)
    sums, counts = sample(frames=1, num_codebooks=2, vocab=1030, codes=codes, student_codebook=logits)
    means = loss.means(sums, counts)
    assert means["codebook"] == pytest.approx(math.log(1029 + math.e) - 1)  # -ln(e / (e + 1029))
    assert means["codebook_match"] == 1.0
    assert means["residual_over"] == 1.0


def test_zero_frames_leaves_the_codebook_terms_at_zero_without_nan():
    sums, counts = sample(frames=0, num_codebooks=10)
    assert counts == loss.Counts(hidden=2, code0=1, codebook=0)
    values = loss.means(sums, counts)
    assert all(math.isfinite(value) for value in values.values())
    assert values["codebook"] == values["codebook_match"] == values["residual_over"] == 0.0
    assert torch.isfinite(loss.total_loss(sums, counts))


def test_inputs_that_do_not_line_up_are_refused():
    with pytest.raises(ValueError):
        sample(frames=2, student_main=torch.zeros(2, 3))  # T = 2 需要 T + 1 = 3 行


def test_summed_parts_give_the_mean_over_all_their_elements_and_the_window_denominator():
    orthogonal, counts_a = sample(
        length=2, student_hidden=torch.tensor([[1.0, 0, 0, 0]] * 2), teacher_hidden=torch.tensor([[0.0, 1, 0, 0]] * 2)
    )  # cos 为 0：两行，1 − cos 的和是 2
    same, counts_b = sample(length=3)  # cos 为 1：三行，和是 0
    window = counts_a + counts_b
    assert window == loss.Counts(hidden=5, code0=2, codebook=0)
    assert loss.means(orthogonal + same, window)["hidden"] == pytest.approx(2 / 5)
    # 训练时的分母：单条的总和 ÷ 整个窗口的计数
    assert float(loss.total_loss(orthogonal, window, weights=(1.0, 0.0, 0.0))) == pytest.approx(2 / 5)
    assert float(loss.total_loss(same, window, weights=(1.0, 0.0, 0.0))) == pytest.approx(0.0)


def test_weights_scale_each_term_and_the_default_is_one_one_one():
    # 码头输出为 0、V = 8：每个 CE 都是 ln8；KL 为 0；hidden 的 cos 为 0，1 − cos = 1
    sums, counts = sample(
        length=2,
        frames=1,
        student_hidden=torch.tensor([[1.0, 0, 0, 0]] * 2),
        teacher_hidden=torch.tensor([[0.0, 1, 0, 0]] * 2),
    )
    values = loss.means(sums, counts)
    assert values["hidden"] == pytest.approx(1.0)
    assert values["code0"] == pytest.approx(0.0, abs=1e-6)
    assert values["codebook"] == pytest.approx(math.log(8))
    assert float(loss.total_loss(sums, counts)) == pytest.approx(1 + math.log(8))
    assert float(loss.total_loss(sums, counts, weights=(2.0, 0.0, 0.5))) == pytest.approx(2 + 0.5 * math.log(8))


def test_each_row_is_compared_with_the_teacher_row_at_its_position():
    # 逐行与同位置的教师行比较，不是先平均再比：学生两行对调后，每行都与教师的另一行正交，1 − cos 之和为 2
    teacher = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    aligned, _ = sample(length=2, student_hidden=teacher.clone(), teacher_hidden=teacher)
    assert float(aligned.hidden) == pytest.approx(0.0, abs=1e-6)
    swapped, _ = sample(length=2, student_hidden=teacher.flip(0), teacher_hidden=teacher)
    assert float(swapped.hidden) == pytest.approx(2.0)


# ---- 对位：假教师（tiny 模型）的 greedy 生成，教师 target 与一条“学生”的输出 ----


def teacher_sequence(model, text, max_new=30):
    """model 上一条 greedy 生成：(prompt, codes [N, T])。seed 8 的 tiny 模型生成 12 帧后出 eos。"""
    prompt = prompt_of(model, text, references=[("ab", reference_codes(model, 5, seed=1))])
    frames, _ = greedy(model, prompt, max_new)
    return prompt, frames[:, 1:].T.contiguous()


def student_terms(model, prompt, codes, targets, student_hidden):
    """学生 hidden 经教师的头得到 main 与 codebook，再和教师 target 一起算各项的均值。"""
    main, codebook = tf.heads_from_hidden(model, student_hidden, prompt, codes)
    sums, counts = loss.sample_sums(
        student_hidden=student_hidden,
        teacher_hidden=targets.hidden,
        student_main=main,
        teacher_main=targets.main_logits,
        student_codebook=codebook,
        codes=codes,
    )
    return loss.means(sums, counts), counts


@pytest.mark.parametrize("seed, frames", [(8, 12), (5, 0)])  # seed 5 的 greedy 在第一帧就出 eos
def test_teacher_as_its_own_student_matches_on_every_term(seed, frames):
    model = fake_engine(seed=seed, head_width=8).model
    prompt, codes = teacher_sequence(model, "hello")
    assert codes.shape[1] == frames
    targets = tf.forward_targets(model, prompt, codes)

    values, counts = student_terms(model, prompt, codes, targets, targets.hidden)

    assert counts.hidden == targets.hidden.shape[0] and counts.code0 == frames + 1
    assert counts.codebook == 9 * frames
    assert values["cos"] == pytest.approx(1.0, abs=1e-5)
    assert values["hidden"] == pytest.approx(0.0, abs=1e-5)
    assert values["code0"] == pytest.approx(0.0, abs=1e-5)
    assert values["code0_match"] == 1.0
    assert values["residual_over"] == 0.0
    if frames:
        assert values["codebook_match"] == 1.0  # 贪心的码就是 argmax（与 test_teacher_forced 的 argmax 测试一致）
    else:
        assert values["codebook"] == 0.0 and values["codebook_match"] == 0.0


def test_a_hidden_one_row_off_is_worse_on_every_term():
    model = fake_engine(seed=8, head_width=8).model
    prompt, codes = teacher_sequence(model, "hello")
    targets = tf.forward_targets(model, prompt, codes)
    aligned, _ = student_terms(model, prompt, codes, targets, targets.hidden)
    shifted = torch.roll(targets.hidden, shifts=1, dims=0)  # 第 r 行拿到的是第 r - 1 行的 hidden
    off, _ = student_terms(model, prompt, codes, targets, shifted)

    # 测得（seed 8，12 帧）：cos 0.22，hidden 0.78，code0 KL 0.16，code0 一致 0.08，codebook 一致 0.81
    assert off["cos"] < 0.5 and off["hidden"] > 0.5
    assert off["code0"] > 0.05 and off["code0_match"] < 0.5
    assert off["codebook_match"] < 0.9
    # codebook 的 CE 变化小：这一行错位只升 0.034 nat（1.596 → 1.630）。另测过三个 seed、两段长度的
    # 结构性错位（整行错位、置换、零隐藏态）：都只升 0.01–0.05 nat，所以这一项几乎不依赖 hidden。
    # teacher_forced 的文档说第 j + 1 个头读标签帧的 code 0..j，这大概是它主要的信息来源（未单独验证）。
    # 小噪声（0.1）反而让 CE 降 0.0004–0.0008，因此只断言结构性错位后 CE 变大。
    assert off["codebook"] > aligned["codebook"]


# ---- 梯度 ----


def test_each_term_backprops_to_the_student_hidden_with_a_finite_nonzero_gradient():
    # 学生 hidden 错一行：三项各自的梯度都要有限且非零（对齐点上 hidden 和 KL 的梯度本来就是 0）
    model = fake_engine(seed=8, head_width=8).model
    prompt, codes = teacher_sequence(model, "hello")
    targets = tf.forward_targets(model, prompt, codes)
    for weights in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), loss.TERM_WEIGHTS]:
        student_hidden = torch.roll(targets.hidden, shifts=1, dims=0).clone().requires_grad_(True)
        main, codebook = tf.heads_from_hidden(model, student_hidden, prompt, codes)
        sums, counts = loss.sample_sums(
            student_hidden=student_hidden,
            teacher_hidden=targets.hidden,
            student_main=main,
            teacher_main=targets.main_logits,
            student_codebook=codebook,
            codes=codes,
        )
        loss.total_loss(sums, counts, weights=weights).backward()
        assert torch.isfinite(student_hidden.grad).all()
        assert student_hidden.grad.abs().sum() > 0


def test_bf16_inputs_give_fp32_sums_close_to_fp32_and_a_gradient_in_the_input_dtype():
    # 真实的 target 在 GPU 上是 bf16：所有输入都转成 bf16，结果仍是 fp32，数值与 fp32 接近
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(3, 4, generator=gen) + 0.5
    teacher_hidden = torch.randn(3, 4, generator=gen)
    main = torch.randn(3, 3, generator=gen)
    teacher_main = main.roll(1, 0)
    codebook = torch.randn(2, 9, 8, generator=gen)
    full, counts = sample(
        length=3, frames=2, student_hidden=hidden, teacher_hidden=teacher_hidden,
        student_main=main, teacher_main=teacher_main, student_codebook=codebook,
    )
    leaf = hidden.to(torch.bfloat16).requires_grad_(True)
    low, low_counts = sample(
        length=3, frames=2, student_hidden=leaf, teacher_hidden=teacher_hidden.to(torch.bfloat16),
        student_main=main.to(torch.bfloat16), teacher_main=teacher_main.to(torch.bfloat16),
        student_codebook=codebook.to(torch.bfloat16),
    )
    assert low.hidden.dtype == low.codebook.dtype == torch.float32
    assert low_counts == counts
    expected, got = loss.means(full, counts), loss.means(low, low_counts)
    for name in ("hidden", "code0", "codebook"):
        assert got[name] == pytest.approx(expected[name], rel=2e-2, abs=2e-2)
    loss.total_loss(low, low_counts, weights=(1.0, 0.0, 0.0)).backward()
    assert leaf.grad.dtype == torch.bfloat16
    assert torch.isfinite(leaf.grad.float()).all() and leaf.grad.float().abs().sum() > 0


def test_per_sample_backward_accumulates_to_the_gradient_of_the_whole_window():
    # 一个假教师，三条样本（T = 12、T = 7、T = 0），各自的 L 不同；学生 hidden = 教师 hidden @ W，W 为共享参数
    model = fake_engine(seed=8, head_width=8).model
    cases = [teacher_sequence(model, "hello"), teacher_sequence(model, "a longer sentence", max_new=7)]
    empty_prompt = prompt_of(model, "hi", references=[("ab", reference_codes(model, 5, seed=1))])
    cases.append((empty_prompt, torch.zeros(10, 0, dtype=torch.long)))  # 零帧：只有 code 0 与 hidden 有计数
    assert [codes.shape[1] for _, codes in cases] == [12, 7, 0]
    targets = [tf.forward_targets(model, prompt, codes) for prompt, codes in cases]
    width = targets[0].hidden.shape[1]
    gen = torch.Generator().manual_seed(0)
    weight = (torch.eye(width) + 0.05 * torch.randn(width, width, generator=gen)).requires_grad_(True)
    weights = (0.5, 2.0, 1.5)  # 非默认权重，确认权重也按窗口分母走

    def sample_of(index):
        prompt, codes = cases[index]
        student_hidden = targets[index].hidden @ weight
        main, codebook = tf.heads_from_hidden(model, student_hidden, prompt, codes)
        return loss.sample_sums(
            student_hidden=student_hidden,
            teacher_hidden=targets[index].hidden,
            student_main=main,
            teacher_main=targets[index].main_logits,
            student_codebook=codebook,
            codes=codes,
        )

    built = [sample_of(index) for index in range(3)]
    window = built[0][1] + built[1][1] + built[2][1]
    whole_sums = built[0][0] + built[1][0] + built[2][0]
    loss.total_loss(whole_sums, window, weights=weights).backward()
    whole = weight.grad.clone()

    weight.grad = None
    for index in range(3):
        sums, _ = sample_of(index)
        loss.total_loss(sums, window, weights=weights).backward()
    accumulated = weight.grad.clone()

    assert whole.abs().sum() > 0
    torch.testing.assert_close(accumulated, whole, rtol=1e-4, atol=1e-6)
