"""R1：var_mse_split 的归一和输入小表的参数组。"""
import torch
from torch import nn

from student import loss
from student.trainer import TABLES


def _sums(student_hidden, teacher_hidden, audio_rows, hidden_var):
    L, H = teacher_hidden.shape
    T = 2
    C, N, V = 8, 3, 5
    return loss.sample_sums(
        student_hidden=student_hidden,
        teacher_hidden=teacher_hidden,
        student_main=torch.zeros(T + 1, C),
        teacher_main=torch.zeros(T + 1, C),
        student_codebook=torch.zeros(T, N - 1, V),
        codes=torch.zeros(N, T, dtype=torch.long),
        hidden_mode="var_mse_split",
        prompt_rows=L - T,
        hidden_var=hidden_var,
        audio_rows=audio_rows,
    )


def test_each_row_kind_is_normalised_by_its_own_variance():
    teacher = torch.zeros(4, 3)
    student = torch.zeros(4, 3)
    student[0, 0] = 2.0  # 文本行误差 4，方差 4 -> 1
    student[3, 0] = 1.0  # 音频行误差 1，方差 0.5 -> 2
    audio = torch.tensor([False, False, True, True])
    sums, counts = _sums(student, teacher, audio, (4.0, 0.5))
    assert torch.isclose(sums.hidden, torch.tensor(3.0))
    assert counts.hidden == 4  # 全部 L 行都计数


def test_split_mode_requires_audio_rows():
    teacher = torch.zeros(4, 3)
    try:
        _sums(teacher, teacher, None, (1.0, 1.0))
    except ValueError:
        return
    raise AssertionError("missing audio_rows must be rejected")


def test_table_names_match_adapter_parameters():
    adapter = nn.Module()
    adapter.c0_delta = nn.Embedding(4, 2)
    adapter.ctrl_embed = nn.Parameter(torch.zeros(2, 2))
    adapter.c0_proj = nn.Linear(2, 2)
    picked = [n for n, _ in adapter.named_parameters() if n.rsplit(".", 1)[0].endswith(TABLES) or n.endswith(TABLES)]
    assert sorted(picked) == ["c0_delta.weight", "ctrl_embed"]
