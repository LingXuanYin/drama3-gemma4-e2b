"""音频探测：读得出的帧数和时长；0 帧或太短（没有可打分的内容）和读不出的文件要分开。"""

from __future__ import annotations

import pytest

from d3eval.audio import EmptyAudio, UnreadableAudio, frame_count, is_empty_audio, require_audio
from tests.support import make_empty_wav_bytes, make_wav_bytes


def test_frame_count_of_a_normal_wav(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(make_wav_bytes(tag=1, n_samples=1600))
    assert frame_count(path) == 1600


def test_empty_wav_has_zero_frames_and_is_not_unreadable(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(make_empty_wav_bytes())
    assert frame_count(path) == 0


@pytest.mark.parametrize("payload", [b"", b"this is not audio at all"])
def test_unreadable_file_raises_unreadable(tmp_path, payload):
    path = tmp_path / "bad.wav"
    path.write_bytes(payload)
    with pytest.raises(UnreadableAudio):
        frame_count(path)


def test_require_audio_separates_empty_from_unreadable(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(make_empty_wav_bytes())
    with pytest.raises(EmptyAudio):
        require_audio(empty)

    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"junk")
    with pytest.raises(UnreadableAudio):
        require_audio(bad)

    ok = tmp_path / "ok.wav"
    ok.write_bytes(make_wav_bytes(tag=1))
    require_audio(ok)  # no exception


def test_clip_shorter_than_the_minimum_is_empty_for_scoring(tmp_path):
    short = tmp_path / "short.wav"
    short.write_bytes(make_wav_bytes(tag=1, n_samples=1200, sample_rate=24000))  # 50 ms
    assert frame_count(short) == 1200
    assert is_empty_audio(short)
    with pytest.raises(EmptyAudio):
        require_audio(short)


def test_clip_at_the_minimum_length_is_scorable(tmp_path):
    at_minimum = tmp_path / "min.wav"
    at_minimum.write_bytes(make_wav_bytes(tag=1, n_samples=2400, sample_rate=24000))  # exactly 100 ms
    assert not is_empty_audio(at_minimum)
    require_audio(at_minimum)  # no exception
