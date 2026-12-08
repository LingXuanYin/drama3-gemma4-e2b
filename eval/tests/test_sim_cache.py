"""CachedSim bookkeeping with a fake official model (no WavLM): each prompt embedded once, prefetch order kept."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
import torch

from d3eval.sim import CachedSim


class FakeOfficial:
    def __init__(self):
        self.loads, self.embeds = [], 0

    def load_pair_audio(self, path, *, first):
        self.loads.append((str(path), first))
        x, _ = sf.read(path, dtype="float32")
        return torch.from_numpy(x).unsqueeze(0)

    def embed_audio(self, wav):
        self.embeds += 1
        return torch.stack([wav.mean(), wav.std(), wav.abs().max()]).unsqueeze(0)

    @staticmethod
    def cosine_of(a, b):
        return float(torch.nn.functional.cosine_similarity(a, b).item())


def _wav(path, seed):
    sf.write(path, np.random.default_rng(seed).standard_normal(16000).astype(np.float32) * 0.1, 16000)
    return path


def test_each_prompt_is_embedded_once_and_values_match_the_uncached_ones(tmp_path):
    gens = [_wav(tmp_path / f"g{k}.wav", k) for k in range(5)]
    prompts = [_wav(tmp_path / f"p{k}.wav", 10 + k) for k in range(2)]
    pairs = [(g, prompts[k % 2]) for k, g in enumerate(gens)]
    fake = FakeOfficial()
    scorer = CachedSim(fake, workers=2, lookahead=2)
    scorer.prefetch(pairs)
    got = [scorer.score(g, p) for g, p in pairs]
    scorer.close()
    plain = FakeOfficial()
    want = [plain.cosine_of(plain.embed_audio(plain.load_pair_audio(g, first=True)),
                            plain.embed_audio(plain.load_pair_audio(p, first=False))) for g, p in pairs]
    assert got == pytest.approx(want, abs=0)
    assert fake.embeds == len(gens) + len(prompts)
    assert sorted(fake.loads).count((str(prompts[0]), False)) == 1


def test_works_without_prefetch_and_checks_empty_audio(tmp_path):
    from d3eval.audio import EmptyAudio

    g, p = _wav(tmp_path / "g.wav", 1), _wav(tmp_path / "p.wav", 2)
    sf.write(tmp_path / "empty.wav", np.zeros(0, dtype=np.float32), 16000)
    scorer = CachedSim(FakeOfficial())
    assert -1.0 <= scorer(g, p) <= 1.0
    with pytest.raises(EmptyAudio):
        scorer.score(tmp_path / "empty.wav", p)
    scorer.close()
