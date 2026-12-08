"""On a real card: alternating samplers must not keep taking memory (D3_TEST_GPU=1)."""

import gc
import os

import pytest
import torch

from teacher.engine import SynthesisRequest
from teacher.tests.test_engine import make_engine

pytestmark = pytest.mark.skipif(
    os.environ.get("D3_TEST_GPU") != "1" or not torch.cuda.is_available(), reason="needs a CUDA card"
)


def test_alternating_samplers_does_not_grow_the_cards_memory():
    engine = make_engine()
    engine.model.to("cuda")
    engine.model.audio_decoder.to("cuda")
    engine.codec.to("cuda")
    allocated = []
    for epsilon in (None, 1e-3) * 4:
        engine.synthesize(SynthesisRequest(text="hello there", max_new_tokens=4, epsilon_cutoff=epsilon))
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        allocated.append(torch.cuda.memory_allocated())

    # Both samplers have their graphs after the second request; nothing more is taken after that.
    assert max(allocated[2:]) - allocated[1] < 1 * 2**20, [a / 2**20 for a in allocated]
