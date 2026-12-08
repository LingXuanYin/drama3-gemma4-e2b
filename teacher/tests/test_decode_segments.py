"""The codec decoder runs in segments, each with left context, and the segments must add up to
the whole decode. Fish's real Decoder class is used at a narrow width (the receptive field does
not depend on the width) with the Drama 3 codec's rates, and random weights."""

from types import SimpleNamespace

import pytest
import torch

from fish_speech.models.dac.modded_dac import Decoder
from teacher.engine import (
    CODEC_POSITIONS_PER_FRAME,
    DECODE_CONTEXT_FRAMES,
    DECODE_SEGMENT_FRAMES,
    decode_codes,
    decode_in_segments,
)

LATENT_DIM = 8
CHANNELS = 32
RATES = [8, 8, 4, 2]
SAMPLES_PER_STEP = 8 * 8 * 4 * 2
SEGMENT = DECODE_SEGMENT_FRAMES * CODEC_POSITIONS_PER_FRAME
CONTEXT = DECODE_CONTEXT_FRAMES * CODEC_POSITIONS_PER_FRAME
TOLERANCE = 1e-6


def causal_decoder() -> Decoder:
    torch.manual_seed(0)
    return Decoder(LATENT_DIM, CHANNELS, RATES, causal=True).eval()


def latents_for(steps: int, batch: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(steps)
    return torch.randn(batch, LATENT_DIM, steps, generator=generator)


@pytest.mark.parametrize(
    "steps",
    [CODEC_POSITIONS_PER_FRAME, SEGMENT - 1, SEGMENT, SEGMENT + 1, 3 * SEGMENT + 1],
)
def test_the_segments_add_up_to_the_whole_decode(steps):
    decoder = causal_decoder()
    latents = latents_for(steps)
    with torch.no_grad():
        whole = decoder(latents)
        segmented = decode_in_segments(decoder, latents, segment_steps=SEGMENT, context_steps=CONTEXT)

    assert segmented.shape == (2, 1, steps * SAMPLES_PER_STEP)
    assert whole.std().item() > 1e-2  # the tolerance means something only if the output is not ~0
    assert (segmented - whole).abs().max().item() <= TOLERANCE


def test_without_context_the_later_segments_drift_from_the_whole_decode():
    decoder = causal_decoder()
    latents = latents_for(3 * SEGMENT)
    with torch.no_grad():
        whole = decoder(latents)
        segmented = decode_in_segments(decoder, latents, segment_steps=SEGMENT, context_steps=0)

    assert (segmented - whole).abs().max().item() > 1e-3


class TableQuantizer:
    """decode() maps each frame's first code to a latent vector and repeats it over the frame's
    steps; it counts its calls."""

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(1)
        self.table = torch.randn(16, LATENT_DIM, generator=generator)
        self.calls = 0

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        frames = self.table[indices[:, 0]].transpose(1, 2)  # [B, LATENT_DIM, frames]
        return frames.repeat_interleave(CODEC_POSITIONS_PER_FRAME, dim=-1)


def test_decode_codes_computes_the_latents_once_and_decodes_them_in_segments():
    decoder = causal_decoder()
    quantizer = TableQuantizer()
    codec = SimpleNamespace(quantizer=quantizer, decoder=decoder)
    frames = 3 * DECODE_SEGMENT_FRAMES + 5
    codes = torch.randint(0, 16, (2, 9, frames), generator=torch.Generator().manual_seed(2))

    with torch.no_grad():
        whole = decoder(quantizer.decode(codes))
        quantizer.calls = 0
        audio = decode_codes(codec, codes)

    assert quantizer.calls == 1
    assert audio.shape == (2, 1, frames * CODEC_POSITIONS_PER_FRAME * SAMPLES_PER_STEP)
    assert (audio - whole).abs().max().item() <= TOLERANCE
