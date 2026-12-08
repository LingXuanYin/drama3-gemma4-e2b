"""Drama 3 prompts in the native formats of the report's Appendix B (Figures 11-14).

build_native_prompt is fish's build_drama3_prompt with two more opt-in layouts: system, the text of the
system turn's instruction, and infill, the suffix-prefix-middle layout of Figure 14. With neither it writes
fish's rows exactly (test_native_formats.py checks that). The separator format needs no prompt change:
the decoder may emit <|audio_separator|> between segments (teacher/batch_decode.py).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from fish_speech.models.text2semantic.errors import InvalidInputError
from fish_speech.models.text2semantic.fish_omni import generate as fish_generate
from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig

FIM_INSTRUCTION = (
    "fill in the missing part of the speech; the suffix follows <|fim_suffix|> and the prefix follows <|fim_prefix|>"
)
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
AUDIO_SEPARATOR = "<|audio_separator|>"


@dataclass(frozen=True)
class Infill:
    """The codes kept on either side of the span to generate: prefix [codebooks, a] comes before it,
    suffix [codebooks, F - b] after it. frames_hint is the optional length of the new span, in frames."""

    prefix: torch.Tensor
    suffix: torch.Tensor
    frames_hint: int | None = None


def check_codes(codes: torch.Tensor, location: str, config: FishOmniConfig, *, allow_empty: bool = False) -> None:
    """Integer codes [codebooks, frames]; frames >= 1 unless allow_empty; every value in the codebook."""
    num_codebooks = config.audio_decoder.num_codebooks
    codebook_size = config.audio_decoder.vocab_size
    if (
        codes.dtype.is_floating_point
        or codes.dtype == torch.bool
        or codes.ndim != 2
        or codes.shape[0] != num_codebooks
        or (codes.shape[1] == 0 and not allow_empty)
    ):
        minimum = 0 if allow_empty else 1
        raise InvalidInputError(
            f"{location}: codes must be integer [{num_codebooks}, frames >= {minimum}]; "
            f"got {codes.dtype} {tuple(codes.shape)}"
        )
    if codes.numel() and (codes.min() < 0 or codes.max() >= codebook_size):
        raise InvalidInputError(f"{location}: codes must be in [0, {codebook_size})")


def cut_infill(
    codes: torch.Tensor,
    prefix_frames: int,
    suffix_frames: int,
    frames_hint: int | None,
    config: FishOmniConfig,
) -> Infill:
    """Source codes [codebooks, F] cut into prefix = codes[:, :a] and suffix = codes[:, b:], 0 <= a <= b <= F."""
    check_codes(codes, "infill source", config)
    frames = codes.shape[1]
    if not 0 <= prefix_frames <= suffix_frames <= frames:
        raise InvalidInputError(
            f"infill needs 0 <= prefix_frames <= suffix_frames <= {frames}; got {prefix_frames} and {suffix_frames}"
        )
    codes = codes.to(dtype=torch.long)
    return Infill(codes[:, :prefix_frames], codes[:, suffix_frames:], frames_hint)


def _speaker_tag_first(transcript: str) -> str:
    """A reference transcript's tag must follow "Text: " directly; leading white space moves behind it."""
    tagged = fish_generate.with_speaker_tag(transcript)
    body = tagged.lstrip(fish_generate.UNICODE_WHITE_SPACE)
    tag = fish_generate.SPEAKER_TAG_PATTERN.match(body)
    leading = tagged[: len(tagged) - len(body)]
    return tag.group(0) + leading + body[tag.end() :]


def _single_token(tokenizer, literal: str) -> None:
    """The infill markers must each be one token, the id the tokenizer gives the token itself."""
    if tokenizer.encode(literal).ids != [tokenizer.token_to_id(literal)]:
        raise ValueError(f"tokenizer/config mismatch: {literal} is not one token")


def _no_infill_markers(value: str, location: str) -> None:
    """The infill markers are written by the infill layout only; in caller text they would inject one."""
    for marker in (FIM_PREFIX, FIM_SUFFIX):
        if marker in value:
            raise InvalidInputError(f"{location}: {marker} is written by the prompt builder")


def build_native_prompt(
    text: str,
    tokenizer,
    config: FishOmniConfig,
    prompt_texts: Sequence[str] = (),
    prompt_tokens: Sequence[torch.Tensor] = (),
    history: Sequence[tuple[str, torch.Tensor]] = (),
    *,
    system: str | None = None,
    infill: Infill | None = None,
) -> torch.Tensor:
    """CPU int64 rows [rows, 1 + num_codebooks] for fish's layout, as build_drama3_prompt writes them.

    system replaces the instruction text of the system turn; reference blocks still follow it.
    infill writes the Figure 14 layout instead: the system turn is FIM_INSTRUCTION, and the user turn is the
    text, then the suffix audio after FIM_SUFFIX, then the prefix audio after FIM_PREFIX. It takes no
    references, history or system text, since the figure has none. Text rows are [token, 0..0]; audio rows
    are [c0 + semantic_start, c0..cN-1].
    """
    num_codebooks = config.audio_decoder.num_codebooks
    codebook_size = config.audio_decoder.vocab_size
    for token, expected in (
        ("<|semantic:0|>", config.semantic_start_token_id),
        (f"<|semantic:{codebook_size - 1}|>", config.semantic_end_token_id),
        ("<|im_end|>", config.eos_token_id),
    ):
        if tokenizer.token_to_id(token) != expected:
            raise ValueError(f"tokenizer/config mismatch for {token}")
    if len(prompt_texts) != len(prompt_tokens):
        raise InvalidInputError("every reference needs both a transcript and codes")
    fish_generate.validate_drama3_text(text, "text")
    if system is not None:
        fish_generate.validate_drama3_text(system, "system")
        _no_infill_markers(system, "system")
    if infill is not None:
        if prompt_tokens or history or system is not None:
            raise InvalidInputError("infill takes no references, previous takes or system text")
        if infill.frames_hint is not None and (
            isinstance(infill.frames_hint, bool) or not isinstance(infill.frames_hint, int) or infill.frames_hint < 0
        ):
            raise InvalidInputError(f"frames_hint must be a non-negative integer or null; got {infill.frames_hint!r}")
        _no_infill_markers(text, "text")
        check_codes(infill.prefix, "infill prefix", config, allow_empty=True)
        check_codes(infill.suffix, "infill suffix", config, allow_empty=True)
        _single_token(tokenizer, FIM_PREFIX)
        _single_token(tokenizer, FIM_SUFFIX)

    if infill is None:
        instruction = system
        if instruction is None:
            instruction = fish_generate.DRAMA3_REFERENCE_INSTRUCTION if prompt_tokens else fish_generate.DRAMA3_TTS_INSTRUCTION
    else:
        instruction = FIM_INSTRUCTION
    segments: list[str | torch.Tensor] = ["<|im_start|>system\n", instruction]

    for index, (transcript, codes) in enumerate(zip(prompt_texts, prompt_tokens), 1):
        location = f"reference {index}"
        fish_generate.validate_drama3_text(transcript, location)
        check_codes(codes, location, config)
        segments += [f"\n\n[Reference {index}]\nText: {_speaker_tag_first(transcript)}\nSpeech: ", codes]
    segments.append(fish_generate.DRAMA3_MESSAGE_END)
    for index, (turn_text, codes) in enumerate(history, 1):
        location = f"history {index}"
        fish_generate.validate_drama3_text(turn_text, location)
        check_codes(codes, location, config)
        segments += [
            "<|im_start|>user\n",
            turn_text if system is not None else fish_generate.with_speaker_tag(turn_text),
            fish_generate.DRAMA3_MESSAGE_END,
            fish_generate.DRAMA3_GENERATION_START,
            codes,
            fish_generate.DRAMA3_MESSAGE_END,
        ]

    if infill is None:
        segments += [
            "<|im_start|>user\n",
            # With a system text the request writes its own lines, as Figure 13's "Name: line" script has no speaker tag.
            text if system is not None else fish_generate.with_speaker_tag(text),
            fish_generate.DRAMA3_MESSAGE_END,
            fish_generate.DRAMA3_GENERATION_START,
        ]
    else:
        hint = "" if infill.frames_hint is None else f" [audio tokens: {infill.frames_hint}]"
        segments += [
            "<|im_start|>user\n",
            # One segment up to the marker: the text's tail and the newline tokenize as they would in one string.
            fish_generate.with_speaker_tag(text) + hint + "\n" + FIM_SUFFIX,
            infill.suffix,
            FIM_PREFIX,
            infill.prefix,
            fish_generate.DRAMA3_MESSAGE_END,
            fish_generate.DRAMA3_GENERATION_START,
        ]

    rows = []
    for segment in segments:
        if isinstance(segment, str):
            ids = torch.tensor(tokenizer.encode(segment).ids, dtype=torch.long)
            text_rows = torch.zeros((len(ids), 1 + num_codebooks), dtype=torch.long)
            text_rows[:, 0] = ids
            rows.append(text_rows)
        else:
            codes = segment.to(device="cpu", dtype=torch.long)
            main = codes[:1] + config.semantic_start_token_id
            rows.append(torch.cat((main, codes)).T)
    rows = torch.cat(rows)
    if len(rows) > fish_generate.DRAMA3_MAX_PROMPT_ROWS:
        raise fish_generate.Drama3PromptTooLongError(
            f"prompt has {len(rows)} rows; at most {fish_generate.DRAMA3_MAX_PROMPT_ROWS}"
        )
    return rows
