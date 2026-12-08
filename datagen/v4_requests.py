"""V4 teacher-synthesis requests (2026-12-07, agy msg_9881f7be84a0): the gaps of the V3 audit, with the line banks in
datagen/banks_v4 (written for V4; check.py there checks them against the scene3 eval lines).

    python -m datagen.v4_requests build --from RUN [--from RUN2 ...] --out DIR [--seed 0] [--counts kind=N,...] [--banks DIR]
                                        [--ref-root-as /content/work/a3-run ...]
    python -m datagen.v4_requests chain --out DIR --hist-run RUN [--hist-run RUN2 ...] --into DIR2
    python -m datagen.v4_requests pack --run RUN [--run RUN2 ...] --out D:/drama3_data/v4/corpus_encoded.tar.zst

build and chain are scene3_gaps' (same files: requests.jsonl, scene_hist_pending.json, manifest.json; chain fills
previous_takes of every kind with history). pack writes one tar.zst of what training needs from the generated runs, no wav:
<run name>/requests.jsonl, results.jsonl, run.json, codes/*.npy, and ref_codes/*.npy when RUN/ref_codes exists, plus
manifest.json (runs, file counts). Every kind (--counts, defaults in DEFAULT_COUNTS):

  dialect          a pure Sichuan, Cantonese or Northeastern bank line (1-3 lines, no dialect tag; the cue is a manner);
                   no line mined from other data. QC "signal".
  lang_whole       a whole English, Japanese or Korean line with the name pair [中文名|line-language name]. QC "signal".
  lang_inline      a Chinese line with words of en/ja/ko/fr/es/de wrapped in their language tag. QC "signal".
  polyphone        a bank sentence built around a polyphonic character (meta.polyphone: char, pinyin), sometimes after a chat
                   sentence. QC "cer".
  emotion          clause contrast: a feeling with its cue and lines, half the rows switch to a contrasting feeling with its own
                   cue; pace tags <slow>/<fast>/<whisper> on a few words, breath and laugh events. QC "cer".
  nonverbal        scene3_gaps' (breathy lines, events between clauses). QC "cer".
  scene_hist       scene3_gaps' scene with 1-4 history takes. QC "cer".
  scene_confusable a history scene whose current turns open with the first clause of a history turn. QC "cer".
  scene_newspk     3-4 people; the history has only some of them, the others first speak in the current turns. QC "cer".

QC labels (meta.qc) are for datagen.v4_qc: "cer" rows are checked with the Mandarin ASR, "signal" rows never are (a foreign
or dialect line is not Mandarin): signal check, finish_reason eos and the audio length against meta.expected_seconds.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import tarfile
from pathlib import Path

from datagen import gap_banks as banks
from datagen import scene3_gaps as gaps
from datagen import scene3_synth as syn
from datagen.scene3_gaps import GapBuilder, relabel, weighted
from datagen.scene3_synth import CUES, UsageError, V_DIALOGUE, clauses_of, s3, wrap_words

DATASET = "v4"
BANKS = Path(__file__).resolve().parent / "banks_v4"
DEFAULT_COUNTS = {"dialect": 1500, "lang_whole": 1100, "lang_inline": 1200, "polyphone": 1000, "emotion": 1800,
                  "nonverbal": 700, "scene_hist": 800, "scene_confusable": 800, "scene_newspk": 800}
DIALECTS = (("sichuan", 1 / 3), ("cantonese", 1 / 3), ("dongbei", 1 / 3))
WHOLE_LANGS = (("english", 0.4), ("japanese", 0.35), ("korean", 0.25))
INLINE_LANGS = (("english", 0.35), ("japanese", 0.25), ("korean", 0.1), ("french", 0.1), ("spanish", 0.1), ("german", 0.1))
EMOTIONS = ("angry", "cold", "excited", "fear", "firm", "happy", "hushed", "nervous", "pleading", "relieved", "sad", "sarcastic",
            "surprised", "tender", "tired", "warm")
CONTRAST = {  # the second feeling of a clause-contrast row: one that sounds clearly different
    "happy": ("sad", "angry", "surprised"), "excited": ("tired", "sad"), "sad": ("happy", "relieved", "angry"),
    "angry": ("tender", "sad", "cold"), "nervous": ("relieved", "firm"), "surprised": ("happy", "fear"),
    "fear": ("relieved", "firm"), "warm": ("cold", "angry"), "tender": ("angry", "cold"), "cold": ("warm", "angry"),
    "sarcastic": ("sad", "firm"), "tired": ("excited", "angry"), "hushed": ("excited", "angry"), "firm": ("pleading", "tender"),
    "relieved": ("fear", "sad"), "pleading": ("cold", "angry"),
}
PACE = {  # pace / voice tags that fit a feeling
    "fast": ("excited", "nervous", "angry", "happy", "surprised", "fear"),
    "slow": ("sad", "tired", "tender", "warm", "cold", "relieved", "firm", "pleading"),
    "whisper": ("hushed", "fear", "tender", "nervous"),
}
BREATH_LAUGH = {  # events by feeling, breathing and laughing only
    "happy": ("[laughs]", "[small laugh]"), "excited": ("[laughs]", "[gasping]"), "sad": ("[shaky breath]", "[sighs]"),
    "angry": ("[heavy breathing]",), "nervous": ("[shaky breath]", "[gasping]"), "surprised": ("[gasping]",),
    "fear": ("[shaky breath]", "[panting]", "[gasping]"), "warm": ("[small laugh]",), "tender": ("[small laugh]", "[sighs]"),
    "cold": ("[sighs]",), "sarcastic": ("[small laugh]",), "tired": ("[sighs]", "[heavy breathing]"), "hushed": ("[shaky breath]",),
    "firm": ("[sighs]",), "relieved": ("[sighs]", "[small laugh]"), "pleading": ("[shaky breath]",),
}
SIGNAL_KINDS = ("dialect", "lang_whole", "lang_inline")
# expected seconds per spoken character by script (scene3_requests counts every non-ASCII character as a Chinese character;
# kana and Hangul are read faster than a Chinese character)
KANA_UNIT = 0.6
HANGUL_UNIT = 0.75


def expected_seconds(text: str, cer_text: str) -> float:
    """The audio length QC compares against: s3.estimate_seconds with kana and Hangul weighted by their speaking rate."""
    units = 0.0
    for ch in s3._PUNCT_STRIP.sub("", cer_text):
        if ch.isascii():
            units += s3.ASCII_UNIT
        elif "\u3040" <= ch <= "\u30ff":
            units += KANA_UNIT
        elif "\uac00" <= ch <= "\ud7a3" or "\u1100" <= ch <= "\u11ff":
            units += HANGUL_UNIT
        else:
            units += 1.0
    return units * s3.SECONDS_PER_UNIT + s3.SECONDS_PER_EVENT * len(syn.events_in(text))


def _lines(path: Path) -> list[str]:
    if not path.is_file():
        raise UsageError(f"bank {path} is missing")
    out = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not out:
        raise UsageError(f"bank {path} is empty")
    return out


def load_banks(directory: Path = BANKS) -> dict:
    d = Path(directory)
    polyphone = []
    for line in _lines(d / "polyphone.tsv"):
        sentence, char, reading = line.split("\t")
        polyphone.append((sentence, char, reading))
    return {
        "dialect": {name: _lines(d / f"dialect_{name}.txt") for name, _ in DIALECTS},
        "whole": {name: _lines(d / f"whole_{name}.txt") for name, _ in WHOLE_LANGS},
        "inline": {name: _lines(d / f"inline_{name}.txt") for name, _ in INLINE_LANGS},
        "emotion": {name: _lines(d / f"emotion_{name}.txt") for name in EMOTIONS},
        "polyphone": polyphone,
    }


class V4Builder(GapBuilder):
    def __init__(self, source, clips, seed: int, bank_dir: Path = BANKS):
        super().__init__(source, clips, seed)
        self.v4 = load_banks(bank_dir)
        self.lines = {"emotion": self.v4["emotion"], "dialect": self.v4["dialect"], "whole": self.v4["whole"]}

    def gap_single(self, rng, kind, body, name, v, register, *, qc, **meta) -> dict | None:
        row = self.single(rng, kind, body, name, v, register, **meta)
        if row is None:
            return None
        row = relabel(row, kind, qc=qc)
        row["meta"]["dataset"] = DATASET
        row["meta"]["expected_seconds"] = round(expected_seconds(row["text"], row["meta"]["cer_text"]), 2)
        return row

    def dialect(self, rng):
        name = weighted(rng, DIALECTS)
        sentences = rng.sample(self.lines["dialect"][name], rng.choice((1, 2, 2, 3)))
        cue = f"[{rng.choice(gaps.DIALECT_CUES)}]" if rng.random() < 0.6 else ""
        return self.gap_single(rng, "dialect", cue + "".join(sentences), self.name(rng), self.v_for(rng, "dialogue"), "dialogue",
                               qc="signal", dialect=name, n_cues=int(bool(cue)))

    def lang_whole(self, rng):
        lang = weighted(rng, WHOLE_LANGS)
        sentences = rng.sample(self.lines["whole"][lang], rng.choice((1, 1, 2)))
        body = f"[{rng.choice(banks.LANG_CUES[lang])}]" + (" " if lang == "english" else "").join(sentences)
        name = f"{self.name(rng)}|{rng.choice(banks.LANG_NAMES[lang])}"
        return self.gap_single(rng, "lang_whole", body, name, self.v_for(rng, "dialogue"), "dialogue", qc="signal", lang=lang,
                               n_cues=1)

    def lang_inline(self, rng):
        lang = weighted(rng, INLINE_LANGS)
        sentences = self.source.chat_run(rng, rng.choice((0, 1, 1))) if rng.random() < 0.6 else []
        wrapped = []
        for template in rng.sample(banks.INLINE_TEMPLATES, rng.choice((1, 1, 2))):
            word = rng.choice(self.v4["inline"][lang])
            wrapped.append(word)
            sentences.append(template.replace("{W}", f"<{lang}>{word}</{lang}>"))
        if rng.random() < 0.5:
            rng.shuffle(sentences)
        cue = f"[{rng.choice(CUES[rng.choice(sorted(CUES))])}]"
        body = cue + "".join(sentences)
        if re.findall(rf"<{lang}>(.*?)</{lang}>", body) != wrapped:
            return None
        return self.gap_single(rng, "lang_inline", body, self.name(rng), self.v_for(rng, "dialogue"), "dialogue", qc="signal",
                               lang=lang, words=wrapped, n_cues=1)

    def polyphone_kind(self, rng):  # Builder.polyphone is scene3_synth's phoneme-tag setting
        sentence, char, reading = rng.choice(self.v4["polyphone"])
        lead = self.source.chat_run(rng, 1) if rng.random() < 0.3 else []
        family = rng.choice(sorted(CUES))
        body = f"[{rng.choice(CUES[family])}]" + "".join(lead + [sentence])
        return self.gap_single(rng, "polyphone", body, self.name(rng), self.v_for(rng, "dialogue"), "dialogue", qc="cer",
                               polyphone={"char": char, "pinyin": reading, "sentence": sentence}, states=[family], n_cues=1)

    def emotion_part(self, rng, family, n, used):
        """One feeling: its cue and n of its lines; maybe a breath or laugh event at a clause start and a pace tag on a few words."""
        pool = [line for line in self.lines["emotion"][family] if line not in used]
        chosen = rng.sample(pool, min(n, len(pool)))
        used.update(chosen)
        clauses = clauses_of("".join(chosen))
        events, paired = [], []
        if rng.random() < 0.6:
            at = rng.randrange(len(clauses))
            event = rng.choice(BREATH_LAUGH[family])
            clauses[at] = event + clauses[at]
            events.append(event)
        tags = [tag for tag, families in PACE.items() if family in families]
        if tags and rng.random() < 0.5:
            at = rng.randrange(len(clauses))
            tag = rng.choice(tags)
            wrapped = wrap_words(rng, clauses[at], tag)
            if wrapped != clauses[at]:
                paired.append(tag)
                clauses[at] = wrapped
        return f"[{rng.choice(banks.EMOTION_CUES[family])}]" + "".join(clauses), events, paired

    def emotion(self, rng):
        first = rng.choice(EMOTIONS)
        used: set = set()
        body, events, paired = self.emotion_part(rng, first, rng.choice((1, 2, 2)), used)
        states = [first]
        if rng.random() < 0.5:
            second = rng.choice(CONTRAST[first])
            more, more_events, more_paired = self.emotion_part(rng, second, rng.choice((1, 2)), used)
            body, events, paired, states = body + more, events + more_events, paired + more_paired, [first, second]
        return self.gap_single(rng, "emotion", body, self.name(rng), rng.choice(gaps.V_STRONG), "dialogue", qc="cer", states=states,
                               events=events, paired_tags=sorted(set(paired)), n_cues=len(states), n_switches=len(states) - 1)

    def _hist(self, rng, mode, kind):
        row = self.scene_hist(rng, mode=mode, kind=kind)
        if row is None:
            return None
        for r in [row] + row["meta"]["history_rows"]:
            r["meta"]["dataset"] = DATASET
            r["meta"]["expected_seconds"] = round(expected_seconds(r["text"], r["meta"]["cer_text"]), 2)
        return row

    def nonverbal(self, rng):
        row = super().nonverbal(rng)
        if row is not None:
            row["meta"]["dataset"] = DATASET
            row["meta"]["expected_seconds"] = round(expected_seconds(row["text"], row["meta"]["cer_text"]), 2)
        return row

    def scene_hist_v4(self, rng):
        return self._hist(rng, "plain", "scene_hist")

    def scene_confusable(self, rng):
        return self._hist(rng, "confusable", "scene_confusable")

    def scene_newspk(self, rng):
        return self._hist(rng, "new_speaker", "scene_newspk")


class _Dispatch:
    """generate() calls builder.<kind>(rng); scene_hist goes to V4Builder.scene_hist_v4 (scene_hist itself takes a mode),
    polyphone to polyphone_kind."""

    def __init__(self, builder: V4Builder):
        self.builder = builder

    def __getattr__(self, kind):
        if kind in ("scene_hist", "polyphone"):
            return getattr(self.builder, {"scene_hist": "scene_hist_v4", "polyphone": "polyphone_kind"}[kind])
        return getattr(self.builder, kind)


CODEC_RATE = 44100
CODEC_HOP = 2048  # FPS = 44100 / 2048


def wav_clips(runs: list[Path]) -> dict[str, list]:
    """native_mix.real_clips for runs not encoded yet: the same clips (latest result ok, never rejected, with a speaker and a
    wav) with the frame count the codec will give, ceil(samples at 44.1 kHz / 2048) (teacher.engine.encode_batch_with_codec),
    from the wav header. codes is None."""
    import math

    import soundfile as sf

    from d3eval.runfiles import RunDir
    from datagen.native_mix import Clip

    rejected: set[str] = set()
    found: dict = {}
    for path in runs:
        run = RunDir(path)
        latest = run.latest_results()
        for request in run.read_requests():
            uid = request["id"]
            row = latest.get(uid)
            if row is None or row.get("status") != "ok":
                if row is not None:
                    rejected.add(uid)
                continue
            speaker = (request.get("meta") or {}).get("speaker")
            if not speaker or not row.get("wav"):
                continue
            wav = (run.path / row["wav"]).resolve()
            info = sf.info(str(wav))
            samples = info.frames if info.samplerate == CODEC_RATE else math.ceil(info.frames * CODEC_RATE / info.samplerate)
            found[uid] = Clip(uid, speaker, request["text"], wav, None, math.ceil(samples / CODEC_HOP))
    by_speaker: dict = {}
    for uid in sorted(found):
        if uid not in rejected:
            by_speaker.setdefault(found[uid].speaker, []).append(found[uid])
    return by_speaker


def build(run_dirs, dialogues, director_bank, counts, *, seed=0, dialogue_sample=40000, bank_dir=BANKS, frames_from_wav=False):
    from datagen.native_mix import real_clips

    pool = (wav_clips if frames_from_wav else real_clips)(list(run_dirs))
    clips = [c for cs in pool.values() for c in cs
             if syn.REF_FRAMES[0] <= c.frames <= syn.REF_FRAMES[1] and 6 <= sum(map(str.isalnum, c.text)) <= 40
             and not re.search(r"[\[\]<>|]", c.text)]
    clips.sort(key=lambda c: c.id)
    rng = random.Random(f"{seed}/sources")
    dialogue_rows = syn.load_dialogues(Path(dialogues), dialogue_sample // 10, dialogue_sample, rng)
    director, scenes = syn.load_director(Path(director_bank)) if director_bank and Path(director_bank).is_file() else ({}, [])
    builder = V4Builder(syn.TextSource(dialogue_rows, director, scenes), clips, seed, bank_dir)
    first, pending = gaps.generate(_Dispatch(builder), counts, seed, prefix="v4")
    ids = [r["id"] for r in first + pending]
    if len(set(ids)) != len(ids):
        raise UsageError("request ids collide")
    info = {"reference_runs": [str(Path(p)) for p in run_dirs], "reference_clips": len(clips), "dialogues": str(dialogues),
            "dialogues_sampled": len(dialogue_rows), "banks": str(bank_dir), "frames_from_wav": frames_from_wav}
    manifest = gaps.manifest_of(first, pending, seed=seed, counts=counts, sources=info)
    manifest["dataset"] = DATASET
    return first, pending, manifest


class _ZstdWriter:
    """A write-only stream into OUT compressed with zstd level 10: the zstandard module when installed, else the zstd binary
    (Colab has it). Raises UsageError when neither is there."""

    def __init__(self, out: Path):
        import shutil
        import subprocess

        self.raw = self.proc = self.stream = None
        try:
            import zstandard

            self.raw = open(out, "wb")
            self.stream = zstandard.ZstdCompressor(level=10, threads=-1).stream_writer(self.raw)
        except ImportError:
            binary = shutil.which("zstd")
            if binary is None:
                raise UsageError("pack needs the zstandard module or the zstd binary") from None
            self.proc = subprocess.Popen([binary, "-q", "-10", "-T0", "-f", "-o", str(out)], stdin=subprocess.PIPE)
            self.stream = self.proc.stdin

    def write(self, data) -> int:
        return self.stream.write(data)

    def close(self) -> None:
        self.stream.close()
        if self.raw is not None:
            self.raw.close()
        if self.proc is not None and self.proc.wait() != 0:
            raise UsageError(f"zstd exited with {self.proc.returncode}")


def pack(runs: list[Path], out: Path, writer=_ZstdWriter) -> dict:
    """One tar.zst of the runs' requests, results, run.json, codes and ref_codes; no audio. Written to OUT.tmp, renamed when
    complete."""
    out = Path(out)
    if out.exists():
        raise UsageError(f"{out} exists")
    names = [Path(r).name for r in runs]
    if len(set(names)) != len(names):
        raise UsageError("two runs share a directory name")
    counts: dict = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    stream = writer(tmp)
    try:
        with tarfile.open(fileobj=stream, mode="w|") as tar:
            for run in map(Path, runs):
                n = {"codes": 0, "ref_codes": 0}
                for name in ("requests.jsonl", "results.jsonl", "run.json", "chain.json", "manifest.json"):
                    if (run / name).is_file():
                        tar.add(run / name, arcname=f"{run.name}/{name}")
                for sub in ("codes", "ref_codes"):
                    if (run / sub).is_dir():
                        for f in sorted((run / sub).glob("*.npy")):
                            tar.add(f, arcname=f"{run.name}/{sub}/{f.name}")
                            n[sub] += 1
                if not n["codes"]:
                    raise UsageError(f"{run} has no codes/*.npy")
                counts[run.name] = n
            manifest = json.dumps({"runs": [str(r) for r in runs], "files": counts}, ensure_ascii=False, indent=2).encode("utf-8")
            info = tarfile.TarInfo("manifest.json")
            info.size = len(manifest)
            tar.addfile(info, io.BytesIO(manifest))
    finally:
        stream.close()
    tmp.replace(out)
    return {"out": str(out), "bytes": out.stat().st_size, "files": counts}


def remap_references(rows: list[dict], runs: list[Path], roots: list[str]) -> int:
    """Reference audio paths under runs[i] rewritten to start with roots[i] (the same run where the teacher runs, e.g. Colab's
    /content/work/a3-run). Returns how many paths changed; a reference under none of the runs raises."""
    prefixes = [(Path(r).resolve().as_posix().rstrip("/") + "/", root.rstrip("/") + "/") for r, root in zip(runs, roots)]
    changed = 0
    seen: set[int] = set()  # a scene and its history parts share one references list: rewrite each dict once
    for row in rows:
        for ref in row["references"]:
            if id(ref) in seen:
                continue
            seen.add(id(ref))
            for old, new in prefixes:
                if ref["audio_path"].startswith(old):
                    ref["audio_path"] = new + ref["audio_path"][len(old):]
                    changed += 1
                    break
            else:
                raise UsageError(f"{row['id']}: reference {ref['audio_path']} is under none of the --from runs")
    return changed


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.v4_requests", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--from", dest="runs", action="append", required=True, type=Path)
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--counts", default="", help="kind=N,... (default %s)" % ",".join(f"{k}={v}" for k, v in DEFAULT_COUNTS.items()))
    b.add_argument("--banks", type=Path, default=BANKS)
    b.add_argument("--dialogues", type=Path, default=Path("D:/drama3_data/datagen/corpus/dialogues/dialogues.jsonl"))
    b.add_argument("--director-bank", type=Path, default=Path("D:/drama3_data/datagen/director_scene_bank.json"))
    b.add_argument("--dialogue-sample", type=int, default=40000)
    b.add_argument("--frames-from-wav", action="store_true",
                   help="the --from runs are QC'd but not encoded: reference frames from the wav length (the codec's count)")
    b.add_argument("--ref-root-as", action="append", default=[],
                   help="where the --from run is on the teacher machine (repeat in --from order): reference paths are rewritten")
    c = sub.add_parser("chain")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--hist-run", action="append", required=True, type=Path)
    c.add_argument("--into", required=True, type=Path)
    p = sub.add_parser("pack")
    p.add_argument("--run", action="append", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            counts = gaps.parse_counts(args.counts, DEFAULT_COUNTS)
            if (args.out / "requests.jsonl").exists():
                raise UsageError(f"{args.out / 'requests.jsonl'} exists")
            first, pending, manifest = build(args.runs, args.dialogues, args.director_bank, counts, seed=args.seed,
                                             dialogue_sample=args.dialogue_sample, bank_dir=args.banks,
                                             frames_from_wav=args.frames_from_wav)
            if args.ref_root_as:
                if len(args.ref_root_as) != len(args.runs):
                    raise UsageError("--ref-root-as must be given once per --from")
                manifest["references_remapped"] = remap_references(first + pending, args.runs, args.ref_root_as)
                manifest["ref_root_as"] = args.ref_root_as
            args.out.mkdir(parents=True, exist_ok=True)
            _write_jsonl(args.out / "requests.jsonl", first)
            (args.out / gaps.PENDING).write_text(json.dumps(pending, ensure_ascii=False) + "\n", encoding="utf-8")
            (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{len(first)} first-round requests {manifest['by_kind']}; {len(pending)} rows with history pending -> {args.out}")
        elif args.command == "chain":
            return gaps.main(["chain", "--out", str(args.out), "--into", str(args.into)]
                             + [x for r in args.hist_run for x in ("--hist-run", str(r))])
        else:
            print(json.dumps(pack(args.run, args.out), ensure_ascii=False))
    except UsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
