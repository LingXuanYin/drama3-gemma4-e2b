"""Fetch, verify and register the d3-eval assets. Re-runnable: verified assets are skipped.

Mirror-only. The one kind of request that goes through the proxy is the GitHub clone of the official repo
(its submodules included), and only git's environment gets the proxy (fetch.git_env). Everything else
connects directly: this process runs with direct_env() (no proxy variables, NO_PROXY=*), so libraries
cannot fall back to the Windows registry proxy.

Every asset is pinned in d3eval/pins.py (commit, digest, size). A file or checkout that is not the pinned
one fails its step with PinMismatch, and an existing file is never replaced to make it match.

Steps, run in this order (default: all; --steps picks a subset; manifest always comes last):
  official    git clone of BytedanceSpeech/seed-tts-eval with submodules, checked out at the pinned commit
  wavlm       hf-mirror model s3prl/converted_ckpts at the pinned commit: wavlm_large.pt
  utmos       hf-mirror model balacoon/utmos at the pinned commit: utmos.jit
  s3prl       PyPI s3prl==0.4.18 sdist (Tsinghua mirror), copied into the torch.hub cache
  testset     hf-mirror dataset zhaochenyang20/seed-tts-eval at the pinned commit, zh/ files only
  sim         SIM weights from ModelScope rookie6667/wavlm_large_finetune at the pinned commit. If the file
              is not there and a coordinator's ".ms.part" is still being written, the step reports "pending"
  paraformer  funasr AutoModel("paraformer-zh") on CPU, only when the 13 pinned files are not all in place
  manifest    every asset with path, presence, size, sha256, source, transport and status. Written only when
              this run covered every step and all of them passed, and no row differs from its pin

A step the mirror does not have is recorded as "missing"; a step that errors is "failed"; a file or checkout
that is not the pinned one is "mismatch"; a step waiting on another writer is "pending". The run goes on with
the other steps and exits 1 at the end. Stops before a step if C: has less than 3 GB free.
Every cache and temp dir is set to O:.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from d3eval import pins  # noqa: E402
from d3eval.fetch import (  # noqa: E402
    MissingOnMirror,
    apply_direct_env,
    checkout_pinned,
    checkout_problems,
    curl_download,
    dump_json,
    ensure_pinned_file,
    fetch_pinned_hf_file,
    git_env,
    git_text,
    hf_list_tree,
    hf_resolve_url,
    make_session,
    modelscope_resolve_url,
    pypi_sdist,
    safe_extract,
    sha256_file,
    verify_entry,
)
from d3eval.paths import (  # noqa: E402
    HF_MIRROR,
    OFFICIAL_CLONE_PROXY,
    OFFICIAL_REPO_URL,
    PARAFORMER_ZH_ALIAS,
    PYPI_INDEX,
    S3PRL_VERSION,
    SIM_CKPT_MODELSCOPE_REPO,
    TESTSET_HF_REPO,
    UTMOS_HF_REPO,
    WAVLM_HF_REPO,
    layout,
)
from d3eval.pins import FilePin, PinMismatch, require_equal  # noqa: E402

STEPS = ["official", "wavlm", "utmos", "s3prl", "testset", "sim", "paraformer", "manifest"]
S3PRL_HUB_DIRNAME = "s3prl_s3prl_main"  # torch.hub's cache name for s3prl/s3prl on branch main
SIM_CODE_FILE = Path("thirdparty/UniSpeech/downstreams/speaker_verification/models/ecapa_tdnn.py")
MIN_C_FREE_GB = 3.0
TESTSET_PREFIX = "zh/"  # test-zh and test-hard only; en/ is out of scope for this ticket
TESTSET_WORKERS = 8
PARAFORMER_MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
PARAFORMER_CACHE_DIR = "iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
PARAFORMER_SNAPSHOT = "master"  # funasr's snapshot folder is named after the branch, not the commit
SIM_SOURCE = modelscope_resolve_url(SIM_CKPT_MODELSCOPE_REPO, pins.SIM.commit, "wavlm_large_finetune.pth")
SCOPE_NOTE = (
    "zh/* only (test-zh and test-hard) is fetched and checked by this step. en/ (20 files) and the two "
    "top-level files were fetched by an earlier, unscoped run, sit on disk, and are not manifest rows"
)
PROXY_LEGACY_NOTE = (
    "fetched via curl through the proxy 127.0.0.1:7890 before the mirror-only rule; the digest was checked "
    "against the hf-mirror tree listing at that time"
)
HUB_ADAPTER = '''# Root entry point for torch.hub.load("s3prl/s3prl", name). Written by tools/download_assets.py.
# Upstream's root hubconf.py is not in the PyPI sdist, and GitHub is not used. Every name in
# s3prl.hub.options() becomes an entry point, as upstream does.
from s3prl import hub

for _option in hub.options():
    globals()[_option] = getattr(hub, _option)
'''


class ExternalInProgress(RuntimeError):
    """Another writer owns the target file right now. This run does not start a second one."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def c_free_gb() -> float:
    return shutil.disk_usage("C:\\").free / 1024**3


def step_official(lay, record: dict) -> None:
    repo = lay.official_dir
    if not (repo / ".git").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        log(f"git clone of the official repo with submodules, through {OFFICIAL_CLONE_PROXY} (the allowed exception)")
        subprocess.run(["git", "clone", "--recursive", OFFICIAL_REPO_URL, str(repo)], check=True, env=git_env())
        checkout_pinned(repo, pins.OFFICIAL_COMMIT)
        subprocess.run(["git", "-C", str(repo), "submodule", "update", "--init", "--recursive"],
                       check=True, env=git_env())
        record["transport"] = (f"git clone via proxy {OFFICIAL_CLONE_PROXY}, then checkout of the pinned commit "
                               f"(allowed exception)")
    else:
        record.setdefault("transport", "git clone via proxy 127.0.0.1:7890 in an earlier session "
                                       "(allowed exception); not re-fetched")
    if not (repo / SIM_CODE_FILE).is_file():
        log("submodules missing; git submodule update through the proxy (same exception)")
        subprocess.run(["git", "-C", str(repo), "submodule", "update", "--init", "--recursive"],
                       check=True, env=git_env())
    problems = checkout_problems(repo, pins.OFFICIAL_COMMIT)
    if problems:
        raise PinMismatch("official repo: " + "; ".join(problems))
    if not (repo / SIM_CODE_FILE).is_file():
        raise RuntimeError(f"{SIM_CODE_FILE} still missing after submodule update")
    record.update(
        source=OFFICIAL_REPO_URL,
        commit=git_text(repo, "rev-parse", "HEAD").strip(),
        submodules=git_text(repo, "submodule", "status"),
    )


def _fetch_hf_file(repo_type: str, repo_id: str, filename: str, dst: Path, record: dict, pin: FilePin,
                   legacy_note: str | None = None) -> None:
    how = fetch_pinned_hf_file(HF_MIRROR, repo_type, repo_id, filename, dst, pin)
    if how == "verified":
        log(f"{filename}: already at {dst}, matches the pinned sha256 and size")
        transport = legacy_note or "direct to hf-mirror.com, verified in place (earlier run)"
    else:
        transport = "direct to hf-mirror.com"
    record.update(
        source=hf_resolve_url(HF_MIRROR, repo_type, repo_id, filename, revision=pin.commit),
        commit=pin.commit,
        transport=transport,
        bytes=pin.size,
        sha256=pin.sha256,
        verified_against=f"pinned sha256 and size in d3eval/pins.py (commit {pin.commit[:10]})",
    )


def step_wavlm(lay, record: dict) -> None:
    _fetch_hf_file("model", WAVLM_HF_REPO, "wavlm_large.pt", lay.wavlm_base_ckpt, record, pins.WAVLM,
                   legacy_note=PROXY_LEGACY_NOTE)


def step_utmos(lay, record: dict) -> None:
    _fetch_hf_file("model", UTMOS_HF_REPO, "utmos.jit", lay.utmos_jit, record, pins.UTMOS,
                   legacy_note=PROXY_LEGACY_NOTE)


def step_sim(lay, record: dict) -> None:
    dst = lay.sim_ckpt
    in_flight = dst.with_name(dst.name + ".ms.part")
    record.update(
        source=SIM_SOURCE,
        commit=pins.SIM.commit,
        size_expected=pins.SIM.size,
        sha256_expected=pins.SIM.sha256,
        cross_check=("hf-mirror popsoda2002/seedtts-wavlm-sim has the same LFS oid and size "
                     "(tree listing seen on 2026-11-26)"),
    )
    if not dst.exists() and in_flight.exists():
        raise ExternalInProgress(f"{in_flight} is being written by the coordinator's download; "
                                 f"rerun this step after it lands")
    how = ensure_pinned_file(SIM_SOURCE, dst, pins.SIM)
    if how == "verified":
        log(f"SIM weights present at {dst}, size and sha256 match the pins; skipping")
        record["transport"] = "ModelScope rookie6667/wavlm_large_finetune, fetched by the coordinator"
    else:
        record["transport"] = "direct to modelscope.cn"


def step_s3prl(lay, record: dict) -> None:
    session = make_session()
    url, sha = pypi_sdist(PYPI_INDEX, "s3prl", S3PRL_VERSION, session)
    require_equal("s3prl sdist sha256 on the mirror's index", sha, pins.S3PRL_SDIST_SHA256)
    downloads = lay.root / "downloads"
    archive = downloads / f"s3prl-{S3PRL_VERSION}.tar.gz"
    how = ensure_pinned_file(url, archive, FilePin(sha256=pins.S3PRL_SDIST_SHA256))

    hub_dir = lay.torch_hub_dir / S3PRL_HUB_DIRNAME
    marker = hub_dir / ".d3eval_source.json"
    built = (marker.is_file() and (hub_dir / "hubconf.py").is_file()
             and json.loads(marker.read_text(encoding="utf-8")).get("sdist_sha256") == pins.S3PRL_SDIST_SHA256)
    if built:
        log(f"s3prl hub already built at {hub_dir}")
    else:
        extract_dir = downloads / f"s3prl-{S3PRL_VERSION}-extract"
        shutil.rmtree(extract_dir, ignore_errors=True)
        safe_extract(archive, extract_dir)
        package = extract_dir / f"s3prl-{S3PRL_VERSION}" / "s3prl"
        if not package.is_dir():
            raise RuntimeError(f"no s3prl/ package directory inside {archive.name}")
        shutil.rmtree(hub_dir, ignore_errors=True)
        hub_dir.mkdir(parents=True)
        shutil.copytree(package, hub_dir / "s3prl")
        (hub_dir / "hubconf.py").write_text(HUB_ADAPTER, encoding="utf-8")
        dump_json(marker, {
            "source": url,
            "sdist_sha256": pins.S3PRL_SDIST_SHA256,
            "version": S3PRL_VERSION,
            "hubconf": "written by tools/download_assets.py; upstream root hubconf.py is not in the sdist",
        })
        shutil.rmtree(extract_dir, ignore_errors=True)
        log(f"s3prl hub built at {hub_dir}")
    record.update(
        source=url,
        sdist_sha256=pins.S3PRL_SDIST_SHA256,
        version=S3PRL_VERSION,
        hub_dir=str(hub_dir),
        transport="direct to pypi.tuna.tsinghua.edu.cn ("
                  + ("verified in place" if how == "verified" else "downloaded with curl") + ")",
        note="PyPI release 0.4.18, not the GitHub main that torch.hub would fetch by default",
    )


def step_testset(lay, record: dict) -> None:
    session = make_session()
    try:
        entries = hf_list_tree(HF_MIRROR, "dataset", TESTSET_HF_REPO, session, revision=pins.TESTSET_COMMIT)
    except requests.HTTPError as exc:
        raise MissingOnMirror(f"dataset {TESTSET_HF_REPO} at {pins.TESTSET_COMMIT[:10]} is not served by "
                              f"{HF_MIRROR} ({exc})") from exc
    scoped = [e for e in entries if e["type"] == "file" and e["path"].startswith(TESTSET_PREFIX)]
    total = sum(e["size"] for e in scoped)
    require_equal(f"{TESTSET_PREFIX} file count at {pins.TESTSET_COMMIT[:10]}", len(scoped), pins.ZH_TREE_FILES)
    require_equal(f"{TESTSET_PREFIX} bytes at {pins.TESTSET_COMMIT[:10]}", total, pins.ZH_TREE_BYTES)
    tree_file = lay.root / "downloads" / "testset-tree.json"
    dump_json(tree_file, entries)  # the full listing at the pinned commit, kept for provenance and check_testset

    todo: list[dict] = []
    mismatched: list[str] = []
    for entry in scoped:
        dst = lay.testset_dir / entry["path"]
        if verify_entry(dst, entry):
            continue
        if dst.exists():
            mismatched.append(entry["path"])  # not the pinned bytes: left as it is, never replaced here
            continue
        todo.append(entry)
    todo.sort(key=lambda e: e["size"])  # small first: the meta lists, then short wavs
    log(f"test set at commit {pins.TESTSET_COMMIT[:10]}: {len(scoped)} {TESTSET_PREFIX} files, "
        f"{total / 1e6:,.1f} MB; {len(scoped) - len(todo) - len(mismatched)} verified, {len(todo)} to fetch")

    def fetch_one(entry: dict) -> None:
        dst = lay.testset_dir / entry["path"]
        url = hf_resolve_url(HF_MIRROR, "dataset", TESTSET_HF_REPO, entry["path"], revision=pins.TESTSET_COMMIT)
        curl_download(url, dst)
        if not verify_entry(dst, entry):
            dst.unlink(missing_ok=True)
            raise PinMismatch(f"{entry['path']} from {HF_MIRROR} is not the pinned file; removed")

    failures: list[tuple[str, str]] = []
    started = time.time()
    done_bytes = 0
    if todo:
        with ThreadPoolExecutor(max_workers=TESTSET_WORKERS) as pool:
            futures = {pool.submit(fetch_one, e): e for e in todo}
            for done, future in enumerate(as_completed(futures), start=1):
                entry = futures[future]
                try:
                    future.result()
                    done_bytes += entry["size"]
                except Exception as exc:  # collected and reported after the loop
                    failures.append((entry["path"], repr(exc)))
                if done % 100 == 0 or done == len(todo):
                    rate = done_bytes / max(time.time() - started, 1e-6) / 1e3
                    log(f"  test set {done}/{len(todo)} files, {done_bytes / 1e6:,.1f} MB, "
                        f"{rate:,.0f} KB/s, {len(failures)} failed")
    record.update(
        source=f"{HF_MIRROR}/datasets/{TESTSET_HF_REPO} at commit {pins.TESTSET_COMMIT}",
        commit=pins.TESTSET_COMMIT,
        transport=f"direct to hf-mirror.com via curl, {TESTSET_WORKERS} connections",
        scope=SCOPE_NOTE,
        tree_file=str(tree_file),
        files=len(scoped),
        bytes=total,
        failed_files=failures[:50],
        mismatched_files=mismatched[:50],
    )
    if mismatched:
        raise PinMismatch(f"{len(mismatched)} test-set files on disk are not the pinned bytes and were left as "
                          f"they are; first: {mismatched[:3]}")
    if failures:
        raise RuntimeError(f"{len(failures)} test-set files failed; first: {failures[:3]}")


def _digest_dir(model_dir: Path) -> dict:
    return {p.relative_to(model_dir).as_posix(): (p.stat().st_size, sha256_file(p))
            for p in sorted(model_dir.rglob("*")) if p.is_file()}


def _paraformer_record(record: dict, model_dir: Path, found: dict, transport: str) -> None:
    record.update(
        source=f"funasr alias {PARAFORMER_ZH_ALIAS} -> ModelScope {PARAFORMER_MODEL_ID}",
        model_id=PARAFORMER_MODEL_ID,
        model_dir=str(model_dir),
        revision=PARAFORMER_SNAPSHOT,  # the folder name; the commit is pins.PARAFORMER_COMMIT
        commit=pins.PARAFORMER_COMMIT,
        files=len(found),
        bytes=sum(size for size, _sha in found.values()),
        file_digests=[{"name": name, "size": size, "sha256": sha}
                      for name, (size, sha) in sorted(found.items())],
        transport=transport,
    )


def step_paraformer(lay, record: dict) -> None:
    # ModelScope lays its cache out as models/<owner>--<name>/snapshots/<revision>/, not hub/<owner>/<name>/.
    model_dir = lay.modelscope_cache / "models" / PARAFORMER_CACHE_DIR / "snapshots" / PARAFORMER_SNAPSHOT
    if model_dir.is_dir():
        found = _digest_dir(model_dir)
        if not pins.paraformer_problems(found):
            # All 13 pinned files are in place: AutoModel is not called, so nothing upstream can touch them.
            log(f"paraformer: all {len(found)} pinned files are in place; AutoModel not called")
            _paraformer_record(record, model_dir, found,
                               "already in place; digests match the pins; ModelScope not contacted")
            return
    from funasr import AutoModel  # imported only when the files are not all in place

    log(f"AutoModel({PARAFORMER_ZH_ALIAS!r}) resolves to ModelScope {PARAFORMER_MODEL_ID}; cache {lay.modelscope_cache}")
    AutoModel(model=PARAFORMER_ZH_ALIAS, device="cpu")
    if not model_dir.is_dir():
        raise RuntimeError(f"no snapshot at {model_dir} after AutoModel")
    found = _digest_dir(model_dir)
    problems = pins.paraformer_problems(found)
    if problems:
        raise PinMismatch("paraformer snapshot: " + "; ".join(problems[:5]))
    _paraformer_record(record, model_dir, found,
                       "direct to ModelScope (no proxy) through funasr; checked against the pins afterwards")


def step_manifest(lay, records: dict) -> None:
    assets: list[dict] = []

    def add(key: str, name: str, path: Path, kind: str) -> None:
        record = dict(records.get(key, {}))
        status = record.pop("status", "not run")
        present = path.is_file() if kind == "file" else path.is_dir()
        entry = {"key": key, "name": name, "path": str(path), "kind": kind, "present": present,
                 "status": status, **record}
        if present and kind == "file":
            entry["size_bytes"] = path.stat().st_size
            entry["sha256_local"] = sha256_file(path)
        assets.append(entry)

    add("sim", "SIM finetune, wavlm_large_finetune.pth", lay.sim_ckpt, "file")
    add("wavlm", "WavLM-large base, s3prl cache file", lay.wavlm_base_ckpt, "file")
    add("utmos", "UTMOS utmos.jit", lay.utmos_jit, "file")
    add("s3prl", "s3prl hub copy for torch.hub s3prl/s3prl", lay.torch_hub_dir / S3PRL_HUB_DIRNAME, "dir")
    add("testset", "seed-tts-eval test set (zh/ only)", lay.testset_dir, "dir")
    add("official", "official seed-tts-eval repo", lay.official_dir, "dir")
    paraformer_dir = lay.modelscope_cache / "models" / PARAFORMER_CACHE_DIR / "snapshots" / PARAFORMER_SNAPSHOT
    add("paraformer", f"ASR {PARAFORMER_ZH_ALIAS} (ModelScope)", paraformer_dir, "dir")

    problems = pins.manifest_problems(assets)  # the pin gate comes first: nothing is written on a mismatch
    if problems:
        raise PinMismatch("manifest not written; " + "; ".join(problems[:8]))
    for entry in assets:
        if str(entry["path"]).upper().startswith("C:"):
            raise RuntimeError(f"asset path on C: {entry['path']}")

    manifest = {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(lay.root),
        "cache_root": str(lay.cache_root),
        "c_drive_free_gb": round(c_free_gb(), 2),
        "rules": ("mirror-only. The proxy was used for the GitHub clone of the official repo, its submodules "
                  "(allowed exception), and for files named in 'transport' that were fetched before the rule. "
                  "Every row is checked against d3eval/pins.py before this file is written."),
        "assets": assets,
    }
    dump_json(lay.manifest, manifest)
    log(f"manifest written to {lay.manifest}")


def manifest_block_reason(wanted: list[str], failures: list[str]) -> str | None:
    """None when this run may write the manifest: every step ran in it and none failed or was skipped."""
    missing = [name for name in STEPS if name != "manifest" and name not in wanted]
    if missing:
        return f"this run did not cover {', '.join(missing)}"
    if failures:
        return f"not finished: {', '.join(failures)}"
    return None


STEP_FUNCS = {
    "official": step_official,
    "wavlm": step_wavlm,
    "utmos": step_utmos,
    "s3prl": step_s3prl,
    "testset": step_testset,
    "sim": step_sim,
    "paraformer": step_paraformer,
}


def records_path(lay) -> Path:
    return lay.root / "downloads" / "step-records.json"


def load_records(lay) -> dict:
    path = records_path(lay)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_step_record(lay, name: str, record: dict) -> None:
    """Write one step's record; other steps' records are re-read first, so two runs do not clobber each other."""
    merged = load_records(lay)
    merged[name] = record
    dump_json(records_path(lay), merged)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", default=",".join(STEPS),
                        help=f"comma-separated subset of: {', '.join(STEPS)}")
    args = parser.parse_args(argv)
    wanted = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = sorted(set(wanted) - set(STEPS))
    if unknown:
        parser.error(f"unknown steps: {unknown}")

    free = c_free_gb()
    if free < MIN_C_FREE_GB:
        raise SystemExit(f"C: has {free:.1f} GB free (< {MIN_C_FREE_GB:.0f} GB); stopping before any step")
    log(f"C: {free:.1f} GB free at start")

    dropped = apply_direct_env()
    if dropped:
        log(f"cleared proxy variables for this run: {sorted(dropped)}; NO_PROXY=* set")
    lay = layout()
    lay.ensure_dirs()
    os.environ.update(lay.cache_env())  # every cache and temp dir on D:

    failures: list[str] = []
    for name in STEPS:
        if name not in wanted or name == "manifest":
            continue
        free = c_free_gb()
        if free < MIN_C_FREE_GB:
            log(f"C: down to {free:.1f} GB; stopping before step {name}")
            failures.append(f"{name} (C: low)")
            break
        log(f"== step {name}")
        record: dict = {}  # this run's facts only; carrying an older record over could keep stale fields
        try:
            STEP_FUNCS[name](lay, record)
            record["status"] = "ok"
            record.pop("error", None)
            log(f"step {name} ok")
        except ExternalInProgress as exc:
            record.update(status="pending", error=str(exc))
            failures.append(name)
            log(f"step {name} PENDING: {exc}")
        except MissingOnMirror as exc:
            record.update(status="missing", error=str(exc))
            failures.append(name)
            log(f"step {name} MISSING on the mirror: {exc}")
        except PinMismatch as exc:
            record.update(status="mismatch", error=str(exc))
            failures.append(name)
            log(f"step {name} PIN MISMATCH: {exc}")
        except Exception as exc:  # noqa: BLE001 - recorded, reported, run continues
            record.update(status="failed", error=repr(exc))
            failures.append(name)
            log(f"step {name} FAILED: {exc!r}")
        save_step_record(lay, name, record)

    if "manifest" in wanted:
        reason = manifest_block_reason(wanted, failures)
        if reason:
            log(f"manifest not written ({reason}); the existing manifest is left as it is")
            failures.append("manifest")
        else:
            try:
                step_manifest(lay, load_records(lay))
            except PinMismatch as exc:
                log(f"manifest not written: {exc}")
                failures.append("manifest")
    log(f"C: {c_free_gb():.1f} GB free at exit")
    if failures:
        log(f"not finished: {', '.join(failures)}")
        return 1
    log("all requested steps finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
