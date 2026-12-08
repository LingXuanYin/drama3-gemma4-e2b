"""Tests for datagen/local_rewrite.py. The model is a FakeLM (rewrite_support). The llama-server a run starts is a
StandIn: it serves that FakeLM in this process on the port the run picked, and the GPU probe is faked to show it on
the A100, so the lock, the probes and the launch path all run for real while nothing calls nvidia-smi or starts a
llama-server. The launcher tests start fake_llama_server.py as a real process; the kill test runs the tool in a child
process (tool_child.py)."""

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_fixtures  # noqa: F401,E402  (puts datagen/ and eval/ on sys.path)
import build_requests as br  # noqa: E402
import local_rewrite as lr  # noqa: E402
import rewrite as rw  # noqa: E402
from plan import POINT_TAGS  # noqa: E402
from rewrite_support import FakeLM, _handler, make_ce_task, make_ms_task, make_pt_task  # noqa: E402

FAKE_SERVER = HERE / "fake_llama_server.py"
TOOL_CHILD = HERE / "tool_child.py"

PT_SRC = "今天天气很好，我们去公园散步吧。"
PT_GOOD = "今天天气很好，[laughs]我们去公园散步吧。"
PT_BAD = "今天天气很好，[yawns]我们去公园散步吧。"
MS_SRC = "明天开会，大家都要准时到场，不要迟到。"
MS_GOOD = "<|speaker:0|> 明天开会。 <|speaker:1|> 大家都要准时到场。 <|speaker:2|> 不要迟到。"
MS_BAD = "<|speaker:0|> 明天开会。 <|speaker:1|> 大家都要准时到场。"
CE_SRC = "他今天很高兴地回家了，还吃了晚饭。"
CE_GOOD = "他今天很兴奋地回家了，还吃了晚饭。"
CE_BAD = "他今天很高兴地回家了，还吃了晚饭！"
TAG_EVERY_CLAUSE = lambda s: s.replace("，", "，[laughs]", 1)  # noqa: E731

A100_NAME = "NVIDIA DRIVE-PG199-PROD"  # the name nvidia-smi gives this A100
V100_NAME = "Tesla V100-SXM2-16GB"
IDLE = lr.GpuState(used_mib=10, total_mib=32768, apps=[], name=A100_NAME)
BUSY = lr.GpuState(used_mib=5000, total_mib=32768, apps=[(4242, "other-project.exe", 4990)], name=A100_NAME)


class StandIn:
    """The llama-server a run starts, in this process. Once started, this process is the one computing on the V100
    (the GPU fake reports it), so the run's own-process checks pass."""

    started: list = []

    def __init__(self, lm, cmd):
        self.lm = lm
        self.port = int(cmd[cmd.index("--port") + 1])
        self.pid = os.getpid()
        self.httpd = None
        self.stopped = False

    def start(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), _handler(self.lm))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        StandIn.started.append(self)

    def alive(self):
        return self.httpd is not None

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
            self.stopped = True


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    """nvidia-smi stand-in: the A100 is idle until a StandIn serves; then this process computes on it. The card
    environment of the shell is cleared: a test that wants another card sets it itself."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("D3_GPU_UUID", raising=False)
    StandIn.started.clear()

    def query(*a, **k):
        if any(s.httpd is not None for s in StandIn.started):
            return lr.GpuState(used_mib=9000, total_mib=32768, apps=[(os.getpid(), "llama-server.exe", 9000)],
                               name=A100_NAME)
        return IDLE

    monkeypatch.setattr(lr, "query_gpu", query)
    return query


@pytest.fixture
def run_dir(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (tmp_path / "m.gguf").write_bytes(b"x")
    return out


@pytest.fixture
def lock(tmp_path):
    return tmp_path / "locks" / "a100.lock"


@pytest.fixture
def model(monkeypatch):
    """The run's server becomes a StandIn serving the FakeLM this returns."""
    def install(script=None, default=None):
        lm = FakeLM(script, default)
        monkeypatch.setattr(lr, "Server", lambda cmd, log_path, env, cwd: StandIn(lm, cmd))
        monkeypatch.setattr(lr, "process_tree", lambda pid: {pid})  # the stand-in is this process
        return lm

    return install


def write_tasks(out, tasks):
    br.write_jsonl(out / "rewrite_tasks.jsonl", tasks)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def run_args(out, lock, *extra):
    return ["run", "--dir", str(out), "--lock-path", str(lock), "--model", str(out.parent / "m.gguf"),
            "--log-dir", str(out.parent / "logs"), "--http-backoff", "0", "--guard-interval", "3600",
            "--parallel", "2", *extra]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_is_closed(port, wait=10.0):
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        except OSError:
            return True
        time.sleep(0.2)
    return False


def pid_alive(pid):
    # tasklist prints in the console code page: decode the bytes ourselves (the digits are ASCII either way)
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True).stdout
    return str(pid) in out.decode("utf-8", errors="replace").split()


def test_system_prompt_carries_the_document_rules_and_drops_the_reject_examples():
    for kind in ("point_tag", "multi_speaker", "continuation_edit"):
        prompt = lr.system_prompt(kind)
        assert "只用中文字和中文标点" in prompt  # section 2, the general rules
        assert '"expect": "accept"' in prompt
        assert '"expect": "reject"' not in prompt
    assert "[laughs]" in lr.system_prompt("point_tag")
    assert "<|speaker:N|>" in lr.system_prompt("multi_speaker")
    assert "改动要读得出来" in lr.system_prompt("continuation_edit")


def test_the_point_tag_prompt_says_where_tags_go_how_many_and_which_kind():
    prompt = lr.system_prompt("point_tag")
    assert "句中的停顿处" in prompt and "放在它影响的那几个字之前" in prompt
    assert "最后一个标签后面必须还有要念的字" in prompt
    assert "语境" in prompt and "不要总是用 pause 或 sighs" in prompt
    assert "2 到 3 个" in prompt


def test_the_continuation_prompt_says_the_whole_sentence_must_sound_different():
    assert "整句的读音" in lr.system_prompt("continuation_edit")


def test_user_message_states_the_constraints_of_its_own_task():
    ms = lr.task_message(make_ms_task(speakers=3))
    assert "3 个角色" in ms and "0 到 2" in ms and "1 到 20 字" in ms
    pt = lr.task_message(make_pt_task())
    assert all(f"[{tag}]" in pt for tag in POINT_TAGS)
    assert PT_SRC in pt and "1 到 3 个标签" in pt
    ce = lr.task_message(make_ce_task())
    assert "8 个" in ce and "一半" in ce


def test_a_point_tag_text_over_60_characters_asks_for_two_or_three_tags():
    long_text = "今天天气很好，我们去公园散步吧。" * 4  # 68 characters
    assert "2 到 3 个标签" in lr.task_message(make_pt_task("t-long", long_text))


def test_think_blocks_are_stripped_and_a_cut_off_output_is_an_empty_rewrite():
    assert lr.clean_output("<think>\n\n</think>\n\n今天。 ") == "今天。"
    reply = lr.Reply(raw=PT_GOOD, finish="length", prompt_tokens=1, completion_tokens=1, elapsed_s=0.0)
    outcome = lr.judge(make_pt_task(), reply)
    assert not outcome.accepted and "cut off" in outcome.reason and outcome.text == ""


def test_a_cut_off_reply_is_written_as_an_empty_rewrite_and_the_raw_text_is_kept_in_the_attempts(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})
    lm.finish = "length"
    assert lr.main(run_args(run_dir, lock)) == 0
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": ""}]
    [attempt] = jsonl(run_dir / "attempts.jsonl")
    assert attempt["final_ok"] is False and len(attempt["attempts"]) == 4
    assert all(a["raw"] == PT_GOOD and "cut off" in a["reason"] for a in attempt["attempts"])
    assert not rw.validate(make_pt_task(), "").accepted  # apply rejects the empty row


@pytest.mark.parametrize("source, reply, expected", [
    ("今天天气很好，我们去公园散步吧", "今天天气很好，[laughs]我们去公园散步吧。", "今天天气很好，[laughs]我们去公园散步吧"),
    ("今天天气很好，我们去公园散步吧。", "今天天气很好，我们去公园散步吧！", "今天天气很好，我们去公园散步吧。"),
    ("为什么都不回家？", "为什么都不回家", "为什么都不回家？"),
    ("为什么都不回家？", "为什么都不回家？", "为什么都不回家？"),
    ("今天，天气很好", "今天，天气很好。", "今天，天气很好"),
    ("他说：“你好”", "他说：“你好。”", "他说：“你好”"),
    ("今天天气很好", "今天天气很好[sighs]。", "今天天气很好[sighs]"),
    ("今天天气很好。", "[laughs]今天天气很好。", "[laughs]今天天气很好。"),
    ("今天天气很好", "今天天气很好 ", "今天天气很好 "),
    # the end of the speech is where the marks are, tags aside: a trailing tag does not hide a mark, nor lose one
    ("你确定行程了吗？", "你确定行程了吗？[hesitates]", "你确定行程了吗？[hesitates]"),
    ("吧。", "吧[sighs]", "吧。[sighs]"),
    ("今天天气很好，我们去公园散步吧", "今天天气很好，[laughs]我们去公园散步吧。[sighs]", "今天天气很好，[laughs]我们去公园散步吧[sighs]"),
    ("为什么都不回家？", "为什么都不回家[pause]", "为什么都不回家？[pause]"),
    # a mark after a tag that sits inside the speech is the speech's end too; spaces before a trailing tag stay
    ("吧", "吧[laughs]。", "吧[laughs]"),
    ("吧。", "吧[sighs]。", "吧[sighs]。"),
    ("吧。", "吧 [sighs]", "吧。 [sighs]"),
    ("他说：“你好”", "他说：“你好。”[sighs]", "他说：“你好”[sighs]"),
])
def test_the_final_marks_of_a_point_tag_text_are_the_sources_before_the_check(source, reply, expected):
    assert lr.settle_end_marks(source, reply) == expected


def test_a_point_tag_reply_with_a_mark_the_source_lacks_passes_at_the_first_try(run_dir, lock, model):
    src = "今天天气很好，我们去公园散步吧"
    write_tasks(run_dir, [make_pt_task("t-pt-1", src)])
    lm = model({src: ["今天天气很好，[laughs]我们去公园散步吧。"]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert len(lm.calls) == 1
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": "今天天气很好，[laughs]我们去公园散步吧"}]
    [attempt] = jsonl(run_dir / "attempts.jsonl")
    assert attempt["attempts"][0]["ok"] and attempt["attempts"][0]["raw"] == "今天天气很好，[laughs]我们去公园散步吧。"


def test_a_point_tag_reply_that_changes_the_sources_final_mark_gets_the_source_mark_back(run_dir, lock, model):
    src = "今天天气很好，我们去公园散步吧。"
    write_tasks(run_dir, [make_pt_task("t-pt-1", src)])
    lm = model({src: ["今天天气很好，[laughs]我们去公园散步吧！"]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert len(lm.calls) == 1
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": "今天天气很好，[laughs]我们去公园散步吧。"}]


def test_a_point_tag_retry_is_shown_the_text_the_checks_saw(run_dir, lock, model):
    src = "今天天气很好吧。"
    write_tasks(run_dir, [make_pt_task("t-pt-1", src)])
    # the first reply ends in a tag: its settled text (the mark moved in front of the tag) is what the retry shows
    lm = model({src: ["今天天气很好吧[sighs]", "今天[sighs]天气很好吧。"]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert len(lm.calls) == 2
    shown = [m["content"] for m in lm.calls[1][1] if m["role"] == "assistant"]
    assert shown == ["今天天气很好吧。[sighs]"]
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": "今天[sighs]天气很好吧。"}]


def test_an_accepted_rewrite_is_written_once_and_not_retried(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task(), make_ms_task(), make_ce_task()])
    lm = model({PT_SRC: [PT_GOOD], MS_SRC: [MS_GOOD], CE_SRC: [CE_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--types", "point_tag,multi_speaker,continuation_edit")) == 0
    assert len(lm.calls) == 3
    rows = jsonl(run_dir / "rewrites.jsonl")
    assert all(set(row) == {"task_id", "text"} for row in rows)
    assert {row["task_id"]: row["text"] for row in rows} == {
        "t-pt-1": PT_GOOD, "t-ms-1": MS_GOOD, "t-ce-1": CE_GOOD}
    attempts = jsonl(run_dir / "attempts.jsonl")
    assert len(attempts) == 3
    assert all(a["final_ok"] and len(a["attempts"]) == 1 for a in attempts)
    assert not lock.exists()


def test_a_rejected_rewrite_is_retried_with_the_reason_and_given_up_after_three_retries(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_BAD]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert len(lm.calls) == 4  # the first try and three retries
    last_user = [m["content"] for m in lm.calls[-1][1] if m["role"] == "user"][-1]
    assert "not in the allowed list" in last_user
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": PT_BAD}]
    [attempt] = jsonl(run_dir / "attempts.jsonl")
    assert [a["ok"] for a in attempt["attempts"]] == [False] * 4
    assert attempt["final_ok"] is False


def test_a_retry_that_passes_ends_the_task(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_BAD, PT_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert len(lm.calls) == 2
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": PT_GOOD}]
    [attempt] = jsonl(run_dir / "attempts.jsonl")
    assert [a["ok"] for a in attempt["attempts"]] == [False, True]
    assert attempt["final_ok"] is True


def test_a_resumed_run_skips_finished_tasks_and_repairs_a_torn_last_line(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task("a", PT_SRC), make_ce_task("b", CE_SRC)])
    done = json.dumps({"task_id": "a", "text": PT_GOOD}, ensure_ascii=False)
    (run_dir / "rewrites.jsonl").write_text(done + "\n" + '{"task_id": "b", "te', encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD], CE_SRC: [CE_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert [call[0] for call in lm.calls] == [CE_SRC]
    assert {r["task_id"]: r["text"] for r in jsonl(run_dir / "rewrites.jsonl")} == {"a": PT_GOOD, "b": CE_GOOD}


def test_the_default_types_leave_multi_speaker_out_unless_it_is_named(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task(), make_ms_task()])
    lm = model({PT_SRC: [PT_GOOD], MS_SRC: [MS_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert [call[0] for call in lm.calls] == [PT_SRC]
    assert [r["task_id"] for r in jsonl(run_dir / "rewrites.jsonl")] == ["t-pt-1"]


def test_multi_speaker_runs_when_it_is_named(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task(), make_ms_task()])
    lm = model({PT_SRC: [PT_GOOD], MS_SRC: [MS_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--types", "point_tag,multi_speaker")) == 0
    assert sorted(call[0] for call in lm.calls) == sorted([PT_SRC, MS_SRC])


def test_an_unknown_type_is_refused_before_anything_starts(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--types", "point_tag,nonsense")) == lr.EXIT_REFUSED
    assert lm.calls == [] and not lock.exists()


def test_an_ids_file_with_an_unknown_id_is_refused(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    ids = run_dir.parent / "ids.txt"
    ids.write_text("t-pt-1\nno-such-id\n", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--ids-file", str(ids))) == lr.EXIT_REFUSED
    assert lm.calls == [] and not lock.exists() and not (run_dir / "rewrites.jsonl").exists()


def test_a_held_lock_refuses_the_run_without_calling_the_model_or_touching_the_lock(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    held = "d3-eval / rewrite / someone else / 2026-11-27 12:00\n"
    lock.write_text(held, encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_BUSY
    assert lm.calls == [] and lock.read_text(encoding="utf-8") == held


def test_a_held_lock_leaves_the_ledger_alone_so_no_repair_runs_under_another_run(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    torn = b'{"task_id": "t-pt-1", "te'
    (run_dir / "rewrites.jsonl").write_bytes(torn)
    lock.parent.mkdir(parents=True)
    lock.write_text("d3-eval / rewrite / someone else / later\n", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_BUSY
    assert (run_dir / "rewrites.jsonl").read_bytes() == torn and lm.calls == []


def test_lock_held_by_the_caller_is_checked_and_left_in_place(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    held = "d3-teacher / batch / the caller / later\n"
    lock.write_text(held, encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher / batch / the caller / later")) == 0
    assert len(lm.calls) == 1
    assert lock.read_text(encoding="utf-8") == held


def test_lock_held_by_a_prefix_of_the_line_is_refused(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    held = "d3-eval / rewrite / someone else / later\n"
    lock.write_text(held, encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-eval")) == lr.EXIT_BUSY
    assert lm.calls == [] and lock.read_text(encoding="utf-8") == held


def test_lock_held_must_name_the_whole_line_the_lock_holds(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    held = "d3-teacher / batch / the caller / later\n"
    lock.write_text(held, encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher / batch / the caller")) == lr.EXIT_BUSY
    assert lm.calls == [] and lock.read_text(encoding="utf-8") == held


@pytest.mark.parametrize("line", ["", "   "])
def test_lock_held_refuses_a_blank_line_even_against_an_empty_lock_file(run_dir, lock, model, line):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", line)) == lr.EXIT_REFUSED
    assert lm.calls == []


def test_lock_held_refuses_a_lock_file_with_more_lines_than_the_named_one(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    lock.write_text("d3-teacher / batch\nd3-teacher / batch / second\n", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher / batch")) == lr.EXIT_BUSY
    assert lm.calls == []


def test_lock_held_refuses_a_line_that_differs_only_in_inner_whitespace(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    lock.write_text("d3-teacher / batch / the caller / later\n", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher  /  batch / the caller / later")) == lr.EXIT_BUSY
    assert lm.calls == []


def test_lock_held_ignores_only_the_whitespace_around_the_line(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    lock.write_text("  d3-teacher / batch / the caller / later \n", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher / batch / the caller / later")) == 0
    assert len(lm.calls) == 1


def test_lock_held_refuses_when_there_is_no_lock_file(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher")) == lr.EXIT_REFUSED
    assert lm.calls == [] and not lock.exists()


def test_lock_held_refuses_when_the_lock_holds_another_line(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lock.parent.mkdir(parents=True)
    lock.write_text("d3-eval / rewrite / someone else / later\n", encoding="utf-8")
    lm = model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock, "--lock-held", "d3-teacher")) == lr.EXIT_BUSY
    assert lm.calls == [] and lock.read_text(encoding="utf-8").startswith("d3-eval / rewrite / someone else")


@pytest.mark.parametrize("session, owner", [("d3-teacher", "d3-teacher"), (None, "session-unset")])
def test_the_lock_line_is_one_line_with_the_tool_pid_and_no_stray_whitespace(run_dir, lock, model, monkeypatch,
                                                                             session, owner):
    if session:
        monkeypatch.setenv("D3_SESSION", session)
    else:
        monkeypatch.delenv("D3_SESSION", raising=False)
    write_tasks(run_dir, [make_pt_task()])
    seen = []

    def reply(source):
        seen.append(lock.read_text(encoding="utf-8"))
        return PT_GOOD

    model(default=reply)
    assert lr.main(run_args(run_dir, lock, "--eta", "12:00\r\n", "--purpose", "a\tb  c")) == 0
    [body] = seen
    line = body[:-1]
    assert body.endswith("\n") and "\n" not in line and "\r" not in body
    assert line == " ".join(line.split())  # no leading, trailing or doubled whitespace
    assert line == f"{owner} / rewrite / a b c / 12:00 / tool pid {os.getpid()}"


def test_the_ledger_is_read_once_per_run_not_once_per_task(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task(f"t{i}", f"第{i}件事，我们慢慢说。") for i in range(5)])
    model(default=TAG_EVERY_CLAUSE)
    reads = []
    original = lr.Ledger.done_ids

    def counted(self):
        reads.append(self.rewrites)
        return original(self)

    monkeypatch.setattr(lr.Ledger, "done_ids", counted)
    assert lr.main(run_args(run_dir, lock)) == 0
    assert len(reads) == 1


def test_a_service_error_stops_with_code_4_writes_nothing_and_releases_the_lock(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})
    lm.status = 500
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_SERVICE
    assert not (run_dir / "rewrites.jsonl").exists() and not lock.exists()


@pytest.mark.parametrize("trouble", ["another process takes the card", "the card cannot be read"])
def test_a_card_trouble_midway_stops_the_run_and_a_rerun_finishes_it(run_dir, lock, model, gpu, monkeypatch, trouble):
    write_tasks(run_dir, [make_pt_task("t-pt-1", PT_SRC), make_ce_task("t-ce-1", CE_SRC),
                          make_ms_task("t-ms-1", MS_SRC)])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")
    applied, retried = [], []
    monkeypatch.setattr(br, "cmd_apply", lambda ns: applied.append([p.name for p in ns.rewrites]) or 0)
    monkeypatch.setattr(br, "cmd_retry", lambda ns: retried.append(ns) or 0)
    lm = model({PT_SRC: [PT_GOOD], CE_SRC: [CE_GOOD], MS_SRC: [MS_GOOD]})
    lm.delay = 0.5  # one reply at a time, so the card check runs between replies

    def trouble_query(*a, **k):
        if lm.calls:
            if trouble == "the card cannot be read":
                raise RuntimeError("Unable to determine the device handle: GPU is lost")
            return BUSY
        return gpu(*a, **k)

    monkeypatch.setattr(lr, "query_gpu", trouble_query)
    types = "point_tag,continuation_edit,multi_speaker"
    rc = lr.main(run_args(run_dir, lock, "--parallel", "1", "--guard-interval", "0", "--types", types))
    assert rc == lr.EXIT_BUSY
    assert not lock.exists()
    assert applied == [] and retried == []  # a stopped run applies nothing: the ledger waits for the rerun
    rows = jsonl(run_dir / "rewrites.jsonl") if (run_dir / "rewrites.jsonl").exists() else []
    done = {r["task_id"] for r in rows}
    assert len(done) < 3
    monkeypatch.setattr(lr, "query_gpu", gpu)
    before = len(lm.calls)
    assert lr.main(run_args(run_dir, lock, "--types", types)) == 0
    assert {r["task_id"] for r in jsonl(run_dir / "rewrites.jsonl")} == {"t-pt-1", "t-ce-1", "t-ms-1"}
    assert len(lm.calls) - before == 3 - len(done)
    assert applied == [["rewrites.jsonl"]] and len(retried) == 1  # the finished run applies once, then retries


def test_a_busy_card_is_not_started_at_all(run_dir, lock, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    monkeypatch.setattr(lr, "query_gpu", lambda *a, **k: BUSY)
    monkeypatch.setattr(lr, "Server", lambda *a, **k: pytest.fail("no server may start on a busy card"))
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_BUSY
    assert not lock.exists()


def test_nothing_pending_starts_no_server_and_leaves_no_lock(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    br.write_jsonl(run_dir / "rewrites.jsonl", [{"task_id": "t-pt-1", "text": PT_GOOD}])
    lm = model({PT_SRC: [PT_BAD]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert lm.calls == [] and not lock.exists()
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": PT_GOOD}]


def test_line_separators_in_a_reply_are_escaped_in_the_ledger_and_a_resume_reads_it(run_dir, lock, model):
    write_tasks(run_dir, [make_pt_task()])
    reply = "今天天气很好，\u2028[laughs]我们去公园\u0085散步吧。"
    lm = model(default=lambda source: reply)
    assert lr.main(run_args(run_dir, lock)) == 0
    raw = (run_dir / "rewrites.jsonl").read_bytes()
    assert "\u2028".encode("utf-8") not in raw and "\u0085".encode("utf-8") not in raw
    assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": reply}]
    assert lr.main(run_args(run_dir, lock)) == 0  # the resume reads the ledger without crashing
    assert len(lm.calls) == 4


def test_a_worker_exception_stops_the_run_cancels_the_rest_and_closes_the_server(run_dir, lock, model, capsys):
    bad = make_pt_task("aaa-bad", "坏任务，缺少约束。")
    del bad["constraints"]["tags_min"]  # building the message raises KeyError inside a worker
    write_tasks(run_dir, [bad] + [make_pt_task(f"t-pt-{i:02d}", f"第{i}件事，我们慢慢说。") for i in range(20)])
    lm = model(default=TAG_EVERY_CLAUSE)
    lm.delay = 0.1
    assert lr.main(run_args(run_dir, lock, "--parallel", "1")) == lr.EXIT_SERVICE
    calls = len(lm.calls)
    # the queued tasks were cancelled, not sent to the model: a worker may start one or two before the stop is seen,
    # and under load the main thread can lag by a few more; without cancelling, all 20 would be sent
    assert calls <= 5
    time.sleep(1.0)
    assert len(lm.calls) == calls  # and nothing kept calling after the run returned
    assert StandIn.started[-1].stopped and not lock.exists()
    assert "aaa-bad" in capsys.readouterr().out


def test_ctrl_c_stops_the_run_closes_the_server_and_keeps_what_was_written(run_dir, lock, model, gpu, monkeypatch):
    write_tasks(run_dir, [make_pt_task(f"t{i}", f"第{i}件事，我们慢慢说。") for i in range(6)])
    lm = model(default=TAG_EVERY_CLAUSE)

    def interrupt_after_two_calls(*a, **k):
        if len(lm.calls) >= 2:
            raise KeyboardInterrupt
        return gpu(*a, **k)

    monkeypatch.setattr(lr, "query_gpu", interrupt_after_two_calls)
    assert lr.main(run_args(run_dir, lock, "--parallel", "1", "--guard-interval", "0")) == lr.EXIT_INTERRUPTED
    calls = len(lm.calls)
    assert calls >= 2
    time.sleep(1.0)
    assert len(lm.calls) == calls  # nothing is asked after the interrupt
    assert StandIn.started[-1].stopped and not lock.exists()
    assert len(jsonl(run_dir / "rewrites.jsonl")) >= 1


def test_a_failed_apply_is_not_a_done_run_and_the_retry_step_does_not_run(run_dir, lock, model, monkeypatch, capsys):
    write_tasks(run_dir, [make_pt_task()])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")
    retried = []
    monkeypatch.setattr(br, "cmd_apply", lambda ns: 2)
    monkeypatch.setattr(br, "cmd_retry", lambda ns: retried.append(ns) or 0)
    model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock)) != lr.EXIT_OK
    assert "done" not in capsys.readouterr().out.splitlines()
    assert retried == []


def test_an_apply_that_raises_is_a_refusal_not_a_traceback(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")

    def apply_raises(ns):
        raise ValueError("rewrites for tasks not in this plan")

    monkeypatch.setattr(br, "cmd_apply", apply_raises)
    model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_REFUSED


def test_apply_gets_the_ledger_then_the_retry_files_so_a_hand_retry_wins(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")
    seen = []
    monkeypatch.setattr(br, "cmd_apply", lambda ns: seen.append([p.name for p in ns.rewrites]) or 0)
    monkeypatch.setattr(br, "cmd_retry", lambda ns: 0)
    br.write_jsonl(run_dir / "rewrites_retry_hand.jsonl", [{"task_id": "t-pt-1", "text": PT_GOOD}])
    model({PT_SRC: [PT_BAD]})  # the tool's own answer is rejected; the hand file is the retry
    assert lr.main(run_args(run_dir, lock)) == 0
    assert seen == [["rewrites.jsonl", "rewrites_retry_hand.jsonl"]]


def test_the_run_hands_the_rewrites_to_apply_and_retry(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")
    calls = []
    monkeypatch.setattr(br, "cmd_apply", lambda ns: calls.append(("apply", ns.out, [str(p) for p in ns.rewrites])) or 0)
    monkeypatch.setattr(br, "cmd_retry", lambda ns: calls.append(("retry", ns.out)) or 0)
    model({PT_SRC: [PT_GOOD]})
    assert lr.main(run_args(run_dir, lock)) == 0
    assert calls == [("apply", run_dir, [str(run_dir / "rewrites.jsonl")]), ("retry", run_dir)]


def test_the_url_mode_is_gone(run_dir, lock):
    with pytest.raises(SystemExit) as exc:
        lr.main(["run", "--dir", str(run_dir), "--url", "http://127.0.0.1:1", "--lock-path", str(lock)])
    assert exc.value.code == 2
    assert not lock.exists()


def gpu_listing_the_server(record, shows_server=True):
    """nvidia-smi stand-in: the fake server's PID is a compute process on the A100 once it has started."""
    def query(*a, **k):
        apps = []
        if shows_server and record.exists():
            apps = [(json.loads(record.read_text(encoding="utf-8"))["pid"], "llama-server.exe", 9000)]
        return lr.GpuState(used_mib=9000 if apps else 10, total_mib=32768, apps=apps, name=A100_NAME)
    return query


def test_the_launcher_starts_only_its_own_server_pins_the_card_and_stops_it(run_dir, lock, tmp_path, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    model_file = tmp_path / "m.gguf"
    port = free_port()
    record = tmp_path / "record.json"
    monkeypatch.setattr(lr, "query_gpu", gpu_listing_the_server(record))
    monkeypatch.setattr(
        lr, "build_server_cmd",
        lambda exe, model, port, ctx, parallel, threads: [
            sys.executable, str(FAKE_SERVER), "-m", str(model), "--host", "127.0.0.1",
            "--port", str(port), "--record", str(record)])
    sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        rc = lr.main(["run", "--dir", str(run_dir), "--lock-path", str(lock), "--port", str(port),
                      "--model", str(model_file), "--log-dir", str(tmp_path / "logs"), "--http-backoff", "0",
                      "--guard-interval", "3600", "--parallel", "1", "--no-apply", "--ready-timeout", "60"])
        assert rc == 0
        assert json.loads(record.read_text(encoding="utf-8"))["cuda"] == lr.A100_UUID
        assert jsonl(run_dir / "rewrites.jsonl") == [{"task_id": "t-pt-1", "text": PT_GOOD}]
        assert port_is_closed(port)  # our server was stopped
        assert sentinel.poll() is None  # nothing else was touched
        assert not lock.exists()
    finally:
        sentinel.kill()


def test_a_server_that_is_not_a_compute_process_on_the_card_is_stopped_and_the_run_refused(
        run_dir, lock, tmp_path, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    model_file = tmp_path / "m.gguf"
    port = free_port()
    record = tmp_path / "record.json"
    monkeypatch.setattr(lr, "query_gpu", gpu_listing_the_server(record, shows_server=False))
    monkeypatch.setattr(
        lr, "build_server_cmd",
        lambda exe, model, port, ctx, parallel, threads: [
            sys.executable, str(FAKE_SERVER), "-m", str(model), "--host", "127.0.0.1",
            "--port", str(port), "--record", str(record)])
    rc = lr.main(["run", "--dir", str(run_dir), "--lock-path", str(lock), "--port", str(port),
                  "--model", str(model_file), "--log-dir", str(tmp_path / "logs"), "--http-backoff", "0",
                  "--guard-interval", "3600", "--parallel", "1", "--no-apply", "--ready-timeout", "60"])
    assert rc == lr.EXIT_SERVICE
    assert port_is_closed(port)
    assert not lock.exists()
    assert not (run_dir / "rewrites.jsonl").exists()
    assert not (run_dir / "local_runs.jsonl").exists()  # a refused device writes nothing


@pytest.mark.skipif(os.name != "nt", reason="the kill-on-close job object is Windows only")
def test_a_hard_killed_tool_takes_its_server_with_it_and_its_lock_names_the_dead_pid(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (tmp_path / "m.gguf").write_bytes(b"x")
    write_tasks(run_dir, [make_pt_task(f"t{i:02d}", f"第{i}件事，我们慢慢说。") for i in range(30)])
    lock = tmp_path / "locks" / "a100.lock"
    record = tmp_path / "server.json"
    port = free_port()
    tool = subprocess.Popen([sys.executable, str(TOOL_CHILD), str(run_dir), str(lock), str(record), str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    server_pid = None
    try:
        deadline = time.monotonic() + 120
        while not (record.exists() and lock.exists()) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert record.exists() and lock.exists()
        server_pid = json.loads(record.read_text(encoding="utf-8"))["pid"]
        tool_pid = int(re.search(r"tool pid (\d+)", lock.read_text(encoding="utf-8")).group(1))
        subprocess.run(["taskkill", "/F", "/PID", str(tool_pid)], capture_output=True, check=True)  # no cleanup runs
        assert port_is_closed(port, wait=30)
        assert not pid_alive(server_pid)
        assert f"tool pid {tool_pid}" in lock.read_text(encoding="utf-8")  # the residual lock names the dead tool
    finally:
        tool.wait(timeout=60) if tool.poll() is not None else tool.kill()
        if server_pid is not None and pid_alive(server_pid):
            subprocess.run(["taskkill", "/F", "/PID", str(server_pid)], capture_output=True)


def test_pick_port_moves_past_a_port_that_is_taken():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        taken = s.getsockname()[1]
        assert lr.pick_port(taken) != taken


# ---- the card: the A100 by default, the V100 by choice; each card has its own lock ----------------------------------


def test_the_default_card_is_the_a100_with_its_own_lock(monkeypatch):
    monkeypatch.delenv("D3_GPU_UUID", raising=False)
    card = lr.resolve_card(None)
    assert (card.label, card.uuid) == ("A100", "GPU-00000000-0000-0000-0000-000000000100")
    assert card.lock == lr.DATA_ROOT / "locks" / "a100.lock"


def test_the_v100_is_chosen_by_env_or_argument_and_the_argument_wins(monkeypatch):
    monkeypatch.setenv("D3_GPU_UUID", lr.V100_UUID)
    card = lr.resolve_card(None)
    assert (card.label, card.lock) == ("V100", lr.DATA_ROOT / "locks" / "v100.lock")
    assert lr.resolve_card(lr.A100_UUID).label == "A100"


def test_a_card_that_is_neither_the_a100_nor_the_v100_is_refused(monkeypatch):
    monkeypatch.delenv("D3_GPU_UUID", raising=False)
    with pytest.raises(lr.ConfigError, match="unknown GPU"):
        lr.resolve_card("GPU-ffffffff-0000-0000-0000-000000000000")


def test_a_caller_cuda_visible_devices_for_another_card_is_refused(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", lr.V100_UUID)
    with pytest.raises(lr.ConfigError, match="CUDA_VISIBLE_DEVICES"):
        lr.resolve_card(lr.A100_UUID)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", lr.A100_UUID)
    assert lr.resolve_card(lr.A100_UUID).label == "A100"


def test_the_server_is_pinned_to_the_chosen_card():
    assert lr.server_env(lr.V100_UUID)["CUDA_VISIBLE_DEVICES"] == lr.V100_UUID
    assert lr.server_env(lr.A100_UUID)["CUDA_VISIBLE_DEVICES"] == lr.A100_UUID


def test_the_a100_is_named_by_either_of_its_names_and_a_v100_is_not_an_a100():
    a100, v100 = lr.CARDS[lr.A100_UUID], lr.CARDS[lr.V100_UUID]
    for name in ("NVIDIA DRIVE-PG199-PROD", "NVIDIA A100-SXM2-32GB"):
        assert lr.card_problem(lr.GpuState(used_mib=10, total_mib=32768, apps=[], name=name), a100) is None
    assert lr.card_problem(lr.GpuState(used_mib=10, total_mib=16384, apps=[], name=V100_NAME), v100) is None
    code, _ = lr.card_problem(lr.GpuState(used_mib=10, total_mib=16384, apps=[], name=V100_NAME), a100)
    assert code == lr.EXIT_SERVICE


def test_a_server_that_exits_while_loading_applies_nothing_records_nothing_and_shows_its_own_log_lines(
        run_dir, lock, tmp_path, monkeypatch, capsys):
    write_tasks(run_dir, [make_pt_task()])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")
    port = free_port()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / f"llama-server-{port}.log").write_text("stale line from an earlier start\n", encoding="utf-8")
    applied = []
    monkeypatch.setattr(br, "cmd_apply", lambda ns: applied.append(ns) or 0)
    monkeypatch.setattr(br, "cmd_retry", lambda ns: applied.append(ns) or 0)
    monkeypatch.setattr(lr, "build_server_cmd", lambda *a: [
        sys.executable, "-c",
        "import sys; print('ggml_cuda_init: cudaMalloc failed: out of memory', file=sys.stderr); sys.exit(1)"])
    assert lr.main(run_args(run_dir, lock, "--port", str(port))) == lr.EXIT_SERVICE
    out = capsys.readouterr().out
    assert "out of memory" in out and "stale line" not in out
    assert applied == []
    assert not (run_dir / "local_runs.jsonl").exists() and not (run_dir / "rewrites.jsonl").exists()
    assert not lock.exists()


def test_a_busy_card_at_the_start_applies_nothing_and_leaves_the_earlier_ledger_as_it_was(run_dir, lock, monkeypatch):
    write_tasks(run_dir, [make_pt_task("t-a", "第一件事，我们慢慢说。"),
                          make_pt_task("t-b", "第二件事，我们慢慢说。")])
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "plan.jsonl").write_text("", encoding="utf-8")
    br.write_jsonl(run_dir / "rewrites.jsonl",
                   [{"task_id": "t-a", "text": "第一件事，[laughs]我们慢慢说。"}])
    before = (run_dir / "rewrites.jsonl").read_bytes()
    applied = []
    monkeypatch.setattr(br, "cmd_apply", lambda ns: applied.append(ns) or 0)
    monkeypatch.setattr(lr, "query_gpu", lambda *a, **k: BUSY)
    monkeypatch.setattr(lr, "Server", lambda *a, **k: pytest.fail("no server may start on a busy card"))
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_BUSY
    assert applied == [] and (run_dir / "rewrites.jsonl").read_bytes() == before
    assert not lock.exists()


def test_the_free_memory_must_cover_the_model_load_and_2_gib():
    card = lr.CARDS[lr.A100_UUID]  # the model loads at about 11 GiB; 2 GiB stays free on top: 13312 MiB
    enough = lr.GpuState(used_mib=32768 - 13312, total_mib=32768, apps=[], name=A100_NAME)
    short = lr.GpuState(used_mib=32768 - 13312 + 1, total_mib=32768, apps=[], name=A100_NAME)
    assert lr.card_problem(enough, card) is None
    code, message = lr.card_problem(short, card)
    assert code == lr.EXIT_BUSY and "13312" in message


def test_a_card_named_otherwise_than_chosen_is_refused_and_nothing_is_written(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})
    wrong = lr.GpuState(used_mib=10, total_mib=32768, apps=[], name=V100_NAME)
    monkeypatch.setattr(lr, "query_gpu", lambda *a, **k: wrong)
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_SERVICE  # the default card is the A100
    assert lm.calls == [] and not lock.exists()
    assert not (run_dir / "rewrites.jsonl").exists() and not (run_dir / "local_runs.jsonl").exists()


def test_a_card_that_cannot_be_read_is_refused_and_nothing_is_written(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})

    def lost(*a, **k):
        raise RuntimeError("Unable to determine the device handle: GPU is lost")

    monkeypatch.setattr(lr, "query_gpu", lost)
    assert lr.main(run_args(run_dir, lock)) == lr.EXIT_SERVICE
    assert lm.calls == [] and not lock.exists()
    assert not (run_dir / "rewrites.jsonl").exists() and not (run_dir / "local_runs.jsonl").exists()


def test_the_chosen_card_is_the_one_queried_and_the_run_uses_its_state(run_dir, lock, model, monkeypatch):
    write_tasks(run_dir, [make_pt_task()])
    lm = model({PT_SRC: [PT_GOOD]})
    asked = []

    def query(uuid, *a, **k):
        asked.append(uuid)
        apps = [(os.getpid(), "llama-server.exe", 9000)] if StandIn.started else []
        return lr.GpuState(used_mib=9000 if apps else 10, total_mib=16384, apps=apps, name=V100_NAME)

    monkeypatch.setattr(lr, "query_gpu", query)
    assert lr.main(run_args(run_dir, lock, "--gpu-uuid", lr.V100_UUID)) == lr.EXIT_OK
    assert asked and set(asked) == {lr.V100_UUID}
    assert len(lm.calls) == 1


def test_gpu_query_parsing_finds_the_chosen_card_its_name_and_its_processes_only():
    gpu = ("GPU-00000000-0000-0000-0000-000000000200, 10, 16384, Tesla V100-SXM2-16GB\n"
           "GPU-00000000-0000-0000-0000-000000000100, 28116, 32768, NVIDIA A100-SXM2-32GB\n")
    other = ("50700, D:\\drama3_data\\envs\\python\\cpython-3.12.16-windows-x86_64-none\\python.exe, "
             "28104, GPU-00000000-0000-0000-0000-000000000100\n")
    state = lr.parse_gpu_state(gpu, other, lr.V100_UUID)
    assert (state.used_mib, state.total_mib, state.name, state.apps) == (10, 16384, "Tesla V100-SXM2-16GB", [])
    assert lr.idle_problem(state) is None
    ours = "777, C:\\x\\llama-server.exe, 9000, GPU-00000000-0000-0000-0000-000000000200\n"
    busy_state = lr.parse_gpu_state(gpu, ours, lr.V100_UUID)
    assert lr.busy_problem(busy_state, own_pids={777}) is None
    assert "another process" in lr.busy_problem(busy_state, own_pids=set())


def test_report_counts_first_tries_and_retries_per_type(run_dir):
    def att(ok, reason=None):
        return {"ok": ok, "reason": reason, "text": "", "finish": "stop", "prompt_tokens": 1,
                "completion_tokens": 1, "elapsed_s": 2.0}

    rows = [
        {"task_id": "a", "type": "point_tag", "final_ok": True, "text": "", "elapsed_s": 5.0,
         "attempts": [att(False, "point tag [yawns] is not in the allowed list"), att(True)]},
        {"task_id": "b", "type": "point_tag", "final_ok": True, "text": "", "elapsed_s": 2.0,
         "attempts": [att(True)]},
        {"task_id": "c", "type": "point_tag", "final_ok": False, "text": "", "elapsed_s": 9.0,
         "attempts": [att(False, "point tag [x] is not in the allowed list")] * 4},
    ]
    br.write_jsonl(run_dir / "attempts.jsonl", rows)
    report = lr.summarize(run_dir)
    pt = report["by_type"]["point_tag"]
    assert pt["tasks"] == 3
    assert pt["first_try_accepted"] == 1
    assert pt["final_accepted"] == 2
    assert pt["accepted_within"] == {"1": 1, "2": 2, "3": 2, "4": 2}
    assert pt["reasons_first"] == {"point tag not in allowed list": 2}
