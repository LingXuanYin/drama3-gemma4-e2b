"""Stand-ins for the local model in the tests of datagen/local_rewrite.py.

FakeLM is an OpenAI-compatible HTTP server on 127.0.0.1. It answers from a script keyed by the source text
(the line that starts with 原文：) or from a default function, and records every request it gets. The task
builders make rows shaped like rewrite_tasks.jsonl.
"""

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from plan import POINT_TAGS

SOURCE_LINE = re.compile(r"^原文：(.*)$", re.M)


def source_of(messages):
    for message in messages:
        if message["role"] == "user":
            hit = SOURCE_LINE.search(message["content"])
            if hit:
                return hit.group(1)
    raise AssertionError("no 原文 line in the messages")


class FakeLM:
    def __init__(self, script=None, default=None):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.default = default
        self.calls = []  # (source, messages, payload)
        self.status = 200
        self.finish = "stop"
        self.delay = 0.0  # seconds each reply takes (to let a test act between replies)
        self.server = None
        self.url = None

    def reply_for(self, source):
        queue = self.script.get(source)
        if queue:
            return queue.pop(0) if len(queue) > 1 else queue[0]
        if self.default is not None:
            return self.default(source)
        raise AssertionError(f"no scripted reply for {source!r}")

    def serve_forever(self, port=0):
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _handler(self))
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.server.serve_forever()

    def __enter__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def _handler(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {})

        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if self.path != "/v1/chat/completions":
                return self._send(404, {})
            if fake.status != 200:
                return self._send(fake.status, {"error": "scripted failure"})
            source = source_of(payload["messages"])
            fake.calls.append((source, payload["messages"], payload))
            if fake.delay:
                time.sleep(fake.delay)
            content = fake.reply_for(source)
            return self._send(200, {
                "choices": [{"index": 0, "finish_reason": fake.finish,
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            })

    return Handler


def make_pt_task(task_id="t-pt-1", source="今天天气很好，我们去公园散步吧。"):
    return {"task_id": task_id, "type": "point_tag", "source_text": source, "length_bucket": "le20",
            "instructions": "datagen/REWRITE_INSTRUCTIONS.md",
            "constraints": {"tags_min": 1, "tags_max": 3, "allowed_tags": [f"[{t}]" for t in POINT_TAGS]}}


def make_ms_task(task_id="t-ms-1", source="明天开会，大家都要准时到场，不要迟到。", speakers=3):
    return {"task_id": task_id, "type": "multi_speaker", "source_text": source, "length_bucket": "le20",
            "instructions": "datagen/REWRITE_INSTRUCTIONS.md",
            "constraints": {"speakers": speakers, "speaker_ids": list(range(speakers)),
                            "min_chars": 1, "max_chars": 20}}


def make_ce_task(task_id="t-ce-1", source="他今天很高兴地回家了，还吃了晚饭。"):
    return {"task_id": task_id, "type": "continuation_edit", "source_text": source, "length_bucket": "le20",
            "instructions": "datagen/REWRITE_INSTRUCTIONS.md",
            "constraints": {"edits": 1, "max_edit_chars": 8, "ops": ["replace", "insert", "delete"]}}
