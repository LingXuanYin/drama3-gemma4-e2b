"""Child process for the kill test: runs the tool against a slowed-down stand-in server (fake_llama_server.py, 0.5 s a
reply), with the GPU shown as the server's own. Usage: tool_child.py <run dir> <lock path> <record path> <port>"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_fixtures  # noqa: F401,E402  (puts datagen/ and eval/ on sys.path)
import local_rewrite as lr  # noqa: E402


def main() -> int:
    run_dir, lock, record, port = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    parent = Path(run_dir).parent

    def query(*a, **k):
        apps = []
        if record.exists():
            apps = [(json.loads(record.read_text(encoding="utf-8"))["pid"], "llama-server.exe", 9000)]
        return lr.GpuState(used_mib=9000 if apps else 10, total_mib=32768, apps=apps, name="NVIDIA DRIVE-PG199-PROD")

    def server_cmd(exe, model, port_, ctx, parallel, threads):
        return [sys.executable, str(HERE / "fake_llama_server.py"), "--port", str(port_),
                "--record", str(record), "--delay", "0.5"]

    lr.query_gpu = query
    lr.build_server_cmd = server_cmd
    return lr.main(["run", "--dir", run_dir, "--lock-path", lock, "--model", str(parent / "m.gguf"),
                    "--log-dir", str(parent / "logs"), "--port", port, "--parallel", "1",
                    "--http-backoff", "0", "--guard-interval", "3600", "--ready-timeout", "60"])


if __name__ == "__main__":
    sys.exit(main())
