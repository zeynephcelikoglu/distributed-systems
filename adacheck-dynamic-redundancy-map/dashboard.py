import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
POLICIES = ("all", "static", "static_verified", "periodic", "adaptive", "full")
SCENARIOS = ("both", "stable", "announced", "unannounced")
TRIAL_ID = re.compile(r"trial-[a-z0-9_]{8}")


def integer(data, name, low, high):
    value = data.get(name)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} alanı {low} ile {high} arasında bir tam sayı olmalı.")
    return value


def validate_config(data):
    if not isinstance(data, dict):
        raise ValueError("Deney ayarları bir JSON nesnesi olmalı.")
    mode, scenario = data.get("mode"), data.get("scenario")
    if mode not in POLICIES or scenario not in SCENARIOS:
        raise ValueError("Geçerli bir politika ve senaryo seç.")
    steps = integer(data, "steps", 2 if scenario == "stable" else 3, 120)
    interval = integer(data, "checkpoint_every", 1, steps)
    changes = [] if scenario == "stable" else data.get("change_steps", [data.get("change_at")])
    if scenario != "stable" and (
        not isinstance(changes, list) or not changes
        or any(type(step) is not int or not 3 <= step <= steps for step in changes)
        or len(set(changes)) != len(changes)
    ):
        raise ValueError(f"Değişim adımları 3–{steps} arasında ve birbirinden farklı olmalı.")
    return dict(mode=mode, scenario=scenario, steps=steps,
                checkpoint_every=interval, change_steps=sorted(changes))


def history():
    return [
        path.parent.name
        for path in sorted(RUNS.glob("trial-*/results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if TRIAL_ID.fullmatch(path.parent.name)
    ][:30]


def load_trial(name):
    if not TRIAL_ID.fullmatch(name):
        raise FileNotFoundError(name)
    directory = RUNS / name
    results = json.loads((directory / "results.json").read_text())
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else None
    for result in results:
        for row in result["checkpoints"]:
            manifest = directory / result["scenario"] / result["policy"] / f"step-{row['step']:03d}" / "manifest.json"
            if manifest.is_file():
                row["representatives"] = json.loads(manifest.read_text())["representatives"]
    return {"id": name, "results": results, "config": config, "status": "complete"}


class Experiment:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None
        self.process = None
        self.logs = deque(maxlen=250)

    def start(self, config):
        with self.lock:
            if self.job and self.job["status"] == "running":
                return False
            self.logs.clear()
            self.job = {"id": None, "config": config, "status": "running", "results": []}
            threading.Thread(target=self.run, args=(config,), daemon=True).start()
            return True

    def run(self, config):
        command = [
            sys.executable, "-m", "torch.distributed.run",
            "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1", f"--rdzv-id={uuid4()}",
            "--nproc-per-node=4", str(ROOT / "demo.py"), "--events",
        ]
        for name in ("mode", "scenario", "steps", "checkpoint_every"):
            command.extend(("--" + name.replace("_", "-"), str(config[name])))
        for step in config["change_steps"]:
            command.extend(("--change-at", str(step)))
        env = os.environ.copy()
        if sys.platform == "darwin":
            env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        exit_code = None
        try:
            process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True,
            )
            with self.lock:
                self.process = process
            with process.stdout as output:
                for line in output:
                    with self.lock:
                        self.accept_line(line.rstrip())
            exit_code = process.wait()
        except (OSError, ValueError) as error:
            with self.lock:
                self.logs.append(str(error))
        finally:
            with self.lock:
                self.job["status"] = "complete" if exit_code == 0 and self.job["id"] else "failed"
                self.job["exit_code"] = exit_code
                self.process = None

    def accept_line(self, line):
        if not line.startswith("@@adacheck "):
            self.logs.append(line)
            if line.startswith("Results: "):
                self.job["id"] = Path(line.removeprefix("Results: ")).parent.name
                self.job.update(load_trial(self.job["id"]))
                self.job["status"] = "running"
            return
        event = json.loads(line.removeprefix("@@adacheck "))
        match event["kind"]:
            case "trial":
                self.job["results"].append({
                    "scenario": event["scenario"], "policy": event["policy"],
                    "profiling_steps": [], "checkpoints": [],
                })
            case "layout":
                self.job["results"][-1]["layout_step"] = event["step"]
            case "profile":
                trial = self.job["results"][-1]
                trial["profiling_steps"].append(event["step"])
                trial["profile_ms_rank0"] = event["total_ms"]
            case "checkpoint":
                self.job["results"][-1]["checkpoints"].append(event["row"])

    def close(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


class Handler(BaseHTTPRequestHandler):
    def send_data(self, body, media_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", media_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_data(json.dumps(data, ensure_ascii=False).encode(), "application/json", status)

    def do_GET(self):
        if self.headers.get("Host") != self.server.address:
            self.send_json({"error": "Dashboard’u yerel adresinden aç."}, HTTPStatus.FORBIDDEN)
        elif self.path in ASSETS:
            name, media_type = ASSETS[self.path]
            self.send_data((ROOT / "dashboard" / name).read_bytes(), media_type)
        elif self.path == "/api/history":
            self.send_json(history())
        elif self.path == "/api/recovery":
            paths = sorted(
                [*RUNS.glob("recovery-*/recovery.json"), *RUNS.glob("*/recovery-*/recovery.json")],
                key=lambda p: p.stat().st_mtime,
            )
            try:
                report = json.loads(paths[-1].read_text()) if paths else None
                self.send_json(report)
            except (OSError, ValueError):
                self.send_json({"error": "Kurtarma raporu okunamadı."}, HTTPStatus.UNPROCESSABLE_ENTITY)
        elif self.path == "/api/live":
            experiment = self.server.experiment
            with experiment.lock:
                state = json.dumps({"job": experiment.job, "logs": list(experiment.logs)})
            self.send_data(state.encode(), "application/json")
        elif self.path.startswith("/api/trials/"):
            try:
                self.send_json(load_trial(self.path.removeprefix("/api/trials/")))
            except FileNotFoundError:
                self.send_json({"error": "Deney kaydı bulunamadı."}, HTTPStatus.NOT_FOUND)
            except (OSError, ValueError, KeyError, TypeError):
                self.send_json({"error": "Deney kaydı okunamadı."}, HTTPStatus.UNPROCESSABLE_ENTITY)
        else:
            self.send_json({"error": "Sayfa bulunamadı."}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.headers.get("Host") != self.server.address or self.headers.get("Origin") != self.server.url:
            self.send_json({"error": "Deneyi dashboard sayfasından başlat."}, HTTPStatus.FORBIDDEN)
            return
        if self.path != "/api/run":
            self.send_json({"error": "Sayfa bulunamadı."}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096 or self.headers.get_content_type() != "application/json":
                raise ValueError("Deney ayarları okunamadı.")
            config = validate_config(json.loads(self.rfile.read(length)))
        except ValueError as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        if not self.server.experiment.start(config):
            self.send_json({"error": "Bir deney zaten çalışıyor."}, HTTPStatus.CONFLICT)
            return
        self.send_json({"status": "running"}, HTTPStatus.ACCEPTED)

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description="Yerel AdaCheck dashboard’u")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Dashboard’u tarayıcıda aç")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.address = f"127.0.0.1:{server.server_port}"
        server.url = f"http://{server.address}"
        server.experiment = Experiment()
        print(f"AdaCheck dashboard: {server.url}", flush=True)
        if args.open:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.experiment.close()


if __name__ == "__main__":
    main()
