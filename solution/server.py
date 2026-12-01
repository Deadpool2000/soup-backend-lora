#!/usr/bin/env python3
"""HTTP service for Soup Multi-LoRA Backend."""

import argparse
import hashlib
import hmac
import io
import json
import math
import os
import queue
import secrets
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

VALID_TIERS = {"fast", "batch"}
VALID_TARGETS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}


def validate_job_payload(data: Any) -> Tuple[bool, str]:
    """Validate POST /v1/jobs body according to spec section 1.3."""
    if not isinstance(data, dict):
        return False, "body must be a JSON object"

    tier = data.get("tier")
    if tier not in VALID_TIERS:
        return False, "invalid tier"

    lora = data.get("lora")
    if not isinstance(lora, dict):
        return False, "invalid lora"
    r = lora.get("r")
    alpha = lora.get("alpha")
    targets = lora.get("targets")
    if not isinstance(r, int) or r <= 0:
        return False, "invalid lora.r"
    if not isinstance(alpha, (int, float)) or alpha <= 0:
        return False, "invalid lora.alpha"
    if not isinstance(targets, list) or not targets or not all(
        isinstance(t, str) and t in VALID_TARGETS for t in targets
    ):
        return False, "invalid lora.targets"

    train = data.get("train")
    if not isinstance(train, dict):
        return False, "invalid train"
    lr = train.get("lr")
    epochs = train.get("epochs")
    batch_size = train.get("batch_size")
    max_len = train.get("max_len")
    seed = train.get("seed")
    if not isinstance(lr, (int, float)) or lr <= 0:
        return False, "invalid train.lr"
    if not isinstance(epochs, int) or epochs <= 0:
        return False, "invalid train.epochs"
    if not isinstance(batch_size, int) or batch_size <= 0:
        return False, "invalid train.batch_size"
    if not isinstance(max_len, int) or max_len <= 0:
        return False, "invalid train.max_len"
    if not isinstance(seed, int):
        return False, "invalid train.seed"

    examples = data.get("examples")
    if not isinstance(examples, list) or not examples:
        return False, "examples must be a non-empty list"
    for ex in examples:
        if not isinstance(ex, dict):
            return False, "example must be an object"
        if not isinstance(ex.get("instruction"), str) or not isinstance(ex.get("output"), str):
            return False, "example missing instruction or output"
        if "input" in ex and ex["input"] is not None and not isinstance(ex["input"], str):
            return False, "example input must be a string"

    return True, ""


def build_adapter_tar(config_bytes: bytes, weights_bytes: bytes) -> bytes:
    """Create an uncompressed tar containing exactly adapter_config.json and adapter_model.safetensors."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, content in (
            ("adapter_config.json", config_bytes),
            ("adapter_model.safetensors", weights_bytes),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mode = 0o644
            info.mtime = int(time.time())
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class JobStore:
    """Thread-safe registry for jobs, tokens, and results."""

    def __init__(self, scheduler: Optional[Any] = None) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.scheduler = scheduler
        self.fast_queue: "queue.Queue[str]" = queue.Queue()
        self.batch_queue: "queue.Queue[str]" = queue.Queue()
        self.stats = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "fast_submitted": 0,
            "batch_submitted": 0,
            "mock_mode": os.environ.get("SOUP_MOCK_TRAIN", "0") == "1",
        }

    def create_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        job_id = secrets.token_hex(8)
        token = secrets.token_hex(24)
        n_examples = len(payload["examples"])
        bs = payload["train"]["batch_size"]
        epochs = payload["train"]["epochs"]
        total_steps = math.ceil(n_examples / bs) * epochs
        tier = payload["tier"]
        now = time.time()
        est_deadline = int(now + (60 if tier == "fast" else 360))

        record = {
            "job_id": job_id,
            "token_hash": hashlib.sha256(token.encode()).hexdigest(),
            "tier": tier,
            "payload": payload,
            "status": "queued",
            "done_steps": 0,
            "total_steps": total_steps,
            "loss": None,
            "done_at": None,
            "created_at": now,
            "adapter_tar": None,
        }

        with self._lock:
            self._jobs[job_id] = record
            self.stats["submitted"] += 1
            if tier == "fast":
                self.stats["fast_submitted"] += 1
            else:
                self.stats["batch_submitted"] += 1

        if self.scheduler is not None:
            self.scheduler.submit_job(record)
        else:
            if tier == "fast":
                self.fast_queue.put(job_id)
            else:
                self.batch_queue.put(job_id)

        return {
            "job_id": job_id,
            "token": token,
            "tier": tier,
            "deadline": est_deadline,
        }

    def get_authorized_job(self, job_id: str, auth_header: Optional[str]) -> Optional[Dict[str, Any]]:
        if not auth_header or not auth_header.startswith("Bearer "):
            return None
        token = auth_header[7:].strip()
        if not token:
            return None
        tok_hash = hashlib.sha256(token.encode()).hexdigest()

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if not hmac.compare_digest(job["token_hash"], tok_hash):
                return None
            return dict(job)

    def update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)
                if fields.get("status") == "done":
                    self.stats["completed"] += 1
                elif fields.get("status") == "failed":
                    self.stats["failed"] += 1

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                **self.stats,
                "queued_fast": self.fast_queue.qsize(),
                "queued_batch": self.batch_queue.qsize(),
                "total_jobs": len(self._jobs),
            }


def mock_worker_loop(store: JobStore, stop_event: threading.Event) -> None:
    """Simulated trainer for local API/harness verification without a GPU."""
    while not stop_event.is_set():
        job_id = None
        try:
            job_id = store.fast_queue.get_nowait()
        except queue.Empty:
            try:
                job_id = store.batch_queue.get(timeout=0.05)
            except queue.Empty:
                continue

        job = store._jobs.get(job_id)
        if job is None:
            continue

        total_steps = job["total_steps"]
        store.update_job(job_id, status="running", done_steps=0)
        for step in range(1, total_steps + 1):
            time.sleep(0.01)
            store.update_job(job_id, done_steps=step, loss=round(2.0 / (step + 1), 4))

        lora = job["payload"]["lora"]
        cfg = json.dumps({
            "peft_type": "LORA",
            "r": lora["r"],
            "lora_alpha": lora["alpha"],
            "target_modules": lora["targets"],
            "lora_dropout": 0.0,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }).encode()
        tar_bytes = build_adapter_tar(cfg, b"MOCK_SAFETENSORS_WEIGHTS")
        store.update_job(
            job_id,
            status="done",
            done_steps=total_steps,
            done_at=time.time(),
            adapter_tar=tar_bytes,
        )


def make_handler(store: JobStore):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, body: Any) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, code: int, content_type: str, raw: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/v1/stats":
                self._send_json(200, store.get_stats())
                return

            parts = [p for p in path.split("/") if p]
            # /v1/jobs/{id} or /v1/jobs/{id}/adapter
            if len(parts) in (3, 4) and parts[0] == "v1" and parts[1] == "jobs":
                job_id = parts[2]
                job = store.get_authorized_job(job_id, self.headers.get("Authorization"))
                if job is None:
                    self._send_json(404, {"error": "not found"})
                    return

                if len(parts) == 3:
                    self._send_json(200, {
                        "status": job["status"],
                        "done_steps": job["done_steps"],
                        "total_steps": job["total_steps"],
                        "loss": job["loss"],
                        "done_at": job["done_at"],
                    })
                    return

                if parts[3] == "adapter":
                    if job["status"] != "done" or job["adapter_tar"] is None:
                        self._send_json(409, {"error": "adapter not ready"})
                        return
                    self._send_bytes(200, "application/x-tar", job["adapter_tar"])
                    return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/jobs":
                self._send_json(404, {"error": "not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return

            ok, err = validate_job_payload(data)
            if not ok:
                self._send_json(400, {"error": err})
                return

            res = store.create_job(data)
            self._send_json(200, res)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    store = JobStore()
    stop_event = threading.Event()
    if os.environ.get("SOUP_MOCK_TRAIN", "0") == "1":
        worker = threading.Thread(target=mock_worker_loop, args=(store, stop_event), daemon=True)
        worker.start()
    else:
        from engine import MultiLoraScheduler

        scheduler = MultiLoraScheduler(store)
        store.scheduler = scheduler
        scheduler.start(stop_event)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"Soup Multi-LoRA server listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
