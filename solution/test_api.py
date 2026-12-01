#!/usr/bin/env python3
"""Local API contract tests for solution/server.py (runs without GPU)."""

import io
import json
import os
import subprocess
import sys
import tarfile
import time
import unittest
import urllib.error
import urllib.request


BASE_URL = "http://127.0.0.1:8000"


def http_req(method, path, body=None, token=None, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = resp.read()
            return resp.status, (payload if raw else json.loads(payload))
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            return e.code, json.loads(payload)
        except Exception:
            return e.code, payload


def valid_job(job_id="test-01", tier="fast"):
    return {
        "job_id": job_id,
        "tier": tier,
        "lora": {"r": 16, "alpha": 32, "targets": ["q_proj", "v_proj"]},
        "train": {"lr": 2e-4, "epochs": 1, "batch_size": 2, "max_len": 128, "seed": 42},
        "examples": [
            {"instruction": "Say hi", "input": "", "output": "Hi!"},
            {"instruction": "Add 1+1", "output": "2"},
            {"instruction": "Say bye", "output": "Bye!"},
        ],
    }


class TestAPIContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = dict(os.environ, SOUP_MOCK_TRAIN="1")
        cls.proc = subprocess.Popen(
            [sys.executable, os.path.join(os.path.dirname(__file__), "server.py")],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for _ in range(50):
            try:
                code, _ = http_req("GET", "/v1/stats")
                if code == 200:
                    return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError("Server failed to start")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(timeout=5)

    def test_stats_and_validation(self):
        code, body = http_req("GET", "/v1/stats")
        self.assertEqual(code, 200)
        self.assertIn("submitted", body)

        bad_tier = valid_job()
        bad_tier["tier"] = "premium"
        self.assertEqual(http_req("POST", "/v1/jobs", bad_tier)[0], 400)

        bad_ex = valid_job()
        bad_ex["examples"] = [{"instruction": "only instruction"}]
        self.assertEqual(http_req("POST", "/v1/jobs", bad_ex)[0], 400)

    def test_duplicate_client_job_id_allowed(self):
        c1, r1 = http_req("POST", "/v1/jobs", valid_job("dup-id"))
        c2, r2 = http_req("POST", "/v1/jobs", valid_job("dup-id"))
        self.assertEqual(c1, 200)
        self.assertEqual(c2, 200)
        self.assertNotEqual(r1["job_id"], r2["job_id"])
        self.assertNotEqual(r1["token"], r2["token"])

    def test_auth_404_409_and_tar_format(self):
        code, r = http_req("POST", "/v1/jobs", valid_job("probe"))
        self.assertEqual(code, 200)
        for k in ("job_id", "token", "tier", "deadline"):
            self.assertIn(k, r)
        jid, tok = r["job_id"], r["token"]

        # Auth isolation checks
        self.assertEqual(http_req("GET", f"/v1/jobs/{jid}")[0], 404)
        self.assertEqual(http_req("GET", f"/v1/jobs/{jid}", token="wrong")[0], 404)
        self.assertEqual(http_req("GET", f"/v1/jobs/{jid}/adapter", token="wrong", raw=True)[0], 404)
        self.assertEqual(http_req("GET", "/v1/jobs/nonexistent", token=tok)[0], 404)

        # Wait until done
        for _ in range(50):
            c, st = http_req("GET", f"/v1/jobs/{jid}", token=tok)
            self.assertEqual(c, 200)
            if st["status"] == "done":
                self.assertEqual(st["done_steps"], st["total_steps"])
                break
            time.sleep(0.05)
        else:
            self.fail("Job did not finish in time")

        c, tar_bytes = http_req("GET", f"/v1/jobs/{jid}/adapter", token=tok, raw=True)
        self.assertEqual(c, 200)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
            names = {m.name for m in tf.getmembers()}
            self.assertEqual(names, {"adapter_config.json", "adapter_model.safetensors"})
            self.assertTrue(all(m.isreg() for m in tf.getmembers()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
