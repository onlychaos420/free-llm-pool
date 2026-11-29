"""free_llm_pool against real local HTTP servers playing free-tier providers: rankings, cooldowns from Retry-After,
plan-exhaustion benches that double, empty replies, too-large prompts, and hedging a silent model."""
import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from free_llm_pool import AllFailed, Pool, plan_gone, rank_models, retry_after_seconds


class Fake:
    """One fake provider. behaviour: model -> dict(kind=ok|status|empty, text, status, body, headers, delay)."""

    def __init__(self, models, behaviour):
        self.models, self.behaviour, self.calls = models, behaviour, []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"data": [{"id": m} for m in fake.models]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                b = fake.behaviour.get(req["model"], {"kind": "ok", "text": "hi"})
                fake.calls.append(req["model"])
                time.sleep(b.get("delay", 0))
                if b["kind"] == "status":
                    self.send_response(b["status"])
                    for k, v in (b.get("headers") or {}).items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(b.get("body", "").encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                text = "" if b["kind"] == "empty" else b["text"]
                try:
                    self._send(text)
                except (ConnectionError, OSError):
                    pass   # the pool hedged away and closed this one

            def _send(self, text):
                for piece in ([text[:2], text[2:]] if text else []):
                    chunk = {"choices": [{"delta": {"content": piece}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def run(coro):
    return asyncio.run(coro)


class Helpers(unittest.TestCase):
    def test_retry_after_forms(self):
        self.assertEqual(retry_after_seconds({"Retry-After": "30"}), 30.0)
        date = "Wed, 21 Oct 2015 07:28:00 GMT"
        self.assertAlmostEqual(retry_after_seconds({"retry-after": date}, now=1445412480 - 60), 60.0, delta=1)
        self.assertEqual(retry_after_seconds({}, "Rate limit reached. Please try again in 7m12s."), 432.0)
        self.assertIsNone(retry_after_seconds({}, "slow down"))

    def test_plan_gone(self):
        self.assertTrue(plan_gone(402, ""))
        self.assertTrue(plan_gone(403, '{"error":"free_tier_requires_subscription"}'))
        self.assertTrue(plan_gone(429, "Trial key limit reached: 1000 calls per month"))
        self.assertFalse(plan_gone(429, "Rate limit reached, try again in 2s"))
        self.assertFalse(plan_gone(401, "invalid api key"))

    def test_rank_models(self):
        strong, weak = rank_models(["llama-3.1-8b", "whisper-large", "gpt-oss-120b", "qwen3-32b"],
                                   ["gpt-oss-120b", "qwen3"])
        self.assertEqual(strong, ["gpt-oss-120b", "qwen3-32b"])
        self.assertEqual(weak, ["llama-3.1-8b"], "speech models are never chat candidates")


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.fakes = []
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "state.json"

    def tearDown(self):
        for f in self.fakes:
            f.close()
        self.tmp.cleanup()

    def _fake(self, models, behaviour):
        f = Fake(models, behaviour)
        self.fakes.append(f)
        return f

    def _pool(self, providers, **kw):
        return Pool(providers=providers, state_path=self.state, **kw)

    def test_strongest_model_answers(self):
        a = self._fake(["small-8b", "big-70b"], {"big-70b": {"kind": "ok", "text": "hello"}})
        ans = run(self._pool({"a": {"base": a.base, "prefer": ["70b"]}}).chat([{"role": "user", "content": "x"}]))
        self.assertEqual((ans.text, ans.provider, ans.model), ("hello", "a", "big-70b"))

    def test_rate_limit_uses_retry_after_and_moves_on(self):
        a = self._fake(["m1"], {"m1": {"kind": "status", "status": 429, "headers": {"Retry-After": "120"}}})
        b = self._fake(["m2"], {"m2": {"kind": "ok", "text": "from b"}})
        pool = self._pool({"a": {"base": a.base, "prefer": ["m"]}, "b": {"base": b.base, "prefer": ["m"]}})
        ans = run(pool.chat([{"role": "user", "content": "x"}]))
        self.assertEqual(ans.provider, "b")
        left = json.loads(self.state.read_text())["cool"]["a/m1"] - time.time()
        self.assertTrue(100 < left <= 121, left)

    def test_used_up_plan_benches_the_provider_and_doubles(self):
        a = self._fake(["m1"], {"m1": {"kind": "status", "status": 402, "body": "payment required"}})
        b = self._fake(["m2"], {"m2": {"kind": "ok", "text": "ok"}})
        provs = {"a": {"base": a.base, "prefer": ["m"]}, "b": {"base": b.base, "prefer": ["m"]}}
        run(self._pool(provs).chat([{"role": "user", "content": "x"}]))
        st = json.loads(self.state.read_text())
        self.assertAlmostEqual(st["bench"]["a"] - time.time(), 86400, delta=60)
        st["bench"]["a"] = time.time() - 1   # the day passed; still used up: two days
        self.state.write_text(json.dumps(st))
        run(self._pool(provs).chat([{"role": "user", "content": "x"}]))
        self.assertAlmostEqual(json.loads(self.state.read_text())["bench"]["a"] - time.time(), 2 * 86400, delta=60)
        calls = len(a.calls)
        run(self._pool(provs).chat([{"role": "user", "content": "x"}]))
        self.assertEqual(len(a.calls), calls, "a benched provider isn't even asked")

    def test_empty_reply_cools_the_model(self):
        a = self._fake(["m1"], {"m1": {"kind": "empty"}})
        b = self._fake(["m2"], {"m2": {"kind": "ok", "text": "real"}})
        pool = self._pool({"a": {"base": a.base, "prefer": ["m"]}, "b": {"base": b.base, "prefer": ["m"]}})
        self.assertEqual(run(pool.chat([{"role": "user", "content": "x"}])).text, "real")
        self.assertIn("a/m1", json.loads(self.state.read_text())["cool"])

    def test_too_large_prompt_moves_on_without_punishing(self):
        a = self._fake(["m1"], {"m1": {"kind": "status", "status": 413, "body": "request too large"}})
        b = self._fake(["m2"], {"m2": {"kind": "ok", "text": "fits"}})
        pool = self._pool({"a": {"base": a.base, "prefer": ["m"]}, "b": {"base": b.base, "prefer": ["m"]}})
        self.assertEqual(run(pool.chat([{"role": "user", "content": "x"}])).text, "fits")
        self.assertNotIn("a/m1", json.loads(self.state.read_text()).get("cool", {}))

    def test_a_silent_model_is_hedged(self):
        a = self._fake(["slow"], {"slow": {"kind": "ok", "text": "late", "delay": 3}})
        b = self._fake(["fast"], {"fast": {"kind": "ok", "text": "quick"}})
        pool = self._pool({"a": {"base": a.base, "prefer": ["slow"]}, "b": {"base": b.base, "prefer": ["fast"]}},
                          hedge_after=0.5)
        t0 = time.time()
        ans = run(pool.chat([{"role": "user", "content": "x"}]))
        self.assertEqual((ans.text, ans.provider), ("quick", "b"))
        self.assertLess(time.time() - t0, 2.5, "it didn't wait for the slow one")

    def test_missing_keys_skip_a_provider_and_all_failed_says_why(self):
        a = self._fake(["m1"], {"m1": {"kind": "status", "status": 500, "body": "boom"}})
        with mock.patch.dict(os.environ, {"NOPE_KEY": ""}):
            pool = self._pool({"a": {"base": a.base, "prefer": ["m"]},
                               "keyed": {"base": a.base, "key_env": "NOPE_KEY", "prefer": ["m"]}})
            with self.assertRaises(AllFailed) as ctx:
                run(pool.chat([{"role": "user", "content": "x"}]))
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertEqual(a.calls, ["m1"], "the keyless-in-this-env provider was skipped")

    def test_key_goes_only_in_the_header(self):
        seen = {}
        a = self._fake(["m1"], {"m1": {"kind": "ok", "text": "ok"}})
        orig = Pool._stream

        async def spy(self, http, name, model, messages, max_tokens, temperature, ev):
            seen["key"] = self._key(name)
            return await orig(self, http, name, model, messages, max_tokens, temperature, ev)
        with mock.patch.dict(os.environ, {"A_KEY": "sk-test-123"}), mock.patch.object(Pool, "_stream", spy):
            run(self._pool({"a": {"base": a.base, "key_env": "A_KEY", "prefer": ["m"]}}).chat(
                [{"role": "user", "content": "x"}]))
        self.assertEqual(seen["key"], "sk-test-123")
        self.assertNotIn("sk-test-123", self.state.read_text(), "keys never touch the state file")


if __name__ == "__main__":
    unittest.main()
