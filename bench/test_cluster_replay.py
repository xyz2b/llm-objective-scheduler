import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

from bench.cluster_replay import ROOT, load_trace, replay


class ClusterReplayTest(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.environ.get("QWEN32_TOKENIZER"), "精确长度复核需要冻结的 32B 分词器")
    def test_both_frozen_traces_fit_token_budgets(self):
        for path in (ROOT / "spec/examples").glob("cluster*.jsonl"):
            with self.subTest(trace=path.stem):
                self.assertTrue(load_trace(path, tokenizer=Path(os.environ["QWEN32_TOKENIZER"])))

    def test_frozen_trace_preserves_shared_blocks(self):
        path = ROOT / "spec/examples/cluster_agent_prefix.jsonl"
        items = load_trace(path)
        self.assertEqual(len(items), 48)
        prompts = {i["id"]: i["request"]["messages"][0]["content"].split() for i in items}
        self.assertEqual(prompts["a-0-0"][:-8], prompts["a-1-0"][:len(prompts["a-0-0"]) - 8])
        self.assertNotEqual(prompts["a-0-0"][:64], prompts["a-0-1"][:64])
        self.assertEqual([i["arrival_s"] for i in items], sorted(i["arrival_s"] for i in items))

    async def test_mixed_timeline_and_metrics(self):
        async def respond(req):
            cls = req.headers["x-request-class"]
            body = await req.json()
            if cls == "batch":
                return web.Response(status=429, headers={"x-llm-d-request-dropped-reason": "rejected-saturated"})
            events = [{"choices": [{"delta": {"content": "hello"}, "token_ids": [4]}]},
                      {"choices": [{"delta": {"content": "!"}, "token_ids": [7]}]},
                      {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 2}}]
            frames = ["data: " + json.dumps(e) for e in events]
            if body["messages"][0]["content"] != "truncate":
                frames.append("data: [DONE]")
            return web.Response(text="\n\n".join(frames) + "\n\n", content_type="text/event-stream")

        async def metrics(req):
            return web.Response(text='vllm:kv_cache_usage_perc{model_name="qwen"} 0.4\n')
        app = web.Application()
        app.router.add_post("/custom/chat/completions", respond)
        app.router.add_get("/metrics", metrics)
        async with TestServer(app) as server:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "trace.jsonl"
                rows = [dict(req_id=str(i), req_class=cls, prompt=text, arrival_s=at, output_tokens=2)
                        for i, (cls, text, at) in enumerate([
                            ("agent", "truncate", .08), ("batch", "skip", 0), ("chat", "hi", 0)])]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                for standard in (False, True):
                    args = argparse.Namespace(trace=path, spec=ROOT / "spec/examples/cluster_mixed_slo.json",
                                              url=str(server.make_url("/custom/chat/completions")),
                                              replicas=[str(server.make_url("")).rstrip("/")], model="qwen",
                                              no_gpu=True, tokenizer=None, out=Path(tmp) / str(standard), standard_openai=standard,
                                              interval=.02)
                    result = await replay(args)
                    chat, agent, batch = (result["classes"][k] for k in ("chat", "agent", "batch"))
                    self.assertEqual((chat["ok"], agent["other_error"], batch["http_429_shed"]), (1, 1, 1))
                    self.assertGreater(chat["goodput_rps"], 0)
                    self.assertEqual(chat["tbt_ms_p99"] is None, standard)
                    self.assertGreaterEqual(chat["tpot_ms_p99"], 0)
                    samples = next(iter(result["replicas"].values()))
                    self.assertGreaterEqual(samples["metrics_samples"], 2)
                    self.assertEqual(samples["kv_cache_usage_perc_peak"], .4)
                    logged = [json.loads(line) for line in (args.out / "requests.jsonl").read_text().splitlines()]
                    later = next(r for r in logged if r["id"] == "0")
                    self.assertGreaterEqual(later["send_s"] - min(r["planned_s"] for r in logged), .079)
                    self.assertEqual(next(r for r in logged if r["req_class"] == "batch")["drop_reason"], "rejected-saturated")
