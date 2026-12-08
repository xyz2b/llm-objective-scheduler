import json
import time
import unittest

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from benchmark import percentile, request, summarize, summarize_metrics


class MetricsTest(unittest.TestCase):
    def test_streams_overlap_errors_and_packet_coalescing(self):
        rows = [dict(send_s=0, token_s=[1, 1.5, 1.5], end_s=2, output_tokens=3, error=None),
                dict(send_s=1, token_s=[3], end_s=4, output_tokens=1, error=None),
                dict(send_s=2, token_s=[3.5], end_s=5, output_tokens=1, error="断流")]
        s = summarize(rows, 5)
        self.assertEqual(s["ttft_ms_p50"], 1500)
        self.assertEqual(s["ttft_ms_p90"], 1900)
        self.assertEqual(s["ttft_ms_p99"], 1990)
        self.assertEqual(s["tbt_ms_p50"], 250)
        self.assertEqual(s["tbt_ms_p99"], 495)
        self.assertEqual(s["e2e_ms_p50"], 2500)
        self.assertEqual(s["e2e_ms_p99"], 2990)
        self.assertEqual(s["requests_s"], 0.4)
        self.assertEqual(s["output_tokens_s"], 0.8)
        self.assertAlmostEqual(s["error_rate"], 1/3)
        self.assertEqual(s["tpot_ms_p99"], 500)
        self.assertEqual(s["tpot_eligible"], 1)
        self.assertEqual(s["goodput_rps"], 0)
        self.assertEqual(summarize(rows, 5, 1000, 500)["goodput_rps"], 0.2)
        self.assertEqual(summarize(rows, 5, 999, 500)["goodput_rps"], 0)

    def test_metrics_use_gauge_peaks_and_counter_deltas(self):
        s = summarize_metrics([{"values": {"num_preemptions_total": 50, "kv_cache_usage_perc": .8}},
                               {"values": {}, "error": "timeout"},
                               {"values": {"num_preemptions_total": 53, "kv_cache_usage_perc": .2}}])
        self.assertEqual(s["num_preemptions_total_delta"], 3)
        self.assertEqual(s["kv_cache_usage_perc_peak"], .8)
        self.assertEqual(s["metrics_errors"], 1)
        self.assertIsNone(s["num_requests_waiting_peak"])

    def test_empty_and_single_token(self):
        self.assertIsNone(percentile([], 99))
        self.assertEqual(percentile([7], 99), 7)
        self.assertIsNone(summarize([], 1)["ttft_ms_p50"])
        self.assertIsNone(summarize([dict(error="HTTP 500")], 1)["tbt_ms_p99"])


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_tool_delta_and_usage_trailer(self):
        async def stream(req):
            body = await req.json()
            self.assertTrue(body["stream_options"]["include_usage"])
            events = [{"choices": [{"delta": {"role": "assistant"}}]},
                      {"choices": [{"token_ids": [17, 23], "delta": {"tool_calls": []}}]},
                      {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}}]
            frames = ["data: " + json.dumps(e) for e in events]
            if body["model"] == "complete":
                frames.append("data: [DONE]")
            return web.Response(text="\n\n".join(frames)+"\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", stream)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            for model in ("complete", "incomplete"):
                row = await request(session, str(server.make_url("")).rstrip("/"), model,
                                    {"id": "probe", "request": {}}, time.perf_counter, 0)
                self.assertEqual(row["token_ids"], [17, 23])
                self.assertEqual(row["multi_id_chunks"], 1)
                self.assertEqual(row["first_s"], row["token_s"][0])
                self.assertEqual(row["input_tokens"], 12)
                self.assertEqual(row["error"] is None, model == "complete")

