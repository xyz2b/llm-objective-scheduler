import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import plans
import fp8_probe
import plot_sweep
import results
import run_sweep
import server
import workloads

HERE = Path(__file__).resolve().parent
DEFAULT = dict(model="qwen3-32b", version="0.34.0", max_model_len=32768,
               max_num_seqs=256, max_num_batched_tokens=8192, kv_cache_dtype="auto")


class ConfigTests(unittest.TestCase):
    def test_json_yaml_and_limits(self):
        import yaml
        cfg = plans.plan("grid", (6, 1, 3))
        with tempfile.TemporaryDirectory() as tmp:
            for suffix, dump in ((".json", json.dumps), (".yaml", yaml.safe_dump)):
                p = Path(tmp) / ("plan" + suffix)
                p.write_text(dump(cfg))
                loaded = run_sweep.load_plan(p)
                self.assertEqual(len(loaded["grid"]), 11)
                self.assertEqual(sum(len(e["tasks"]) for e in loaded["grid"]), 33)
                self.assertEqual(loaded["output"].parent, p.parent.resolve() / "results")
            for bad in ({"count": 4, "duration": 4}, {"count": 0}, {"rate": float("nan")}, {"workload": "x"}):
                p.write_text(yaml.safe_dump(cfg | {"tasks": [cfg["tasks"][0] | bad]}))
                with self.assertRaises(ValueError):
                    run_sweep.load_plan(p)
        self.assertEqual(results.expected_count({"duration": 2, "rate": 4}, 206, 400), 8)
        with self.assertRaises(ValueError):
            results.expected_count({"count": 401}, 206, 400)

    def test_cloud_log_extraction_and_commands(self):
        log = results.BENCH / "results/2026-11-23_stage0/32b_startup.log"
        # 本地有归档，单独同步 sweep/ 至云端时使用同格式的最小日志。
        if not log.is_file():
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "startup.log"
                log.write_text("1784 KV cache blocks\nGPU KV cache size: 114,176 tokens\nUsing FLASH_ATTN attention backend")
                info = server.log_info(log)
        else:
            info = server.log_info(log)
        self.assertEqual((info["kv_tokens"], info["kv_blocks"], info["attention_backend"]), (114176, 1784, "FLASH_ATTN"))
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "startup.log"
            log.write_text("23921 KV cache blocks\nGPU KV cache size: 1,530,944 tokens\n"
                           "Using AttentionBackendEnum.TRITON_MLA backend.\nUsing FLASH_ATTN MLA prefill backend.")
            self.assertEqual(server.log_info(log)["attention_backend"], "TRITON_MLA")
        cmd = server.command("qwen3-32b", {"max_num_seqs": 8})
        self.assertEqual(cmd[cmd.index("--max-model-len")+1], "32768")
        self.assertEqual(cmd[cmd.index("--host")+1], "127.0.0.1")
        self.assertNotIn("--gpu-memory-utilization", cmd)

    def test_fourth_slo_rate_keeps_measured_bracket(self):
        from refine_slo import fourth_rate
        self.assertEqual(fourth_rate([(1, 800), (2, 1000), (3, 1300)], 1000), 2.5)
        self.assertEqual(fourth_rate([(1, 1100), (2, 1700), (3, 1800)], 1000), .5)
        self.assertEqual(fourth_rate([(1, 500), (2, 800), (3, 900)], 1000), 3.6)

    def test_calibration_and_manual_candidates(self):
        cfg = run_sweep.load_plan(HERE / "calibration.json")
        self.assertEqual({r["workload"] for r in cfg["grid"][0]["tasks"]}, set(plans.N))
        plan = plans.plan("candidate", (8, 2, 4), ("512,64", "8192,64", "16384,64"))
        self.assertEqual((len(plan["grid"]), len(plan["tasks"])), (4, 12))
        with self.assertRaises(ValueError):
            plans.plan("candidate", (8, 2, 4), ("512,64",)*3)


class DatasetTests(unittest.TestCase):
    def test_all_frozen_requests(self):
        seen = set()
        for workload, (_, items, sha) in run_sweep.datasets().items():
            self.assertEqual(len(items), 400)
            for i, row in enumerate(items):
                body = row["request"]
                text = body["messages"][0]["content"]
                first = text.rstrip("0123456789")
                self.assertNotIn(first, seen)
                seen.add(first)
                n, out = workloads.LENGTHS[row["kind"]]
                self.assertLessEqual(abs(row["input_tokens"]-n), 5)
                self.assertEqual((body["max_completion_tokens"], body["temperature"], body["ignore_eos"]), (out, 0, True))
                self.assertEqual(row["id"], f"{workload}-{i:05d}")
            if workload == "mixed":
                for i in range(0, len(items), 5):
                    self.assertEqual(Counter(r["kind"] for r in items[i:i+5]), {"short": 4, "long": 1})
        self.assertEqual(len(seen), 1200)

    @unittest.skipUnless(os.environ.get("QWEN32_TOKENIZER"), "设置 QWEN32_TOKENIZER 后重建全部 1200 条")
    def test_rebuild_with_exact_model_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = workloads.generate(Path(os.environ["QWEN32_TOKENIZER"]), Path(tmp))
            self.assertEqual(rebuilt, json.loads((HERE / "datasets/stats.json").read_text()))
            for name in plans.N:
                self.assertEqual((Path(tmp)/f"{name}.jsonl").read_bytes(), (HERE/"datasets"/f"{name}.jsonl").read_bytes())

    @unittest.skipUnless(os.environ.get("QWEN32_TOKENIZER"), "长上下文探针需固定分词器")
    def test_fp8_probe_checks_length_and_answer(self):
        model_dir = Path(os.environ["QWEN32_TOKENIZER"])
        _, encode = workloads.chat_encoder(model_dir)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(server.MODELS, {"qwen3-32b": (model_dir, "hermes")}), \
                patch.object(fp8_probe.subprocess, "run") as tool_probe:
            for answer in ("The archive code is LEMON-4729.", "乱码"):
                def respond(req, timeout):
                    n = len(encode(json.loads(req.data)["messages"]))
                    self.assertLessEqual(abs(n - 4096), 5)
                    return io.BytesIO(json.dumps({"choices": [{"message": {"content": answer}}],
                                                 "usage": {"prompt_tokens": n}}).encode())
                with patch.object(fp8_probe, "urlopen", respond):
                    if answer.startswith("The"):
                        fp8_probe.check("qwen3-32b", Path(tmp))
                    else:
                        with self.assertRaisesRegex(ValueError, "逐字核对"):
                            fp8_probe.check("qwen3-32b", Path(tmp))
            tool_probe.side_effect = fp8_probe.subprocess.CalledProcessError(1, "verify_tools.py")
            answer = "The archive code is LEMON-4729."
            (Path(tmp) / "long_probe.json").unlink()
            with patch.object(fp8_probe, "urlopen", respond), self.assertRaisesRegex(ValueError, "工具调用探针失败"):
                fp8_probe.check("qwen3-32b", Path(tmp))
            self.assertTrue((Path(tmp) / "long_probe.json").is_file())
            self.assertEqual(tool_probe.call_count, 3)


class AnalysisTests(unittest.TestCase):
    def point(self, phase="grid", w="mixed", **changes):
        row = dict(phase=phase, workload=w, model="qwen3-32b", series="main", default=True, config_id="default",
                   max_num_seqs=64, max_num_batched_tokens=8192, kv_cache_dtype="auto",
                   rate=4, salt="a", engine_id="boot", dataset_sha256="x", mixed_sha256="x", protocol_sha256="v",
                   seed=206, count=250, num_requests_running_peak=10, kv_cache_usage_perc_peak=.5,
                   num_preemptions_total_delta=0)
        row.update(dict.fromkeys(results.REPRO, 100))
        for k in ("short", "long"):
            row.update({k+"_"+m: 100 for m in ("sent", "ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p50", "tbt_ms_p99")})
        return row | changes

    def test_gate_uses_all_eight_observations_and_same_service(self):
        a = self.point("repeat1")
        b = self.point("repeat2", salt="b", tpot_ms_p99=105)
        self.assertEqual(len(run_sweep.gate([a, b], a, 4)), 8)
        for change in ({"tpot_ms_p99": 105.01}, {"engine_id": "other"}, {"salt": "a"}, {"rate": 5}):
            with self.assertRaises(ValueError):
                run_sweep.gate([a, b | change], a, 4)

    def test_slo_uses_measured_points_and_relaxed_bound(self):
        default = self.point("candidate", ttft_ms_p99=1400, output_tokens_s=80, requests_s=1)
        faster = default | dict(config_id="tuned", default=False, max_num_seqs=32, output_tokens_s=120, requests_s=1.5)
        table = plot_sweep.best_table([default, faster, faster | {"ttft_ms_p99": 2100, "output_tokens_s": 999}])
        self.assertFalse(table[0]["best_feasible"])
        self.assertEqual(table[-1]["best_config_id"], "tuned")
        self.assertEqual(table[-1]["change_pct"], 50)

    def test_figures_and_split_tables(self):
        rows = [self.point(w=w) for w in plans.N] + [self.point(p) for p in ("calibration", "candidate", "fp8")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plot_sweep.render(rows, out)
            for name in ("calibration", "budget_workloads", "mixed_ttft_itl", "mixed_subsets",
                         "seqs_throughput_latency", "seqs_workloads", "slo_mixed"):
                self.assertTrue((out/(name+".png")).read_bytes().startswith(b"\x89PNG"))
            with (out / "mixed_subsets.csv").open() as f:
                self.assertEqual({r["workload"] for r in csv.DictReader(f)}, {"short", "long"})
            self.assertTrue((out / "slo_best.csv").exists())


class EndToEndTest(unittest.TestCase):
    def test_streaming_failure_resume_and_hashes(self):
        received = []
        items = run_sweep.datasets()["mixed"][1]
        inputs = {r["request"]["messages"][0]["content"]: r["input_tokens"] for r in items}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def reply(self, body):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def do_GET(self):
                self.reply(b'vllm:num_requests_running{engine="0"} 2\nvllm:kv_cache_usage_perc{engine="0"} .1\n'
                           b'vllm:num_preemptions_total{engine="0"} 0\nvllm:prefix_cache_hits_total{engine="0"} 0\n')
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                n = body["max_completion_tokens"]
                frames = [dict(choices=[dict(token_ids=[7]*n)]),
                          dict(choices=[], usage=dict(prompt_tokens=inputs[body["messages"][0]["content"]], completion_tokens=n))]
                self.reply(("".join("data: "+json.dumps(r)+"\n\n" for r in frames)+"data: [DONE]\n\n").encode())

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            out = Path(tmp)
            http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=http.serve_forever, daemon=True).start()
            stack.callback(http.server_close)
            stack.callback(http.shutdown)
            for name, value in (("PY", Path(sys.executable)), ("URL", f"http://127.0.0.1:{http.server_port}")):
                stack.enter_context(patch.object(server, name, value))
            stack.enter_context(patch.object(server, "stop"))
            starts = []
            def launch(model, params, folder):
                starts.append(params)
                if params.get("max_num_seqs") == 8:
                    raise RuntimeError("模拟启动 OOM")
                log = folder / "startup.log"
                log.write_text("GPU KV cache size: 114,176 tokens\n1784 KV cache blocks\n")
                results.json_file(folder / "command.json", server.command(model, params))
                return {"log": str(log)}
            stack.enter_context(patch.object(server, "launch", launch))
            @contextlib.contextmanager
            def gpu(path):
                path.write_text("2026/11/23 00:00:00.000, 48, 2048, 250, 56, 2000\n")
                yield
            stack.enter_context(patch.object(server, "gpu_samples", gpu))
            task = dict(phase="calibration", workload="mixed", rate=50, count=5)
            plan = {"model":"qwen3-32b", "output":".", "tasks":[task, task | {"rate": 51}],
                    "grid":[{"id":"broken", "params":{"max_num_seqs":8}}, {"id":"default","params":{}}]}
            path = out / "config.json"
            results.json_file(path, plan)
            results.json_file(out / "vllm_defaults.json", DEFAULT)
            with self.assertRaisesRegex(RuntimeError, "1 项失败"):
                run_sweep.run(run_sweep.load_plan(path), False)
            self.assertEqual(len(starts), 2)
            rows = results.collect(out)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all((r["short_sent"], r["long_sent"], r["ok"]) == (4, 1, 5) for r in rows))
            self.assertEqual(len(received), 16)
            self.assertEqual(len({b["cache_salt"] for b in received}), 8)
            self.assertTrue(all(b["temperature"] == 0 and b["ignore_eos"] and "max_tokens" not in b for b in received))
            plan["grid"] = plan["grid"][1:]
            results.json_file(path, plan)
            run_sweep.run(run_sweep.load_plan(path), False)
            self.assertEqual(len(received), 16)
            detail = next((out / "runs" / rows[0]["run_dir"] / "data").glob("*_metrics.jsonl"))
            detail.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "断点校验失败"):
                results.collect(out)
            run_sweep.run(run_sweep.load_plan(path), False)
            self.assertEqual(len(received), 24)
            self.assertEqual(len(starts), 3)
            self.assertEqual(len(results.collect(out)), 2)
            # 走真实 benchmark 的时长窗口，并验证成功但 usage 异常的响应不能发布。
            timed = {k: v for k, v in task.items() if k != "count"}
            plan["tasks"] = [timed | {"duration": .2}]
            results.json_file(path, plan)
            run_sweep.run(run_sweep.load_plan(path), False)
            n = results.expected_count(plan["tasks"][0], 206, 400)
            self.assertEqual(len(received), 24 + 3 + n)
            for content in inputs:
                inputs[content] += 1
            plan["tasks"] = [task | {"rate": 52}]
            results.json_file(path, plan)
            with self.assertRaisesRegex(RuntimeError, "1 项失败"):
                run_sweep.run(run_sweep.load_plan(path), False)
            self.assertEqual(len(results.collect(out)), 3)


if __name__ == "__main__":
    unittest.main()

