"""阶段 6A 的合成 MoE 标定与 TP/EP 物理账，全部在 CPU 执行。"""
import contextlib
import io
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from observer.recording import batch_fields
from observer.schema import write_row
from .calibrate_profile import fit, main, timing_windows, window_metrics
from .calibration_logs import service_settings
from .features import BatchSpec
from .model import CostModel
from .parallel import ParallelCostModel, estimate_tp_kv_blocks, validate_parallel
from .profile import DEFAULT_PROFILE, load_profile
from .registry import ARCH_REGISTRY

MOE = dict(num_experts=128, top_k=8)


def synthetic_moe(seed, *, ridge=512, sizes=(4, 16, 64, 256, 512, 1024, 2048)):
    rng = random.Random(seed)
    rows = []
    for group, size in enumerate(sizes * 6):
        for pos in range(7):
            n = rng.choice((1, 2, 4, 8, 16, 32, 64, 128))
            scheduled = [(str(i), rng.randint(32, 768), 16, 1) for i in range(n)]
            pt = size if pos == 3 else 0
            if pt:
                scheduled.append(("p", 0, pt, pt))
            row = batch_fields(scheduled, {})
            frac = 1 - (1 - 8 / 128) ** (n + pt)
            ms = (9 + 80 * frac + .04 * pt + .02 * max(0, pt - ridge) if pt else
                  5 + 80 * frac + .04 * n + .00002 * row["kv_tokens_sum"])
            i = len(rows)
            rows.append(row | dict(step_id=i, ts_wall_s=i+1, ts_mono_s=i, step_duration_ms=ms, schedule_ms=0,
                                   num_running_reqs=n+bool(pt), num_waiting_reqs=0, kv_blocks_total=5000, kv_blocks_used=0,
                                   kv_usage_perc=0., prefix_cached_tokens_admitted=0, finished_reqs_count=0,
                                   preempted_reqs=[]))
        mid = len(rows)-4
        neighbor = mid + (1 if group % 2 else -1)
        a, b = rows[mid], rows[neighbor]
        a["step_duration_ms"], b["step_duration_ms"] = b["step_duration_ms"], a["step_duration_ms"]
    return rows


def log_text(tp=1, ep=False):
    return f"""non-default args: {{'model': '/weights', 'served_model_name': ['sparse']}}
Initializing a V1 LLM engine (v0.34.0) max_seq_len=4096, kv_cache_dtype=auto, enable_prefix_caching=True enable_chunked_prefill=True
tensor_parallel_size={tp}, enable_expert_parallel={ep}
Chunked prefill is enabled with max_num_batched_tokens=4096
GPU KV cache size: 320000 tokens
5000 KV cache blocks
Using FLASH_ATTN attention backend
'max_decode_cudagraph_capture_requests': 256, 'max_prefill_cudagraph_capture_tokens': 512
"""


class Stage6aTests(unittest.TestCase):
    def test_moe_from_traces_and_heldout_curvature(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            log = dest / "service.log"
            log.write_text(log_text())
            meta = dict(version=1, profile_id="synthetic", model=dict(served_name="sparse", weights_path="/weights",
                        max_model_len=4096, architecture="moe", **MOE), gpu=dict(name_match="synthetic", min_sm_mhz=1),
                        baseline=dict(max_num_batched_tokens=4096, max_num_seqs=256, kv_cache_dtype="auto"))
            metadata = dest / "meta.json"
            metadata.write_text(json.dumps(meta))
            train = synthetic_moe(17)
            with (dest/"iterations.jsonl").open("w") as f:
                for row in train:
                    write_row(f, row)
            out = dest / "env.json"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--from-traces", "--meta", str(metadata), "--traces", str(dest), "--out", str(out)])
                dense = fit([train], "dense", None)
            env = load_profile(out)
            restored = CostModel.load(env.cost_path)
            self.assertEqual(restored.arch_params, MOE)
            self.assertEqual(restored.version, 3)
            self.assertAlmostEqual(restored.coefficients["pure_decode"]["moe_active_frac"], 80, places=7)
            self.assertAlmostEqual(restored.coefficients["prefill_or_mixed"]["moe_active_frac"], 80, places=7)
            holdout = synthetic_moe(32)
            restored.save(dest / "roundtrip.json")
            self.assertEqual(CostModel.load(dest/"roundtrip.json").predict_trace(holdout), restored.predict_trace(holdout))
            def scores(model):
                windows = timing_windows(holdout, model.prefill_ridge, architecture=model.architecture, arch_params=model.arch_params)
                return window_metrics(model, windows)
            moe, linear = scores(restored), scores(dense)
            self.assertLess(moe["window_wape_pct"], 3)
            self.assertGreater(linear["window_wape_pct"] - moe["window_wape_pct"], 10)
            with contextlib.redirect_stdout(io.StringIO()) as dry:
                main(["--run-cloud", "--dry-run", "--meta", str(metadata), "--out", str(out)])
            self.assertEqual(len(json.loads(dry.getvalue())), 4)
            log.write_text(log_text(2, True))
            settings = service_settings(log, meta)[1]
            self.assertEqual((settings["tensor_parallel_size"], settings["enable_expert_parallel"]), (2, True))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--from-traces", "--meta", str(metadata), "--traces", str(dest), "--out", str(out)])
            log.write_text(log_text().replace("tensor_parallel_size=1, enable_expert_parallel=False", ""))
            settings = service_settings(log, meta)[1]
            self.assertEqual((settings["tensor_parallel_size"], settings["enable_expert_parallel"]), (1, False))

    def test_registry_and_routing_boundaries(self):
        self.assertEqual(set(ARCH_REGISTRY), {"dense", "hybrid", "moe"})
        for params in ({}, {"num_experts": 1, "top_k": 1}, MOE | {"top_k": 0}, MOE | {"top_k": 129}, MOE | {"top_k": True}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                CostModel(architecture="moe", arch_params=params)
        model = CostModel(architecture="moe", arch_params=MOE | {"top_k": 128})
        self.assertEqual(model.features(BatchSpec(0, 0, 0, 0, 0, 0))["moe_active_frac"], 0.)
        self.assertEqual(model.features(BatchSpec(1, 1, 0, 0, 1, 1))["moe_active_frac"], 1.)

    def test_parallel_limits_and_kv(self):
        m = dict(architecture="dense", num_heads=12, num_kv_heads=2)
        for tp, dp, ep in [(0,1,False), (1,False,False), (16,1,False), (5,1,False), (3,1,False), (4,5,False), (2,1,True)]:
            with self.subTest(tp=tp, dp=dp, ep=ep), self.assertRaises(ValueError):
                validate_parallel(m, 16, tp, dp, ep)
        check = validate_parallel(m, 4, 4)
        self.assertEqual(check["kv_head_replicas"], 2)
        self.assertTrue(check["warnings"])
        with self.assertRaises(ValueError):
            validate_parallel(dict(architecture="moe", num_experts=7, top_k=2), 4, 4, ep=True)
        for tp, gib in [(1,20), (2,101), (4,263)]:
            self.assertEqual(estimate_tp_kv_blocks(20, tp, usable_vram_gib=81, weight_gib=61), gib)
        self.assertEqual(estimate_tp_kv_blocks(2000, 4, kv_head_replicas=2, usable_vram_gib=81, weight_gib=61), 13150)
        self.assertEqual(estimate_tp_kv_blocks(2000, 4, kv_head_replicas=2), 4000)

    def test_ring_bytes_and_kv_replication_cost(self):
        base = CostModel.load(load_profile(DEFAULT_PROFILE).cost_path)
        cfg = dict(architecture="dense", num_heads=64, num_kv_heads=2, num_hidden_layers=64, hidden_size=5120)
        step = BatchSpec(1, 1, 0, 0, 100, 100)
        empty = BatchSpec(0, 0, 0, 0, 0, 0)
        for alpha, bw, note_ms, si_ms in [(8,400,39.424,41.2893184), (30,30,515.84,540.710912)]:
            model = ParallelCostModel(base, cfg, 4, interconnect=dict(alpha_us=alpha, bw_gb_s=bw))
            # 笔记的 15360 MiB 近似为 15.36 GB；公式严格换算则为 16.10612736 GB。
            payload = 128 * 1.5 * 8192 * 2 * 5120
            self.assertAlmostEqual(model.beta_step_ms_per_tok * 8192, payload / (bw * 1e6))
            transfer_ms = model.beta_step_ms_per_tok * 8192
            self.assertAlmostEqual(model.alpha_step_ms + transfer_ms, si_ms)
            self.assertAlmostEqual(model.alpha_step_ms + transfer_ms * 1e6 / 2**20, note_ms)
            kv = base.coefficients["pure_decode"]["kv_tokens_sum"] * 100
            self.assertAlmostEqual(model.predict_trace([step, empty])[0],
                                   (base.predict_step(step) + kv) / 4 + model.alpha_step_ms + model.beta_step_ms_per_tok)
            self.assertEqual(model.predict_step(empty), 0)
        self.assertEqual(ParallelCostModel(base, cfg, 1).predict_trace([step, empty]), base.predict_trace([step, empty]))

    def test_ep_dispatch_combine_and_serialization(self):
        cfg = dict(architecture="moe", num_hidden_layers=4, hidden_size=256, **MOE)
        base = CostModel(architecture="moe", arch_params=MOE, parallel={"tensor_parallel_size": 1})
        base.coefficients = {p: dict.fromkeys(terms, 1.) for p, terms in base.terms.items()}
        link = dict(alpha_us=4, bw_gb_s=60, imbalance_factor=1.5, c_fixed_ms=2)
        tp = ParallelCostModel(base, cfg, 4, interconnect=link)
        ep = ParallelCostModel(base, cfg, 4, True, interconnect=link)
        layers = cfg["num_hidden_layers"]
        alpha = link["alpha_us"] / 1000
        payload = 2 * cfg["hidden_size"] / (link["bw_gb_s"] * 1e6)
        ring = 2 * .75 * payload
        routed = .75 * cfg["top_k"] * payload * link["imbalance_factor"]
        self.assertAlmostEqual(tp.alpha_step_ms, 2 + 2 * layers * alpha)
        self.assertAlmostEqual(tp.beta_step_ms_per_tok, 2 * layers * ring)
        self.assertEqual((tp.alpha_ep_ms, tp.beta_ep_ms_per_tok), (0, 0))
        self.assertAlmostEqual(ep.alpha_step_ms, 2 + layers * alpha)
        self.assertAlmostEqual(ep.beta_step_ms_per_tok, layers * ring)
        self.assertAlmostEqual(ep.alpha_ep_ms, 2 * layers * alpha)
        self.assertAlmostEqual(ep.beta_ep_ms_per_tok, 2 * layers * routed)
        step = BatchSpec(10,10,0,0,10,1)
        self.assertAlmostEqual(ep.predict_step(step) - tp.predict_step(step), layers * (alpha + 10 * (2 * routed - ring)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"cost.json"
            base.save(path)
            self.assertEqual(CostModel.load(path).parallel, base.parallel)

