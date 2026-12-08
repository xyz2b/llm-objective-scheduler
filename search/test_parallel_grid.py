"""多副本整机指标、拓扑选择、实测并行档与下发预演。"""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from apply.deployer import plan
from bench.benchmark import summarize
from cost_model.model import CostModel
from cost_model.profile import DEFAULT_PROFILE, ROOT, EnvironmentProfile, load_profile, save_profile
from simulator import EngineConfig, RequestSpec, simulate
from spec import parse
from spec.test_spec import objective
from sweep import server
from .cli import inputs
from .parallel_grid import replica_metrics, search


def profile():
    doc = load_profile(DEFAULT_PROFILE).document()
    doc["model"].update(num_heads=64, num_kv_heads=8, hidden_size=5120, num_hidden_layers=64)
    doc["gpu"].update(usable_vram_gib=81, weight_gib=61)
    return EnvironmentProfile(**doc)


class ParallelGridTests(unittest.TestCase):
    def test_dp_uses_one_clock_and_all_token_samples(self):
        reqs = [RequestSpec(str(i), i*.7, 32+i*20, 3+i%4, req_class="short" if i%2 else "long") for i in range(7)]
        env = profile()
        base = CostModel.load(env.cost_path)
        cfg = EngineConfig(512, 16, 2000, measurement_duration_s=8)
        for dp in (1, 2, 4, 8):
            got = replica_metrics(reqs, cfg, base, dp)
            records = [record for i in range(min(dp,len(reqs))) for record in simulate(reqs[i::dp], cfg, base).records]
            expected = summarize(records, max(8, max(r["end_s"] for r in records)))
            for k in ("ttft_ms_p99", "tbt_ms_p99", "requests_s", "output_tokens_s", "goodput_rps"):
                self.assertEqual(got[k], expected[k])
            short = [r for r in records if int(r["id"])%2]
            self.assertEqual(got["short_tbt_ms_p99"], summarize(short, expected["seconds"])["tbt_ms_p99"])

    def test_pcie_objectives_and_apply_dry_run(self):
        env = profile()
        space = dict(max_num_batched_tokens=[512, 8192], max_num_seqs=[16, 64, 256])
        for metric, direction, rate, winner in [("tbt_ms_p99","minimize",4,4), ("output_tokens_s","maximize",1000,1)]:
            spec = parse(objective(search_space=space, primary=dict(metric=metric, direction=direction),
                                   workload=dict(name="mixed", rate=rate, count=250)))
            reqs, _ = inputs(spec, ROOT)
            result = search(spec, reqs, 4, {(1,False):env}, interconnect="pcie")
            self.assertEqual({(r["parallel"]["tp"], r["parallel"]["dp"]) for r in result["candidates"]}, {(1,4),(2,2),(4,1)})
            rec = result["recommended"]
            self.assertEqual(rec["parallel"]["tp"], winner)
            self.assertTrue(all(r["source"] == "estimated" for r in result["candidates"]))
            p = plan(result)
            self.assertEqual(p["gpu_count"], 4)
            if winner == 4:
                self.assertEqual(rec["params"]["max_num_batched_tokens"], 512)
                self.assertEqual(p["cmd"][p["cmd"].index("--tensor-parallel-size")+1], "4")
            else:
                self.assertEqual([r["env"]["CUDA_VISIBLE_DEVICES"] for r in p["replicas"]], ["0","1","2","3"])
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"rec.json"
                path.write_text(json.dumps(result))
                out = subprocess.check_output([sys.executable, "-m", "apply.cli", str(path), "--dry-run"], cwd=ROOT, text=True)
                if winner == 1:
                    for i in range(4):
                        self.assertTrue(any(f"CUDA_VISIBLE_DEVICES={i} " in line and f"--port {8000+i} " in line
                                            for line in out.splitlines()))
                else:
                    self.assertIn("--tensor-parallel-size 4", out)
            middle = next(r for r in result["candidates"] if r["parallel"]["tp"] == 2)
            two = plan(result | {"recommended":middle})["replicas"]
            self.assertEqual([r["env"]["CUDA_VISIBLE_DEVICES"] for r in two], ["0,1","2,3"])
            self.assertTrue(all(r["cmd"][r["cmd"].index("--tensor-parallel-size")+1] == "2" for r in two))
            with self.assertRaises(ValueError):
                plan(result | {"recommended": rec | {"source":"measured"}})

    def test_extra_measured_moe_profile_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = dict(num_experts=8, top_k=2)
            for tp, ep in [(1,False), (2,True)]:
                doc = profile().document()
                doc["model"].update(architecture="moe", **params)
                doc["gpu"].update(count=tp, interconnect="nvlink")
                doc["baseline"].update(tensor_parallel_size=tp, enable_expert_parallel=ep)
                base = CostModel(architecture="moe", arch_params=params,
                                 parallel=dict(tensor_parallel_size=tp, enable_expert_parallel=ep))
                base.coefficients = {p: {k: float(k=="base")/tp for k in terms} for p, terms in base.terms.items()}
                cost = root / f"cost{tp}.json"
                base.save(cost)
                doc["cost_model"] = {"path":str(cost)}
                save_profile(EnvironmentProfile(**doc), root / f"env{tp}.json")
            spec = objective(search_space=dict(max_num_batched_tokens=[8192],max_num_seqs=[1024]), workload=dict(name="mixed",rate=10,count=2))
            path = root/"spec.json"
            path.write_text(json.dumps(spec))
            subprocess.run([sys.executable, "-m", "search.cli", str(path), "--profile", str(root/"env1.json"),
                            "--gpu-count", "2", "--extra-profiles", str(root/"env2.json"), "--out", tmp],
                           cwd=ROOT, capture_output=True, check=True)
            result = json.loads((root/"recommendation.json").read_text())
            measured = next(r for r in result["candidates"] if r["parallel"] == dict(tp=2, dp=1, ep=True))
            self.assertEqual(measured["source"], "measured")
            p = plan(result | {"recommended":measured})
            self.assertIn("--enable-expert-parallel", p["cmd"])
            self.assertEqual(p["cmd"].count("--enable-expert-parallel"), 1)
            self.assertTrue(any(r["cost_source"] == "estimated" for r in result["candidates"]))
            with self.assertRaisesRegex(ValueError, "互联"):
                plan(result | {"recommended":measured, "interconnect":{"kind":"pcie","bw_gb_s":30,"alpha_us":30}})

    def test_long_request_can_exclude_single_card_baseline(self):
        doc = profile().document()
        for h in doc["hardware_table"].values():
            h["kv_blocks"] = 3
        env = EnvironmentProfile(**doc)
        spec = parse(objective(search_space=dict(max_num_batched_tokens=[512], max_num_seqs=[16])))
        result = search(spec, [RequestSpec("long", 0, 256, 4)], 4, {(1, False): env}, interconnect="nvlink")
        self.assertIsNone(result["baseline"])
        self.assertIsNone(result["primary_improvement_pct"])
        self.assertGreater(result["recommended"]["parallel"]["tp"], 1)
        self.assertTrue(any("KV" in row["reason"] for row in result["excluded"]))

    def test_legacy_command_defaults_and_infeasible_diagnosis(self):
        env = profile()
        for cfg in (None,env.model):
            for params in ({}, {"max_num_seqs":16}):
                defaults = params | dict(tensor_parallel_size=1,enable_expert_parallel=False)
                self.assertEqual(server.command("qwen3-32b", params, model_cfg=cfg),
                                 server.command("qwen3-32b", defaults, model_cfg=cfg))
        spec = parse(objective(search_space=dict(max_num_batched_tokens=[512],max_num_seqs=[64]),
                               constraints=[dict(metric="ttft_ms_p99",op="<=",threshold=1,safety_margin=.1)]))
        result = search(spec,[RequestSpec("a",0,16,3)],4,{(1,False):env},interconnect="nvlink",
                        topologies=[(1,4,False),(2,2,False),(3,2,False)])
        self.assertIsNone(result["recommended"])
        self.assertEqual(result["diagnosis"]["extrema"][0]["limit"], .9)
        self.assertIn("parallel", result["diagnosis"]["closest"][0]["params"])
        self.assertEqual(result["excluded"][0]["parallel"]["tp"], 3)

