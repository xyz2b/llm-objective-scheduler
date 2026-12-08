import json
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from apply.deployer import plan
from apply.epp_config import render_cluster_bundle, render_endpoints_yaml, render_epp_config
from simulator import RequestSpec
from spec import evaluate_metrics, parse
from spec.parser import is_valid_metric
from spec.test_spec import objective
from .cluster_grid import cluster_configs, search

ENGINE = dict(max_num_batched_tokens=[512], max_num_seqs=[8], policies=["priority"])
TRACE = [RequestSpec("chat", 0, 32, 3, req_class="chat"), RequestSpec("batch", 0, 96, 4, req_class="batch")]


def example(**kwargs):
    return parse(objective(**(dict(cluster={"replicas": 2}, search_space=ENGINE | dict(epp=dict(
        scorer_profiles=["prefix_length_aware"], shed_profiles=["moderate_shed"]))) | kwargs)))


class ClusterSearchTests(unittest.TestCase):
    def test_schema_and_legacy_serialization(self):
        old = parse(objective())
        self.assertEqual((old.cluster, old.classes), ({}, {}))
        self.assertNotIn("classes", asdict(old))
        self.assertNotIn("cluster", asdict(old))
        custom = example(classes={"image_gen": dict(priority=42)}, primary=dict(metric="image_gen_goodput_rps", direction="maximize"))
        self.assertTrue(is_valid_metric(custom.primary.metric, custom.classes))
        self.assertFalse(is_valid_metric("unknown_goodput_rps"))
        self.assertEqual(asdict(custom)["classes"], {"image_gen": dict(priority=42)})
        for bad in (dict(classes=[]), dict(classes={"x": {"priority": False}}),
                    dict(classes={"x": {"ttft_slo_ms": 0}}), dict(classes={"x": {"sacrifice_order": 0}}),
                    dict(cluster={"replicas": True}), dict(cluster={"mode": "bogus"}),
                    dict(cluster={"metrics_scrape_interval_s": -1}), dict(cluster={"mode": "auto", "replicas": 1}),
                    dict(cluster={"mode": "disaggregated", "replicas": 4, "prefill_replicas": 2, "decode_replicas": 1}),
                    dict(cluster={"pd_kv_blocks": 1}), dict(cluster={"nixl_bw_gb_s": 0})):
            with self.assertRaises(ValueError):
                example(**bad)

    def test_zero_rates_and_unsampled_constraints(self):
        for metric in ("admit_rate", "shed_rate"):
            s = example(primary=dict(metric=metric, direction="maximize"))
            self.assertEqual(evaluate_metrics({metric: 0.}, s)["primary_value"], 0.)
        space = ENGINE | dict(epp=dict(scorer_profiles=["llm_d_default"], shed_profiles={
            "blocked": dict(shed_rules=[dict(req_class="batch", max_priority=-1, waiting_queue_threshold=0)])}))
        spec = example(search_space=space, constraints=[dict(metric="batch_ttft_ms_p99", op="<=", threshold=1000)])
        result = search(spec, TRACE)
        row, = result["candidates"]
        self.assertEqual(row["metrics"]["batch_admit_rate"], 0.)
        self.assertFalse(row["strict"]["constraints"][0]["passed"])
        self.assertIsNone(row["strict"]["constraints"][0]["value"])
        self.assertIsNone(result["recommended"])
        self.assertEqual(result["diagnosis"]["pareto"], [])
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            evaluate_metrics(row["metrics"], spec)

    def test_baselines_and_candidate_contract(self):
        s = example(search_space=ENGINE | dict(policies=["priority", "sjf"], epp=dict(
            scorer_profiles={"custom": dict(w_running=1)}, shed_profiles=["no_shed"])))
        doc = search(s, TRACE)
        selected, = doc["candidates"]
        self.assertEqual(selected["epp"]["w_running"], 1)
        self.assertTrue(selected["epp"]["propagate_priority"])
        for label, routing in (("baseline_rr", "round_robin"), ("baseline_llm_d_default", "epp")):
            row = doc[label]
            self.assertEqual(row["epp"]["routing_mode"], routing)
            self.assertFalse(row["epp"]["propagate_priority"] or row["epp"]["shed_enabled"])
            self.assertEqual(row["params"], doc["profile"]["baseline"])
        with self.assertRaisesRegex(ValueError, "至少需要两个"):
            search(replace(s, cluster={"mode": "disaggregated"}), TRACE)

    def test_auto_grid_and_render_pd(self):
        doc = search(example(cluster=dict(mode="auto", replicas=4)), TRACE)
        self.assertEqual([(r["topology"]["prefill_replicas"], r["topology"]["decode_replicas"])
                          for r in doc["candidates"]], [(None,None), (1,3), (2,2), (3,1)])
        dims = dict(num_heads=4, hidden_size=64, num_hidden_layers=8, num_kv_heads=2)
        opts = dict(mode="disaggregated", decode_replicas=1)
        for extra, model, kv in (({}, dims, 1024), ({}, dims | dict(head_dim=32), 2048),
                                 ({}, {}, 262144), (dict(kv_bytes_per_token=72), dims, 72)):
            _, (cfg,) = cluster_configs(opts | extra, 3, model)
            self.assertEqual((cfg.prefill_replicas, cfg.kv_bytes_per_token), (2, kv))
        doc = search(example(cluster=dict(mode="disaggregated", replicas=3, prefill_replicas=1)), TRACE)
        with TemporaryDirectory() as tmp:
            render_cluster_bundle(doc, tmp)
            root = Path(tmp)
            config = (root/"epp_config.yaml").read_text()
            self.assertIn("type: always-disagg-pd-decider", config)
            self.assertIn("type: disagg-profile-handler", config)
            eps = (root/"endpoints.yaml").read_text()
            reps = json.loads((root/"vllm_launch_plan.json").read_text())["replicas"]
            ports = set()
            for i, rep in enumerate(reps):
                cmd = rep["cmd"]
                transfer = json.loads(cmd[cmd.index("--kv-transfer-config")+1])
                self.assertEqual(transfer["kv_connector"], "NixlConnector")
                self.assertEqual(transfer["kv_role"], "kv_producer" if i==0 else "kv_consumer")
                ports.update([rep["port"], int(rep["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"])])
                port = rep["port"]
                if i:
                    self.assertIn(f"--model-server-port={port}", rep["sidecar_cmd"])
                    port = int(next(x[7:] for x in rep["sidecar_cmd"] if x.startswith("--port=")))
                    ports.add(port)
                self.assertIn(f'port: "{port}"', eps)
            self.assertEqual(len(ports), 8)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_auto_decisions_replay_same_workload(self):
        from .stage7c_diagnosis import OUT
        root = OUT/"pd_auto_demo"
        for name, mode in (("strict_itl", "disaggregated"), ("throughput", "aggregated")):
            doc = json.loads((root/(name+".json")).read_text())
            from .cli import inputs
            spec = parse(doc["objective"])
            replay = search(spec, inputs(spec, root)[0], profile=Path(__file__).resolve().parents[1]/doc["profile"]["path"])
            self.assertEqual(replay["recommended"]["epp"]["mode"], mode)
            self.assertEqual(doc["candidates"], json.loads(json.dumps(replay["candidates"])))
            if name == "strict_itl":
                self.assertFalse(replay["candidates"][0]["strict"]["feasible"])

    def test_render_full_contract_and_priority_launch(self):
        doc = search(example(), TRACE)
        config = render_epp_config(doc)
        self.assertEqual(config, render_epp_config(json.loads(json.dumps(doc))))
        for field in ("apiVersion: llm-d.ai/v1", "kind: EndpointPickerConfig", "flowControl", "propagatePriority: true",
                      "type: file-discovery", "type: concurrency-detector", "type: max-score-picker",
                      "matchLengthWeight: 0.5", "matchLengthScaleTokens: 8192", "classHeader: x-request-class",
                      "defaultClass: agent", "classPriorities:", "shortMaxInputTokens: 512", "longMinInputTokens: 2048",
                      "saturationDetectorRef: concurrency-detector", "- class: batch", "maxPriority: -1",
                      "kvUsageThreshold: 0.7", "waitingQueueThreshold: 4", "concurrencySaturationThreshold: 0.75"):
            self.assertIn(field, config)
        self.assertNotIn("objective-classifier", render_epp_config(doc, include_custom_plugins=False))
        self.assertNotIn("file-discovery", render_epp_config(doc, discovery_mode="kubernetes"))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            render_cluster_bundle(doc, directory)
            endpoints = (directory / "endpoints.yaml").read_text()
            self.assertEqual(endpoints, render_endpoints_yaml(2))
            self.assertEqual(endpoints.count("llm-d.ai/engine-type: vllm"), 2)
            deployment = json.loads((directory / "vllm_launch_plan.json").read_text())
            for i, rep in enumerate(deployment["replicas"]):
                self.assertEqual(rep["env"]["CUDA_VISIBLE_DEVICES"], str(i))
                cmd = rep["cmd"]
                self.assertEqual(cmd[cmd.index("--port")+1], str(8000+i))
                self.assertEqual(cmd[cmd.index("--scheduling-policy")+1], "priority")
            self.assertNotIn("--scheduling-policy", plan(doc, baseline=True)["replicas"][0]["cmd"])
            doc["recommended"]["epp"]["prefix_source"] = "exact_kv"
            render_cluster_bundle(doc, directory)
            self.assertIn("prefixMatchInfoProducerName: precise-prefix-cache-producer",
                          (directory / "epp_config.yaml").read_text())
            for i, rep in enumerate(plan(doc)["replicas"]):
                cmd = rep["cmd"]
                events = json.loads(cmd[cmd.index("--kv-events-config") + 1])
                self.assertEqual(events["endpoint"], f"tcp://127.0.0.1:{8002+i}")
                self.assertIn(f"zmqPort: {8002+i}", (directory / "endpoints.yaml").read_text())

    def test_legacy_single_engine_priority_plan(self):
        doc = search(example(), TRACE)
        del doc["num_replicas"]
        del doc["objective"]["cluster"]
        self.assertIn("--scheduling-policy", plan(doc)["cmd"])
        for policy in ("slack", "aging", "sjf", "vtc"):
            doc["recommended"]["params"]["policy"] = policy
            with self.assertRaisesRegex(ValueError, "自定义策略"):
                plan(doc)

    def test_cli_cluster_override_on_legacy_spec(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "trace.jsonl").write_text("\n".join(json.dumps(asdict(r)) for r in TRACE))
            (root / "spec.json").write_text(json.dumps(objective(workload=dict(trace="trace.jsonl"),
                    search_space=ENGINE | dict(epp=dict(scorer_profiles=["llm_d_default"], shed_profiles=["no_shed"])))))
            subprocess.run([sys.executable, "-m", "search.cli", str(root / "spec.json"), "--cluster-replicas", "3",
                            "--out", str(root), "--render-epp-dir", str(root)], capture_output=True, check=True)
            r = json.loads((root / "recommendation.json").read_text())
            self.assertEqual(r["num_replicas"], 3)
            self.assertEqual(len(json.loads((root / "vllm_launch_plan.json").read_text())["replicas"]), 3)
            dry = subprocess.run([sys.executable, "-m", "apply.cli", str(root / "recommendation.json"),
                                  "--dry-run", "--gpu-ids", "4,5,6"], capture_output=True, text=True, check=True)
            self.assertIn("CUDA_VISIBLE_DEVICES=6 ", dry.stdout)
