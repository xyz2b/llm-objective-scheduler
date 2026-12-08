"""控制面契约、真实输入、故障恢复与跨日回放的 CPU 回归。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cost_model.profile import DEFAULT_PROFILE, ROOT, load_profile, portable
from observer.schema import objects
from spec import parse
from sweep.results import digest, json_file
from . import stage8a_demo as demo
from .advisor import _candidates, _update_gateway, advise, write_advisory
from .applier import BundleExportApplier, approve_advisory, reject_advisory
from .archive import LocalFileTraceSource, archive_day, load_day_archive, write_rows
from .backtest import backtest
from .cli import main
from .interfaces import (AdvisoryNotice, ApplyAdapter, ApplyPlan, ApplyReceipt, BaseTraceSource,
                         EngineParams, GpuSample, NotificationSink, RawRequestRecord, RequestMetadata,
                         ScaleOutSignal, ScalerSignalSink, SwitchAuditEvent, TopologyProvider, TraceSource)
from .topology import (DeployedTopology, FileBundleTopologyProvider, GroupLink, ReplicaGroup,
                       StaticTopologyProvider, _rendered_yaml, discover_from_bundle, read_yaml)

BUNDLE = ROOT / "examples/fixtures/pd_2p2d_bundle"
DATE = "2026-12-01"
STAMP = DATE + "T00:00:00+00:00"
ENGINE = EngineParams(8192, 1024)


def flat(**options):
    values = dict(topology_id="test", deployment_mode="single", gpu_count=1,
                  current_engine=ENGINE, profile_path=portable(DEFAULT_PROFILE))
    return DeployedTopology(**(values | options))


def objective(**options):
    doc = dict(name="test", description="吞吐", model=load_profile(DEFAULT_PROFILE).model["served_name"],
               workload={"trace": "replay_requests.jsonl"}, primary=dict(metric="output_tokens_s", direction="maximize"),
               search_space=dict(max_num_batched_tokens=[8192], max_num_seqs=[1024], policies=["fcfs"]))
    return parse(doc | options)


class OnlyRequests(BaseTraceSource):
    def read_requests(self):
        return [RawRequestRecord("b", 4, 18, 3), RawRequestRecord("a", 3, 17, 2)]


class Stage8A(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def test_value_roundtrips_and_nested_types(self):
        values = [ENGINE, RawRequestRecord("a", 1), RequestMetadata("a", 4, 1, block_hashes=("h",)),
                  GpuSample(1, 0, 42, 1200, 99),
                  ApplyPlan("plan", "top", "engine_and_epp", "engine_restart", STAMP, ENGINE, launch_plan={"cmd": []}),
                  ApplyReceipt("rev", "plan", "epp_full", "/tmp/out", {"f": "a"*64}, STAMP),
                  AdvisoryNotice("a", DATE, "t", "keep_current", "low", "summary", "a.md", "a.json"),
                  SwitchAuditEvent("e", STAMP, "t", "switch", "steady", "burst", "v1", "v2", "overload", {"load": .8}),
                  ScaleOutSignal("t", "capacity", 20, 4, 2, "long queue", STAMP)]
        for value in values:
            with self.subTest(cls=type(value)):
                self.assertEqual(type(value).from_dict(json.loads(json.dumps(value.to_dict()))), value)
        for bad, key in [(dict(req_id="x", arrival_s=float("nan")), "arrival_s"),
                         (dict(req_id="", arrival_s=0), "req_id"),
                         (dict(req_id="x", arrival_s=1, end_s=0), "end_s"),
                         (dict(req_id="x", arrival_s=0, input_tokens=True), "input_tokens")]:
            with self.assertRaisesRegex(ValueError, key):
                RawRequestRecord.from_dict(bad)
        with self.assertRaisesRegex(ValueError, "candidates"):
            ApplyPlan.from_dict(values[4].to_dict() | {"candidates": []})
        with self.assertRaisesRegex(ValueError, "mutable_scope"):
            replace(values[4], mutable_scope="epp_full")
        with self.assertRaisesRegex(ValueError, "util_pct"):
            GpuSample(0, 0, 35, 400, 101)
        with self.assertRaisesRegex(ValueError, "files_sha256"):
            replace(values[5], files_sha256={"f": "x"})
        with self.assertRaisesRegex(ValueError, "timestamp"):
            replace(values[-1], timestamp="never")

    def test_spi_and_minimal_source(self):
        class Sink:
            def notify_switch(self, event): pass
            def notify_advisory(self, notice): pass
            def emit(self, signal): pass
        self.assertIsInstance(Sink(), NotificationSink)
        self.assertIsInstance(Sink(), ScalerSignalSink)
        self.assertIsInstance(BundleExportApplier(), ApplyAdapter)
        self.assertIsInstance(StaticTopologyProvider(flat()), TopologyProvider)
        source = OnlyRequests()
        self.assertIsInstance(source, TraceSource)
        self.assertIsNone(source.read_gpu_samples())
        day = archive_day(source, self.root, DATE)
        manifest, replay = load_day_archive(day)
        self.assertEqual([(r.req_id, r.arrival_s) for r in replay], [("a", 0), ("b", 1)])
        self.assertEqual(manifest["counts"]["ok"], 2)
        self.assertEqual(archive_day(source, self.root, DATE), day)

    def test_group_validation_and_cold_start(self):
        p = ReplicaGroup("p", None, 1, "tcp", 1, "prefill", 1, 1, 1, False, ENGINE)
        d = replace(p, group_id="d", role="decode")
        link = GroupLink("p", "d", "rdma", True, 1., 30.)
        grouped = DeployedTopology("test", groups=(p, d), links=(link,))
        self.assertEqual(grouped.effective_groups(), (p, d))
        self.assertEqual(DeployedTopology.from_dict(grouped.to_dict()), grouped)
        self.assertEqual(grouped.flat().nixl_bw_gb_s, 30.)
        self.assertFalse(grouped.is_heterogeneous)
        with self.assertRaisesRegex(ValueError, "groups"):
            DeployedTopology.from_dict(grouped.to_dict() | {"replicas": 1})
        with self.assertRaisesRegex(ValueError, "links"):
            replace(grouped, links=(replace(link, to_group="missing"),))
        with self.assertRaisesRegex(ValueError, "links"):
            replace(grouped, links=()).flat()
        mixed = replace(grouped, groups=(p, replace(d, profile_path="/different")))
        self.assertTrue(mixed.is_heterogeneous)
        with self.assertRaisesRegex(ValueError, "异构"):
            mixed.flat()
        self.assertEqual(advise(objective(), grouped, archive_day(OnlyRequests(), self.root, DATE))["action"], "observing_only")
        with self.assertRaisesRegex(ValueError, "mutable_scope"):
            flat(mutable_scope="epp_full")

    def test_provider_preserves_roles_and_detects_drift(self):
        path = self.root / "bundle"
        copytree(BUNDLE, path)
        top = FileBundleTopologyProvider(path).snapshot()
        self.assertEqual([(g.role, g.replicas) for g in top.effective_groups()], [("prefill", 2), ("decode", 2)])
        self.assertEqual(top.pd_kv_blocks, 526)
        self.assertEqual(top.current_epp["max_concurrency"], 1024)
        self.assertEqual(top.metrics_scrape_interval_s, .1)
        self.assertEqual(top.kv_bytes_per_token, 262144)
        self.assertEqual(_rendered_yaml((path / "epp_config.yaml").read_text()), top.epp_template)
        plan = path / "vllm_launch_plan.json"
        content = json.loads(plan.read_text())
        cmd = content["replicas"][0]["cmd"]
        pos = cmd.index("--max-num-seqs")
        cmd[pos:pos + 2] = ["--max-num-seqs=32"]
        json_file(plan, content)
        with self.assertRaisesRegex(ValueError, "current_engine.*prefill"):
            discover_from_bundle(path)

    @unittest.skipUnless((ROOT / "search/results/2026-12-06_stage6a_offline").is_dir(), "requires full historical experiment archive")
    def test_historical_recommendations_and_parallel_boundary(self):
        for prefix, mode in [("2026-12-05_stage5/obj2_balanced_interactive/deployable", "single"),
                             ("2026-12-06_stage6a_offline/nvlink/chat", "parallel"),
                             ("2026-12-07_stage7b1_offline/agent", "cluster_aggregated")]:
            top = StaticTopologyProvider.from_recommendation(demo.RESULTS / prefix / "recommendation.json").snapshot()
            self.assertEqual(top.deployment_mode, mode)
            self.assertEqual(DeployedTopology.from_dict(top.to_dict()), top)
        top = flat(deployment_mode="parallel", gpu_count=4, dp=4, mutable_scope="full_topology", max_tp_domain=1,
                   interconnect="tcp")
        day = archive_day(OnlyRequests(), self.root, DATE)
        spec = objective()
        seen = list(_candidates(top, load_profile(DEFAULT_PROFILE), spec))
        self.assertEqual({(t.tp, t.dp, t.ep) for t in seen}, {(1, 4, False)})
        self.assertEqual(advise(spec, top, day)["action"], "keep_current")
        with self.assertRaisesRegex(ValueError, "max_tp_domain"):
            replace(top, tp=2, dp=2)

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_archive_real_429_metadata_and_hash(self):
        path = demo.RAW / "block2_79_recommended/requests.jsonl"
        metadata = demo.RAW / "inputs/cluster_mixed_slo.jsonl"
        source = LocalFileTraceSource(path, metadata=metadata)
        day = archive_day(source, self.root, DATE)
        m, rows = load_day_archive(day)
        self.assertEqual(m["counts"], dict(total=144, ok=62, dropped_429=82, other_error=0,
                                           backfilled_dropped=82, unattributed_dropped=0))
        self.assertEqual(len(rows), 144)
        self.assertFalse(m["survivorship_bias_warning"])
        self.assertEqual(digest(day / "raw_requests.jsonl"), digest(path))
        day2 = archive_day(LocalFileTraceSource(path), self.root, "2026-12-02")
        m, rows = load_day_archive(day2)
        self.assertEqual((len(rows), m["unattributed_dropped_count"], m["survivorship_bias_warning"]), (62, 82, True))
        with self.assertRaisesRegex(ValueError, "内容不同"):
            archive_day(source, self.root, "2026-12-02")
        (day / "replay_requests.jsonl").write_text("bad")
        with self.assertRaisesRegex(ValueError, "files_sha256.*replay"):
            load_day_archive(day)

    @unittest.skipUnless((ROOT / "observer/results/2026-11-24_stage2").is_dir(), "requires full historical experiment archive")
    def test_typed_iterations_and_per_device_gate(self):
        path = self.root / "req.jsonl"
        write_rows(path, [dict(req_id="r", arrival_s=1., input_tokens=16, output_tokens=4,
                               priority=5, tenant_id="one", slo_e2e_ms=17, block_hashes=["a"])])
        original = next((ROOT / "observer/results").rglob("iterations.jsonl"))
        step = next(objects(original))
        iterations = self.root / "iterations.jsonl"
        write_rows(iterations, [step])
        gpu = self.root / "gpu.csv"
        profile = load_profile(DEFAULT_PROFILE)
        gpu.write_text("timestamp_s,gpu_index,temp_c,sm_mhz,util_pct\n" +
                       f"0,0,40,{profile.gpu['min_sm_mhz']},90\n0,1,{profile.gpu['max_temp_c']},1000,90\n")
        day = archive_day(LocalFileTraceSource(path), self.root, DATE, profile=profile)
        m, rows = load_day_archive(day, allow_dirty=True)
        self.assertEqual(m["iterations_count"], 1)
        self.assertTrue(m["thermal_gate"]["by_gpu"]["0"]["passed"])
        self.assertFalse(m["thermal_gate"]["by_gpu"]["1"]["passed"])
        self.assertEqual((rows[0].priority, rows[0].tenant_id, rows[0].block_hashes), (5, "one", ("a",)))
        with self.assertRaisesRegex(ValueError, "dirty"):
            load_day_archive(day)
        self.assertEqual(advise(objective(), flat(), day)["action"], "skip_dirty_data")
        write_rows(iterations, [step, step])
        with self.assertRaisesRegex(ValueError, "步号"):
            archive_day(LocalFileTraceSource(path), self.root, "2026-12-02")
        self.assertFalse((self.root / "2026-12-02").exists())

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_gateway_scopes_preserve_custom_settings(self):
        top = discover_from_bundle(BUNDLE)
        base = replace(top, deployment_mode="cluster_aggregated", prefill_replicas=None, decode_replicas=None)
        scope = replace(base, mutable_scope="epp_routing_only", current_epp=base.current_epp | {"max_concurrency": 7})
        env = load_profile(ROOT / top.profile_path)
        fixed = list(_candidates(scope, env, objective()))
        self.assertGreater(len({t.current_epp["w_running"] for t in fixed}), 1)
        self.assertEqual({(t.current_engine, t.current_epp["max_concurrency"], t.current_epp["shed_enabled"])
                          for t in fixed}, {(ENGINE, 7, False)})
        open_gate = list(_candidates(replace(scope, mutable_scope="epp_full"), env, objective()))
        self.assertTrue(any(t.current_epp["shed_enabled"] for t in open_gate))
        self.assertEqual({t.current_engine for t in open_gate}, {ENGINE})
        template = dict(top.epp_template, customField="keep")
        desired = json.loads(json.dumps(template))
        for schedule in desired["schedulingProfiles"]:
            for item in schedule["plugins"]:
                if item["pluginRef"] == "queue-scorer":
                    item["weight"] = 9
        cfg = _update_gateway(template, json.dumps(desired), {"current_epp.w_queue": {}})
        self.assertEqual(read_yaml(cfg)["customField"], "keep")
        self.assertEqual(read_yaml(cfg)["schedulingProfiles"], desired["schedulingProfiles"])

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_routing_only_approval_on_existing_bundle(self):
        bundle = self.root / "installed"
        copytree(demo.PREP / "cluster_mixed_slo", bundle)
        top = discover_from_bundle(bundle, mutable_scope="epp_routing_only")
        source = LocalFileTraceSource(demo.RAW / "block2_79_recommended",
                                      metadata=demo.RAW / "inputs/cluster_mixed_slo.jsonl")
        day = archive_day(source, self.root, DATE)
        spec = objective(primary=dict(metric="agent_ttft_ms_p99", direction="minimize"),
                         search_space=dict(epp=dict(scorer_profiles=["llm_d_default", "load_balanced"])))
        result = advise(spec, top, day, min_gain_pct=0)
        self.assertEqual(result["action"], "recommend_change")
        self.assertIsNone(result["apply_plan"]["target_engine"])
        self.assertIsNone(result["apply_plan"]["launch_plan"])
        self.assertIsNone(result["apply_plan"]["rendered_endpoints_yaml"])
        path = write_advisory(result, self.root / "approval")
        before = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}

        def approve_once():
            try:
                return approve_advisory(path, "ops", target_dir=bundle)["status"]
            except ValueError as exc:
                self.assertIn("status", str(exc))
                return "already_decided"
        with ThreadPoolExecutor(2) as workers:
            results = list(workers.map(lambda _: approve_once(), range(2)))
        self.assertCountEqual(results, ["approved", "already_decided"])
        after = {k: digest(bundle / k) for k in before}
        self.assertEqual([k for k in before if before[k] != after[k]], ["epp_config.yaml"])
        exported = discover_from_bundle(bundle)
        self.assertEqual(exported.current_epp["max_concurrency"], top.current_epp["max_concurrency"])
        self.assertEqual(exported.current_epp["shed_rules"], top.current_epp["shed_rules"])
        recommended = result["recommended_topology"]["current_epp"]
        self.assertEqual(exported.current_epp["w_queue"], recommended["w_queue"])
        receipt = ApplyReceipt.from_dict(demo.read(path)["receipt"])
        BundleExportApplier().rollback(receipt)
        self.assertEqual(digest(bundle / "epp_config.yaml"), before["epp_config.yaml"])

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_five_actions_and_scope_itl(self):
        day = archive_day(OnlyRequests(), self.root, DATE)
        spec = objective()
        self.assertEqual(advise(spec, flat(), day)["action"], "keep_current")
        top = flat(profile_path="missing.json")
        self.assertEqual(advise(spec, top, day)["action"], "observing_only")
        impossible = objective(constraints=[dict(metric="output_tokens_s", op=">", threshold=1e8)])
        a = advise(impossible, flat(), day)
        self.assertEqual(a["action"], "infeasible_in_scope")
        self.assertEqual(a["next_scope"], "full_topology")
        self.assertEqual(a["diagnosis"]["extrema"][0]["value"], a["current_eval"]["metrics"]["output_tokens_s"])
        top = discover_from_bundle(BUNDLE)
        result = demo.scope_comparison(self.root, top, demo.read(demo.CALIB / "calibration_summary.json"))
        self.assertEqual(result["full_topology"]["action"], "recommend_change")
        for k in ("engine_and_epp", "epp_full", "epp_routing_only", "full_topology_no_pd"):
            self.assertEqual(result[k]["action"], "infeasible_in_scope")
        d = demo.read(self.root / "strict_itl/full_topology/advisory.json")
        plan = ApplyPlan.from_dict(d["apply_plan"])
        self.assertEqual(plan.target_engine, EngineParams.from_dict(d["recommended_topology"]["current_engine"]))
        self.assertNotIn("candidates", plan.launch_plan)
        adapter = BundleExportApplier(self.root / "export")
        receipt = adapter.apply(plan)
        self.assertEqual(set(receipt.files_sha256), {"epp_config.yaml", "endpoints.yaml", "vllm_launch_plan.json"})
        actual = discover_from_bundle(receipt.target_dir)
        self.assertEqual((actual.current_engine, actual.kv_bytes_per_token), (plan.target_engine, top.kv_bytes_per_token))

    def test_approve_reject_idempotent_export_and_rollback(self):
        target = self.root / "export"
        target.mkdir()
        file = target / "epp_config.yaml"
        file.write_bytes(b"# old\r\n")
        plan = ApplyPlan("id1", "top", "epp_full", "gateway_admission", STAMP, rendered_epp_yaml="new\n")
        a = dict(date=DATE, topology_id="top", mutable_scope="epp_full", action="recommend_change", summary="审批",
                 status="pending_approval", risk_tier=plan.risk_tier, apply_plan=plan.to_dict(), survivorship_bias_warning=False)
        path = write_advisory(a, self.root / "a")
        approved = approve_advisory(path, "operator", target_dir=target, note="检查通过")
        self.assertEqual(approved["review"]["note"], "检查通过")
        self.assertEqual(file.read_text(), "new\n")
        adapter = BundleExportApplier(target)
        receipt = ApplyReceipt.from_dict(approved["receipt"])
        self.assertEqual(adapter.apply(plan), receipt)
        with self.assertRaisesRegex(ValueError, "已绑定"):
            adapter.apply(replace(plan, rendered_epp_yaml="other"))
        with self.assertRaisesRegex(ValueError, "审批"):
            write_advisory(a, path.parent)
        file.write_bytes(b"manual")
        with self.assertRaisesRegex(ValueError, "files_sha256"):
            adapter.rollback(receipt)
        file.write_bytes(b"new\n")
        restored = adapter.rollback(receipt)
        self.assertEqual(file.read_bytes(), b"# old\r\n")
        self.assertEqual(restored.rollback_from, receipt.revision_id)
        self.assertEqual(adapter.rollback(receipt), restored)
        path2 = write_advisory(a, self.root / "b")
        self.assertEqual(reject_advisory(path2, "ops", "稍后处理")["status"], "rejected")
        with self.assertRaisesRegex(ValueError, "status"):
            approve_advisory(path2, "ops", target_dir=target)
        self.assertEqual(file.read_bytes(), b"# old\r\n")

    def test_partial_export_recovery_and_new_file_removal(self):
        plan = ApplyPlan("id", "top", "full_topology", "topology_change", STAMP,
                         rendered_epp_yaml="new", rendered_endpoints_yaml="endpoints")
        adapter = BundleExportApplier(self.root)
        file = self.root / "epp_config.yaml"
        file.write_bytes(b"previous")
        from . import applier
        original = applier.atomic_write
        def fail_once(path, content):
            if path == file and content == b"new":
                raise OSError("disk full")
            original(path, content)
        with patch.object(applier, "atomic_write", fail_once), self.assertRaisesRegex(OSError, "disk full"):
            adapter.apply(plan)
        self.assertEqual(file.read_bytes(), b"previous")
        self.assertFalse((self.root / "endpoints.yaml").exists())
        receipt = adapter.apply(plan)
        restored = adapter.rollback(receipt)
        self.assertEqual(set(restored.files_sha256), {"epp_config.yaml"})
        self.assertFalse((self.root / "endpoints.yaml").exists())

    def test_cli_run_daily(self):
        top = self.root / "top.json"
        json_file(top, flat(profile_path=None).to_dict())
        request = self.root / "req.jsonl"
        write_rows(request, [r.to_dict() for r in OnlyRequests().read_requests()])
        out = self.root / "out"
        args = ["run-daily", "--requests", str(request), "--date", DATE, "--archive-root", str(self.root / "archive"),
                "--topology", str(top), "--objective", str(ROOT / "spec/examples/obj1_smooth_chat.json"), "--out", str(out)]
        with redirect_stdout(io.StringIO()):
            main(args)
        self.assertTrue((out / "advisory.md").is_file())
        self.assertEqual(demo.read(out / "advisory.json")["action"], "observing_only")
        self.assertEqual(load_day_archive(self.root / "archive" / DATE)[0]["counts"]["total"], 2)

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_walk_forward_and_hardware_anchor(self):
        demo.cluster(self.root)
        result = demo.read(self.root / "backtest.json")
        steady, shifted = (result["by_regime"][k] for k in ("steady", "shift"))
        self.assertEqual(steady["direction_hit"], dict(hits=1, total=2, rate=.5))
        self.assertEqual(shifted["direction_hit"], dict(hits=0, total=1, rate=0.))
        self.assertEqual(shifted["slo_fulfillment"]["hits"], 0)
        self.assertTrue(result["needs_recalibration"])
        self.assertTrue(result["anchors"]["2026-12-03"]["checks"][0]["error_pct"] > 15.)
        with self.assertRaisesRegex(ValueError, "不连续"):
            backtest(objective(), flat(), [self.root / "days" / DATE, self.root / "days/2026-12-03"])
