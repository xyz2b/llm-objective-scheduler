"""在线快环、只改路由的发布边界及容量协同的 CPU 回归。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from apply.epp_config import render_epp_config
from cost_model.profile import ROOT
from sweep.results import digest
from . import stage8b_demo as demo
from .applier import BundleExportApplier
from .cli import main
from .dynamo_bridge import DynamoBridge, JsonlScalerSignalSink, PlannerAllocationEvent
from .hot_reload import FileHotReloadApplier, JsonlAuditNotificationSink, read_audit_log
from .interfaces import AdvisoryNotice, ApplyAdapter, ApplyPlan, NotificationSink, RawRequestRecord, ScalerSignalSink
from .regime import RegimeDetector, RegimeThresholds, WindowStats, extract_windows
from .switcher import OnlineSwitcher, SwitcherPolicy
from .topology import read_yaml

MIXED = ROOT / "examples/fixtures/mixed_bundle"


def window(end, **changes):
    base = WindowStats(end-1, end, 10, 10, 200., 256., 4., 0., None, {"batch": .5, "chat": .5},
                       100., 20., 0., 0.)
    return replace(base, **changes)


class Stage8B(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "live.yaml"
        self.raw = (MIXED / "epp_config.yaml").read_text()
        self.path.write_text(self.raw)
        self.adapter = FileHotReloadApplier(self.path)
        self.sink = JsonlAuditNotificationSink(self.root / "audit")
        self.initial = ApplyPlan("base", "lab", "epp_routing_only", "routing_hot_reload", demo.DATE,
                                 rendered_epp_yaml=self.raw)
        self.target = replace(self.initial, plan_id="busy", rendered_epp_yaml=self.raw.replace("weight: 2.0", "weight: 8"))

    def switcher(self, **policy):
        return OnlineSwitcher(RegimeDetector(), SwitcherPolicy(**policy),
                              {"light": self.initial, "mixed_overload": self.target}, self.adapter, self.sink,
                              active_receipt=self.adapter.apply(self.initial))

    def test_priority_bands_opt_in_bytes_and_duplicates(self):
        doc = demo.read(MIXED / "recommendation.json")
        self.assertEqual(render_epp_config(doc), self.raw)
        self.assertEqual(render_epp_config(doc, include_priority_bands=False), self.raw)
        rendered = render_epp_config(doc, include_priority_bands=True)
        if (demo.OUT / "priority_bands.yaml").is_file():
            self.assertEqual(rendered, (demo.OUT / "priority_bands.yaml").read_text())
        for priorities in ({"chat": 10, "second": 10, "batch": -10, "agent": 0}, {}):
            doc["recommended"]["epp"]["class_priorities"] = priorities
            cfg = read_yaml(render_epp_config(doc, include_priority_bands=True))
            bands = cfg["flowControl"].get("priorityBands")
            self.assertEqual(bands, [{"priority": 10}, {"priority": 0}, {"priority": -10}] if priorities else None)

    def test_windows_overlap_missing_lengths_completion_clock(self):
        rows = [RawRequestRecord("a", 0, 2048, 3, 1., 3., 200, "agent", block_hashes=("h", "z")),
                RawRequestRecord("b", 1, 128, 1, 1.5, 1.5, 200, "chat", block_hashes=("h",)),
                RawRequestRecord("c", 2., end_s=2., http_status=429, req_class="batch"),
                RawRequestRecord("d", 2.5, end_s=3., http_status=500, error="failed")]
        w = extract_windows(rows[::-1], window_s=2, step_s=1)
        self.assertEqual(len(w), 4)
        self.assertEqual((w[0].request_count, w[0].arrival_rps, w[0].long_ratio), (2, 1., .5))
        self.assertEqual(w[0].class_shares, {"chat": .5, "agent": .5})
        self.assertAlmostEqual(w[0].prefix_reuse_rate, 1/3)
        self.assertEqual((w[0].input_tokens_p50, w[0].input_tokens_p95, w[0].output_tokens_p50), (1088, 1952, 2))
        self.assertEqual((w[0].observed_ttft_p99_ms, w[0].observed_tbt_p99_ms), (995., None))
        self.assertEqual((w[1].shed_rate, w[1].error_rate, w[1].peak_inflight), (.5, 0, 2))
        self.assertEqual((w[3].request_count, w[3].observed_tbt_p99_ms, w[3].error_rate), (0, 1000., .5))
        self.assertIsNone(w[2].prefix_reuse_rate)
        self.assertEqual(w[3].peak_inflight, 0)
        self.assertEqual(extract_windows([], window_s=1, step_s=1), [])
        with self.assertRaises(ValueError):
            extract_windows(rows, window_s=float("inf"), step_s=1)

    def test_regime_enter_hold_exit_and_precedence(self):
        detect = RegimeDetector()
        mixed = window(1, prefix_reuse_rate=.8, input_tokens_p50=3000, long_ratio=1.)
        for rate, current, expected in [(8, "light", "mixed_overload"), (7, "mixed_overload", "mixed_overload"),
                                        (6, "mixed_overload", "agent_prefix")]:
            self.assertEqual(detect.classify(replace(mixed, arrival_rps=rate), current)[0], expected)
        agent = replace(mixed, class_shares={"agent": 1.}, arrival_rps=2.)
        self.assertEqual(detect.classify(replace(agent, prefix_reuse_rate=.35), "agent_prefix")[0], "agent_prefix")
        self.assertEqual(detect.classify(replace(agent, prefix_reuse_rate=.25), "agent_prefix")[0], "long_prefill")
        self.assertEqual(detect.classify(replace(agent, prefix_reuse_rate=None, arrival_rps=1.5), "long_prefill")[0], "long_prefill")
        self.assertEqual(detect.classify(replace(agent, prefix_reuse_rate=None, arrival_rps=1), "long_prefill")[0], "light")
        self.assertEqual(detect.classify(replace(mixed, arrival_rps=1., peak_inflight=32))[0], "mixed_overload")
        self.assertEqual(detect.classify(replace(agent, shed_rate=.15))[0], "mixed_overload")
        with self.assertRaises(ValueError):
            RegimeThresholds(enter_long_ratio=.2)

    def test_hot_reload_rejects_static_sections_names_and_duplicates(self):
        self.assertIsInstance(self.adapter, ApplyAdapter)
        for key in ("plugins", "requestHandler", "featureGates", "dataLayer", "flowControl", "unknown"):
            cfg = read_yaml(self.raw)
            cfg[key] = [] if key != "plugins" else cfg[key][1:]
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.adapter.apply(replace(self.target, rendered_epp_yaml=json.dumps(cfg)))
        cfg = read_yaml(self.raw)
        profile, = cfg["schedulingProfiles"]
        for profiles in ([], [profile, profile], [profile | {"name": "other"}],
                         [profile | {"plugins": [{"pluginRef": "missing"}]}]):
            with self.assertRaises(ValueError):
                self.adapter.apply(replace(self.target, rendered_epp_yaml=json.dumps(cfg | {"schedulingProfiles": profiles})))
        for raw in (self.raw + "kind: other\n", "not yaml", "x" * (2**20 + 1)):
            with self.assertRaises(ValueError):
                self.adapter.apply(replace(self.target, rendered_epp_yaml=raw))
        with self.assertRaises(ValueError):
            self.adapter.apply(replace(self.target, mutable_scope="epp_full"))
        self.assertEqual(self.path.read_text(), self.raw)
        self.assertFalse((self.root / ".control_loop/head").exists())

    def test_hot_reload_atomic_version_rollback_and_tampering(self):
        with ThreadPoolExecutor(2) as pool:
            a, b = list(pool.map(self.adapter.apply, [self.target, self.target]))
        self.assertEqual(a, b)
        self.assertEqual(a.files_sha256, {"live.yaml": digest(self.path)})
        self.path.write_text(self.raw)
        with self.assertRaisesRegex(ValueError, "手工修改"):
            self.adapter.apply(self.initial)
        with self.assertRaisesRegex(ValueError, "手工修改"):
            self.adapter.rollback(a)
        self.path.write_text(self.target.rendered_epp_yaml)
        before = self.root / ".control_loop" / a.revision_id / "before/live.yaml"
        before.write_text("bad")
        with self.assertRaisesRegex(ValueError, "快照损坏"):
            self.adapter.rollback(a)
        before.write_text(self.raw)
        restored = self.adapter.rollback(a)
        self.assertEqual(restored.rollback_from, a.revision_id)
        self.assertEqual(self.adapter.rollback(a), restored)
        self.assertEqual(self.path.read_text(), self.raw)
        self.adapter.apply(self.initial)
        with self.assertRaisesRegex(ValueError, "不是当前"):
            self.adapter.rollback(a)

    def test_hot_rollback_rechecks_snapshot_from_bundle_export(self):
        path = self.root / "epp_config.yaml"
        path.write_text(self.raw.replace("propagatePriority: true", "propagatePriority: false"))
        receipt = BundleExportApplier(self.root).apply(self.initial)
        with self.assertRaisesRegex(ValueError, "回滚快照"):
            FileHotReloadApplier(path).rollback(receipt)
        self.assertEqual(path.read_text(), self.raw)

    def test_audit_append_and_tamper(self):
        self.assertIsInstance(self.sink, NotificationSink)
        sw = self.switcher(confirm_windows=1, observe_windows=1)
        event = sw.step(window(1))
        audit = self.sink.directory / "audit.jsonl"
        first = audit.read_bytes()
        verified = sw.step(window(2))
        self.assertTrue(audit.read_bytes().startswith(first))
        self.assertEqual(read_audit_log(audit), [event, verified])
        notice = AdvisoryNotice("n", "2026-12-08", "lab", "keep_current", "low", "steady", "a.md", "a.json")
        self.sink.notify_advisory(notice)
        self.assertEqual(json.loads((self.sink.directory / "notices.jsonl").read_text()), notice.to_dict())
        audit.write_bytes(audit.read_bytes().replace(b'"switch"', b'"edited"'))
        with self.assertRaises(ValueError):
            read_audit_log(audit)
        with self.assertRaises(ValueError):
            self.sink.notify_switch(event)

    def test_confirmation_cooldown_and_verification(self):
        sw = self.switcher(cooldown_s=10, observe_windows=1)
        self.assertIsNone(sw.step(window(1)))
        self.assertIsNone(sw.step(window(2, arrival_rps=0)))
        self.assertIsNone(sw.step(window(3)))
        self.assertEqual(sw.step(window(4)).event_type, "switch")
        self.assertIsNone(sw.step(window(4)))
        self.assertEqual(sw.step(window(5)).event_type, "verified")
        self.assertIsNone(sw.step(window(6, arrival_rps=0)))
        self.assertEqual(sw.step(window(7, arrival_rps=0)).event_type, "blocked_cooldown")
        self.assertEqual(sw.step(window(14, arrival_rps=0)).event_type, "switch")
        with self.assertRaises(ValueError):
            sw.step(window(13))

    def test_rollback_predicates_blacklist_expiry_and_versions(self):
        for bad, reason in [(dict(observed_ttft_p99_ms=201), "SLO"), (dict(observed_tbt_p99_ms=41), "SLO"),
                            (dict(error_rate=.051), "错误率"), (dict(observed_ttft_p99_ms=121), "退化")]:
            with self.subTest(bad=bad):
                sw = self.switcher(confirm_windows=1, cooldown_s=0, blacklist_ttl_s=3.,
                                   rollback_ttft_p99_ms=200, rollback_tbt_p99_ms=40)
                switched = sw.step(window(1))
                rollback = sw.step(window(2, **bad))
                self.assertEqual((rollback.event_type, rollback.from_revision), ("rollback", switched.to_revision))
                self.assertIn(reason, rollback.reason)
                self.assertEqual((sw.active_plan_id, self.path.read_text()), ("base", self.raw))
                self.assertEqual(sw.step(window(4)).event_type, "blocked_blacklist")
                self.assertEqual(sw.step(window(5)).event_type, "switch")
                self.adapter.rollback(sw.active_receipt)

    def test_notification_retry_preserves_committed_revision(self):
        sw = self.switcher(confirm_windows=1)
        class Unavailable:
            def notify_switch(self, event):
                raise OSError("sink offline")
        sw.sink = Unavailable()
        with self.assertRaises(OSError):
            sw.step(window(1))
        revision = sw.active_receipt.revision_id
        sw.sink = self.sink
        self.assertIsNone(sw.step(window(1)))
        records = read_audit_log(self.sink.directory / "audit.jsonl")
        self.assertEqual([e.to_revision for e in records], [revision])
        self.assertEqual(sw.active_receipt.revision_id, revision)

    def test_observation_needs_completed_post_switch_measurements(self):
        sw = self.switcher(confirm_windows=1, observe_windows=1, rollback_tbt_p99_ms=30)
        sw.step(window(1))
        self.assertIsNone(sw.step(window(1.5, observed_tbt_p99_ms=900)))
        self.assertIsNone(sw.step(window(3, observed_tbt_p99_ms=None)))
        self.assertEqual(sw.step(window(4)).event_type, "verified")

    def test_same_plan_regime_change_creates_no_rollback(self):
        sw = self.switcher(confirm_windows=1)
        sw.regime_plans["mixed_overload"] = self.initial
        change = sw.step(window(1))
        self.assertEqual((change.event_type, change.from_revision, sw.observing_remaining),
                         ("regime_change", change.to_revision, 0))

    @unittest.skipUnless((ROOT / "control_loop/results/2026-12-08_stage8a/cluster/topology.json").is_file(), "requires full historical experiment archive")
    def test_bridge_bottlenecks_advisor_hint_and_cooldown(self):
        from .topology import DeployedTopology
        top = DeployedTopology.from_dict(json.loads((ROOT / "examples/fixtures/stage8b/cluster_topology.json").read_text()))
        sink = JsonlScalerSignalSink(self.root)
        self.assertIsInstance(sink, ScalerSignalSink)
        for label, values, shed, kv in [("concurrency", {}, .7, .5), ("kv", {}, .7, .91),
                                        ("prefill", dict(observed_ttft_p99_ms=1250), 0., .1),
                                        ("decode", dict(observed_tbt_p99_ms=270), 0., .1)]:
            bridge = DynamoBridge(sink, cooldown_s=10)
            def step(n, protected=True):
                return bridge.evaluate_capacity(window(n, **values), top, protected=protected,
                                                low_priority_shed_rate=shed, kv_usage=kv)
            self.assertIsNone(step(1, False))
            self.assertIsNone(step(2))
            self.assertIsNone(step(2))
            self.assertEqual(step(3).bottleneck, label)
            self.assertIsNone(step(4))
            self.assertIsNone(step(5))
            self.assertEqual(step(13).bottleneck, label)
        bridge = DynamoBridge(sink, confirm_windows=1)
        hint = dict(topology_id=top.topology_id, action="infeasible_in_scope", next_scope="scale_out_hint",
                    diagnosis={"extrema": [dict(metric="itl_ms_p99", op="<=", limit=100, value=150, passed=False)]})
        signal = bridge.evaluate_capacity(window(1), top, protected=False, low_priority_shed_rate=None, advisory=hint)
        self.assertEqual((signal.bottleneck, signal.deficit_pct, signal.suggested_delta_gpus), ("decode", 50., 2))

    def test_allocation_duplicate_scale_in_and_invalid_topology(self):
        from .topology import DeployedTopology
        top = DeployedTopology.from_dict(json.loads((ROOT / "examples/fixtures/stage8b/cluster_topology.json").read_text()))
        bridge = DynamoBridge(JsonlScalerSignalSink(self.root), confirm_windows=1)
        event = PlannerAllocationEvent("a", demo.DATE, top.topology_id, 8, "cluster_disaggregated", 3, 5, "ready")
        new = bridge.on_planner_allocation(event, top)
        self.assertEqual((new.gpu_count, new.replicas, new.decode_replicas), (8, 8, 5))
        self.assertEqual(bridge.on_planner_allocation(event, new), new)
        self.assertIsNone(bridge.evaluate_capacity(window(demo.START+1), new, protected=True, low_priority_shed_rate=.9))
        with self.assertRaisesRegex(ValueError, "旧拓扑"):
            bridge.evaluate_capacity(window(demo.START+2), top, protected=True, low_priority_shed_rate=.9)
        with self.assertRaises(ValueError):
            replace(event, gpu_count=7)
        with self.assertRaises(ValueError):
            bridge.on_planner_allocation(replace(event, topology_id="foreign"), top)
        with self.assertRaises(ValueError):
            bridge.on_planner_allocation(replace(event, reason="conflict"), top)
        with self.assertRaises(ValueError):
            bridge.on_planner_allocation(event, replace(top, pd_supported=False))
        down = replace(event, event_id="b", timestamp="2026-12-08T00:01:00Z", gpu_count=2,
                       deployment_mode="cluster_aggregated", prefill_replicas=None, decode_replicas=None)
        self.assertEqual(bridge.on_planner_allocation(down, new).gpu_count, 2)
        with self.assertRaises(ValueError):
            bridge.on_planner_allocation(event, new)

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage7c_a800").is_dir(), "requires full historical experiment archive")
    def test_demo_cli_and_independent_manifest(self):
        dest = self.root / "demo"
        demo.main(dest)
        expected = demo.read(demo.OUT / "sha256.json")
        self.assertEqual(demo.read(dest / "sha256.json"), expected)
        self.assertEqual({f.name: digest(f) for f in dest.iterdir() if f.name != "sha256.json"}, expected)
        with redirect_stdout(io.StringIO()):
            for command in ("replay-online", "dynamo-sim"):
                main([command, "--out", str(dest)])
            custom = self.root / "custom"
            main(["replay-online", "--requests", str(demo.CLUSTER / "days/2026-12-03/raw_requests.jsonl"),
                  "--catalog", str(dest / "catalog.json"), "--window-s", "1", "--step-s", ".5", "--out", str(custom)])
        self.assertGreater(len(demo.read(custom / "windows.json")), 2)
        read_audit_log(custom / "audit.jsonl")
        events = read_audit_log(dest / "audit.jsonl")
        self.assertEqual(sum(e.event_type == "rollback" for e in events), 1)
        self.assertEqual(len((dest / "scale_signals.jsonl").read_text().splitlines()), 1)
