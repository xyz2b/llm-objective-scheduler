"""对真实 OpenAI SSE 入口按固定时钟发流。请求跨窗继续，观测按事件到达时刻入窗。"""

import argparse
import asyncio
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import copy
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

try:
    import aiohttp
except ImportError:
    aiohttp = None

from apply.epp_config import render_endpoints_yaml
from bench.benchmark import percentile, request, sample_metrics, summarize
from bench.cluster_replay import load_trace
from observer.schema import objects, write_row
from sweep.results import digest, json_file
from sweep.server import gpu_samples
from .applier import atomic_write
from .dynamo_bridge import DynamoBridge, JsonlScalerSignalSink, PlannerAllocationEvent
from .hot_reload import FileHotReloadApplier, JsonlAuditNotificationSink, read_audit_log
from .interfaces import ApplyPlan
from .regime import RegimeDetector, RegimeThresholds, WindowStats
from .stage8c_prepare import OUT, read
from .switcher import OnlineSwitcher, SwitcherPolicy
from .topology import FileBundleTopologyProvider

URL = "http://127.0.0.1:8080/v1/chat/completions"
FAULT_TTFT_SLO_MS = {False: 150, True: 1800}  # 本地 mock 与 A800 的故障观察门槛
REPLICAS = [f"http://127.0.0.1:{8000 + i}" for i in range(4)]


def iso(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat()


@dataclass(frozen=True)
class CompletionStats(WindowStats):
    completed: int = 0
    valid_samples: int = 0


class Window:
    def __init__(self):
        self.arrivals, self.done, self.ttft, self.tbt = [], [], [], []
        self.peak = 0
        self.revision_peaks = {}
        self.hits = self.queries = 0

    def stats(self, start, duration):
        counts = Counter(r["req_class"] for r in self.arrivals)
        inputs = [r["input_tokens"] for r in self.arrivals]
        hashes = [h for r in self.arrivals for h in r.get("block_hashes", ())]
        n = len(inputs)
        shed = sum(r.get("http_status") == 429 for r in self.done)
        errors = sum(bool(r["error"]) for r in self.done) - shed
        return WindowStats(
            start,
            start + duration,
            n,
            n / duration,
            percentile(inputs, 50),
            percentile(inputs, 95),
            percentile([r["output_tokens"] for r in self.arrivals], 50),
            sum(v >= 2048 for v in inputs) / max(1, n),
            1 - len(set(hashes)) / len(hashes) if hashes else None,
            {k: v / n for k, v in counts.items()},
            percentile(self.ttft, 99),
            percentile(self.tbt, 99),
            errors / max(1, len(self.done)),
            shed / max(1, len(self.done)),
            self.peak,
        )


    def completed_stats(self, start, duration, revision=None, active_since_s=0.):
        """到达画像按发送归窗，完成样本按 end_s 归窗，TBT 取每个输出 token 间隔。"""
        def included(row):
            return revision is None or (row["config_revision"] == revision and row["send_s"] >= active_since_s)

        cohort = Window()
        cohort.arrivals = [r for r in self.arrivals if included(r)]
        cohort.done = [r for r in self.done if included(r)]
        ok = [r for r in cohort.done if not r["error"] and r["first_s"] is not None]
        cohort.ttft = [1000 * (r["first_s"] - r["send_s"]) for r in ok]
        cohort.tbt = [1000 * (b - a) for r in ok for a, b in zip(r["token_s"], r["token_s"][1:])]
        cohort.peak = self.peak if revision is None else self.revision_peaks.get(revision)
        return CompletionStats(**cohort.stats(start, duration).to_dict(), completed=len(cohort.done), valid_samples=len(ok))


class LiveControlRunner:
    def __init__(
        self,
        prep,
        active,
        out,
        scene,
        *,
        mode="controlled",
        window_s=None,
        url=URL,
        replicas=REPLICAS,
        gpu=False,
        tokenizer=None,
    ):
        self.prep, self.active, self.out = map(Path, (prep, active, out))
        self.scenario = read(self.prep / "scenarios.json")[scene]
        self.scene, self.mode = scene, mode
        self.width = self.scenario["window_s"] if window_s is None else window_s
        if mode not in ("controlled", "static") or not math.isfinite(self.width) or self.width <= 0:
            raise ValueError("模式或窗口时长无效")
        self.url, self.replicas, self.gpu, self.tokenizer = url, replicas, gpu, tokenizer
        self.top = FileBundleTopologyProvider(self.active).snapshot()
        self.phases = [
            p
            for _ in range(self.scenario.get("cycles", 1))
            for p in self.scenario["phases"]
            for _ in range(p["windows"])
        ]
        self.edges = [0.0]
        for phase in self.phases:
            width = window_s if window_s is not None else phase.get("window_s", self.width)
            if not math.isfinite(width) or width <= 0:
                raise ValueError("各段窗口须为正数")
            self.edges.append(self.edges[-1] + width)
        if not self.phases:
            raise ValueError("剧本至少需要一个窗口")
        self.windows = defaultdict(Window)
        self.records, self.timeline = [], []
        self.inflight = 0
        self.bridge = DynamoBridge(JsonlScalerSignalSink(self.out))
        self.fault_expiry = None

    def allocate(self, event):
        if self.bridge.allocation == event:
            return
        if not 1 <= event.gpu_count <= len(self.replicas):
            raise ValueError("Planner 分配超出已就绪副本")
        if event.deployment_mode != "cluster_aggregated":
            raise ValueError("在线伸缩要求同机型聚合副本")
        bridge = copy(self.bridge)
        new = bridge.on_planner_allocation(event, self.top)
        raw = render_endpoints_yaml(event.gpu_count, label_replicas=self.scene == "B")
        launch = self.active / "vllm_launch_plan.json"
        previous = launch.read_bytes()
        full = read(self.prep / "bundles" / self.scenario["bundle"] / launch.name)
        if event.gpu_count > len(full["replicas"]):
            raise ValueError("Planner 分配缺少对应引擎启动计划")
        full.update(
            gpu_count=event.gpu_count, num_replicas=event.gpu_count, replicas=full["replicas"][: event.gpu_count]
        )
        json_file(launch, full)
        try:
            atomic_write(self.active / "endpoints.yaml", raw.encode())
        except BaseException:
            atomic_write(launch, previous)
            raise
        self.top = replace(new, current_epp=FileBundleTopologyProvider(self.active).snapshot().current_epp)
        self.bridge = bridge
        self.allocation_applied_s = time.monotonic()
        with (self.out / "allocations.jsonl").open("a") as stream:
            write_row(stream, event.to_dict())

    def _resize(self, n, stamp, reason):
        if n != self.top.gpu_count:
            self.allocate(
                PlannerAllocationEvent(
                    f"{self.scene}-{stamp}",
                    iso(stamp),
                    self.top.topology_id,
                    n,
                    "cluster_aggregated",
                    None,
                    None,
                    reason,
                )
            )

    def _switcher(self, epoch):
        folder = self.prep / "bundles" / self.scenario["bundle"]

        def plan(label):
            return ApplyPlan(
                label,
                self.top.topology_id,
                "epp_routing_only",
                "routing_hot_reload",
                iso(epoch),
                rendered_epp_yaml=(folder / (label + ".yaml")).read_text(),
            )

        plans = {
            k: plan(v)
            for k, v in (("light", "queue"), ("agent_prefix", "prefix"), ("mixed_overload", "prefix_kv"))
        }
        self.healthy = plans["agent_prefix"]
        if self.scene == "B":
            plans["agent_prefix"] = plan("bad_route")
        self.applier = FileHotReloadApplier(self.active / "epp_config.yaml")
        if self.applier.path.read_text() != plans["light"].rendered_epp_yaml:
            raise ValueError("现役配置与起始路由不符")
        receipt = self.applier.apply(plans["light"])
        thresholds = RegimeThresholds(enter_overload_rps=4, exit_overload_rps=3)
        policy = SwitcherPolicy(
            confirm_windows=1 if self.scene == "B" else 2,
            cooldown_s=0,
            observe_windows=1,
            blacklist_ttl_s=self.scenario.get("ttl_s", 60),
            rollback_ttft_p99_ms=FAULT_TTFT_SLO_MS[bool(self.gpu)] if self.scene == "B" else 3500,
            rollback_tbt_p99_ms=180,
            rollback_degradation_pct=1000,
        )
        return OnlineSwitcher(
            RegimeDetector(thresholds),
            policy,
            plans,
            self.applier,
            JsonlAuditNotificationSink(self.out),
            active_receipt=receipt,
        )

    def _loads(self):
        result = {}
        for name in {p["load"] for p in self.phases}:
            path = self.prep / "loads" / (name + ".jsonl")
            rows = {r["req_id"]: r for r in objects(path)}
            result[name] = [(r, rows[r["id"]]) for r in load_trace(path, tokenizer=self.tokenizer)]
        return result

    async def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        loads = self._loads()
        width = self.width
        loop = asyncio.get_running_loop()
        origin = loop.time()

        def now():
            return loop.time() - origin

        def bucket(t):
            return self.windows[bisect_right(self.edges, t) - 1]

        stop = asyncio.Event()
        samples = {}

        def sample(i, row):
            old = samples.get(i, {})
            new = row["values"]
            for key, attr in (("prefix_cache_hits_total", "hits"), ("prefix_cache_queries_total", "queries")):
                if key in new and key in old and new[key] >= old[key]:
                    w = bucket(row["time_s"])
                    setattr(w, attr, getattr(w, attr) + new[key] - old[key])
            samples[i] = new

        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
            with ExitStack() as stack:

                def output(name):
                    return stack.enter_context((self.out / name).open("x", buffering=1))

                raw, interference = output("requests.jsonl"), output("interference.jsonl")
                for name in ("scale_signals.jsonl", "audit.jsonl"):
                    output(name)
                monitors = []
                workers = []
                inflight_by_revision = Counter()
                hot = []
                hot_stop = None
                hot_target = None
                for i, url in enumerate(self.replicas):
                    if self.gpu:
                        stack.enter_context(gpu_samples(self.out / f"gpu-{i}.csv", gpu_ids=[i], extended=True))
                    monitors.append(
                        asyncio.create_task(
                            sample_metrics(
                                session,
                                url,
                                now,
                                output(f"replica-{i}.jsonl"),
                                stop,
                                min(0.5, width / 4),
                                on_sample=lambda row, i=i: sample(i, row),
                            )
                        )
                    )

                async def send(item, meta, index, planned):
                    await asyncio.sleep(max(0, planned - now()))
                    revision, since = serving_revision()
                    sent = now()
                    w = bucket(sent)
                    w.arrivals.append(meta | dict(send_s=sent, config_revision=revision))
                    self.inflight += 1
                    w.peak = max(w.peak, self.inflight)
                    inflight_by_revision[revision] += 1
                    w.revision_peaks[revision] = max(w.revision_peaks.get(revision, 0), inflight_by_revision[revision])

                    def tokens(row, at, count):
                        target = bucket(at)
                        if row["token_s"]:
                            target.tbt.append(1000 * (at - row["token_s"][-1]))
                        else:
                            target.ttft.append(1000 * (at - row["send_s"]))
                        target.tbt.extend([0.0] * (count - 1))

                    ident = f"{index}-{item['id']}"
                    row = await request(
                        session,
                        "",
                        self.model,
                        item | dict(id=ident),
                        now,
                        planned,
                        headers={"x-request-class": item["req_class"], "x-stage8c-id": ident},
                        endpoint=self.url,
                        on_tokens=tokens,
                    )
                    self.inflight -= 1
                    inflight_by_revision[revision] -= 1
                    row.update(
                        req_class=item["req_class"],
                        config_revision=revision,
                        active_since_s=since,
                        window=index,
                        block_hashes=meta.get("block_hashes", []),
                        requested_input=meta["input_tokens"],
                        requested_output=meta["output_tokens"],
                    )
                    bucket(row["end_s"]).done.append(row)
                    self.records.append(row)
                    write_row(raw, row)

                async def bombard(port, finished, worker):
                    series = 0
                    while not finished.is_set():
                        ident = f"hot-{worker}-{series}"
                        prompt = ("background compute " * 2048) + ident
                        item = dict(
                            id=ident,
                            request=dict(
                                messages=[dict(role="user", content=prompt)],
                                max_tokens=256,
                                ignore_eos=True,
                                temperature=0,
                            ),
                        )
                        row = await request(
                            session,
                            self.replicas[port],
                            self.model,
                            item,
                            now,
                            now(),
                            headers={"x-request-class": "batch", "x-stage8c-id": ident},
                        )
                        write_row(
                            interference,
                            dict(
                                id=ident,
                                replica=port,
                                start=row["send_s"],
                                end=row["end_s"],
                                error=row["error"],
                                status=row.get("http_status"),
                            ),
                        )
                        if row["error"]:
                            raise RuntimeError(f"干扰请求失败 {row['error']}")
                        series += 1

                batch_slo = read(self.prep / "objective.json")["classes"].get("batch", {})
                self.model = read(self.active / "vllm_launch_plan.json")["model"]
                epoch = time.time()
                switcher = (
                    self._switcher(epoch) if self.mode == "controlled" and self.scene in ("A", "B") else None
                )
                origin = loop.time()
                epoch = time.time()
                clock_origin = time.monotonic() - now()
                revision = switcher.active_receipt.revision_id if switcher else digest(self.active / "epp_config.yaml")
                since = 0.
                log_path = self.out / "epp.log"
                reloads = stack.enter_context(log_path.open()) if switcher and log_path.exists() else None
                if reloads:
                    reloads.seek(0, 2)

                def serving_revision():
                    nonlocal revision, since
                    if not switcher and self.bridge.allocation:
                        revision = self.bridge.allocation.event_id
                        since = self.allocation_applied_s - clock_origin
                    if switcher and revision != switcher.active_receipt.revision_id and reloads:
                        expected = switcher.active_receipt.files_sha256["epp_config.yaml"][:12]
                        while True:
                            pos = reloads.tell()
                            line = reloads.readline()
                            if not line.endswith("\n"):
                                reloads.seek(pos)
                                break
                            ack = json.loads(line)
                            if ack.get("body") == "config reload completed" and ack.get("contentHash") == expected:
                                revision = switcher.active_receipt.revision_id
                                since = datetime.fromisoformat(ack["timestamp"]).timestamp() - epoch
                                break
                    return revision, since

                try:
                    for i, phase in enumerate(self.phases):
                        start, end = self.edges[i : i + 2]
                        width = end - start
                        self.windows[i].peak = self.inflight
                        self.windows[i].revision_peaks = dict(inflight_by_revision)
                        if phase.get("replicas"):
                            self._resize(phase["replicas"], epoch + start, "摘除或恢复单副本")
                        if (
                            phase.get("scale_in")
                            and self.top.gpu_count > 2
                            and i
                            and self.timeline[-1]["load"] == "light"
                        ):
                            self._resize(phase["scale_in"], epoch + start, "低谷窗口完成，回收预留副本")
                        serving = (
                            switcher.active_plan_id
                            if switcher
                            else ("protect" if self.scene == "C" and self.top.gpu_count == 2 else "queue")
                        )
                        count = self.top.gpu_count
                        inject = "hotspot" in phase and (
                            self.fault_expiry is None or epoch + start < self.fault_expiry
                        )
                        target = phase["hotspot"] if inject else None
                        if target != hot_target:
                            if hot_stop is not None:
                                hot_stop.set()
                            hot_target = target
                            if target is not None:
                                hot_stop = asyncio.Event()
                                hot.extend(
                                    asyncio.create_task(bombard(target, hot_stop, f"{i}-{j}"))
                                    for j in range(12 if self.gpu else 4)
                                )
                        for item, meta in loads[phase["load"]]:
                            if item["arrival_s"] < width:
                                if "request_class" in phase:
                                    item = item | dict(req_class=phase["request_class"])
                                    meta = meta | dict(req_class=phase["request_class"])
                                workers.append(asyncio.create_task(send(item, meta, i, start + item["arrival_s"])))
                        await asyncio.sleep(max(0, end - now()))
                        window = self.windows[i]
                        stats = window.stats(epoch + start, width)
                        # 构造相邻窗口共享的精确右边界，避免浮点舍入令观察窗延迟。
                        stats = replace(stats, window_end_s=epoch + end)
                        active_revision, active_since = serving_revision()
                        effective = window.completed_stats(epoch + start, width, active_revision, active_since)
                        all_stats = window.completed_stats(epoch + start, width)
                        effective = replace(effective, window_end_s=stats.window_end_s)
                        all_stats = replace(all_stats, window_end_s=stats.window_end_s)
                        event = None
                        if switcher:
                            if self.fault_expiry is not None and epoch + end >= self.fault_expiry:
                                await asyncio.sleep(max(0, self.retry_after - loop.time()))
                                switcher.regime_plans["agent_prefix"] = self.healthy
                            if active_revision == switcher.active_receipt.revision_id:
                                event = switcher.step(effective, global_stats=all_stats)
                            else:
                                # watcher 尚未确认切换，只有全局崩盘可以触发回滚。
                                pending = window.completed_stats(epoch + start, width, switcher.active_receipt.revision_id)
                                event = switcher.step(replace(pending, window_end_s=all_stats.window_end_s), all_stats)
                            if event and event.event_type in ("switch", "rollback") and not reloads:
                                revision, since = switcher.active_receipt.revision_id, now()
                            if event and event.event_type == "rollback":
                                self.fault_expiry = switcher.blacklist.get("bad_route")
                                self.retry_after = loop.time() + switcher.policy.blacklist_ttl_s
                        batch = [r for r in window.done if r["req_class"] == "batch"]
                        shed = sum(r.get("http_status") == 429 for r in batch)
                        signal = None
                        if self.scene == "C" and self.mode == "controlled":
                            signal = self.bridge.evaluate_capacity(
                                stats,
                                self.top,
                                protected=count == 2,
                                low_priority_shed_rate=shed / len(batch) if batch else None,
                                max_gpu_count=len(self.replicas),
                            )
                            if signal:
                                self._resize(
                                    min(4, count + signal.suggested_delta_gpus), epoch + end, signal.reason
                                )
                        self.timeline.append(
                            dict(
                                index=i,
                                phase=phase.get("label", phase["load"]),
                                load=phase["load"],
                                decision_elapsed_s=now(),
                                stats=stats.to_dict(),
                                effective_stats=effective.to_dict(),
                                all_stats=all_stats.to_dict(),
                                active_revision=active_revision,
                                active_since_s=active_since,
                                completed=len(window.done),
                                replicas=count,
                                batch_completed=len(batch),
                                batch_429=shed,
                                batch_goodput_rps=summarize(
                                    batch,
                                    width,
                                    batch_slo.get("ttft_slo_ms", 4500),
                                    batch_slo.get("tpot_slo_ms", 500),
                                )["goodput_rps"],
                                prefix_hit_rate=window.hits / window.queries if window.queries else None,
                                serving=serving,
                                event=event.event_type if event else None,
                                next_plan=switcher.active_plan_id if switcher else None,
                                blacklist=dict(switcher.blacklist) if switcher else {},
                                signal=signal.to_dict() if signal else None,
                            )
                        )
                        json_file(self.out / "windows.json", self.timeline)
                    if hot_stop is not None:
                        hot_stop.set()
                    await asyncio.gather(*workers, *hot)
                    revision, since = serving_revision()
                finally:
                    stop.set()
                    for task in workers + hot:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*workers, *hot, return_exceptions=True)
                    metrics = await asyncio.gather(*monitors)
        end_s = now()
        summary = summarize(self.records, end_s)
        drain = self.windows[len(self.phases)]
        if drain.done:
            last = self.edges[-1]
            summary["drain_all_stats"] = drain.completed_stats(epoch + last, end_s - last).to_dict()
            summary["drain_effective_stats"] = drain.completed_stats(epoch + last, end_s - last, revision, since).to_dict()
        summary.update(
            scene=self.scene,
            mode=self.mode,
            measured_window_s=width,
            audit_events=len(read_audit_log(self.out / "audit.jsonl")),
            replica_metrics=metrics,
            other_errors=sum(bool(r["error"]) and r.get("http_status") != 429 for r in self.records),
            http_429=sum(r.get("http_status") == 429 for r in self.records),
        )
        json_file(self.out / "summary.json", summary)
        if summary["other_errors"]:
            raise RuntimeError(f"{self.scene} 有 {summary['other_errors']} 条非 429 错误")
        return summary


def plot_compare(paths, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for path in paths:
        rows = read(path / "windows.json")
        start = rows[0]["stats"]["window_start_s"]
        xs = [r["stats"]["window_end_s"] - start for r in rows]
        mode = read(path / "summary.json")["mode"]
        for ax, key, label in zip(
            axes,
            ("observed_ttft_p99_ms", "observed_tbt_p99_ms", "prefix_hit_rate", "shed_rate"),
            ("P99 TTFT (ms)", "P99 TBT (ms)", "Prefix hit ratio", "HTTP 429 ratio"),
        ):
            ax.plot(xs, [r.get(key, r["stats"].get(key)) for r in rows], ".-", label=mode)
            ax.set_ylabel(label)
            for x, r in zip(xs, rows):
                if r["event"] in ("switch", "rollback"):
                    ax.axvline(x, color="red" if r["event"] == "rollback" else "grey", lw=0.8, ls="--")
                    if ax is axes[0]:
                        ax.annotate(
                            r["next_plan"], (x, 1), xycoords=("data", "axes fraction"), rotation=30, fontsize=8
                        )
    axes[0].legend()
    axes[-1].set_xlabel("Elapsed seconds")
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=list("ABCD"))
    parser.add_argument("--prep", type=Path, default=OUT)
    parser.add_argument("--active", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["controlled", "static"], default="controlled")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--window-s", type=float)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    asyncio.run(
        LiveControlRunner(
            args.prep,
            args.active,
            args.out,
            args.scene,
            mode=args.mode,
            url=args.url,
            window_s=args.window_s,
            gpu=args.gpu,
            tokenizer=args.tokenizer,
        ).run()
    )
