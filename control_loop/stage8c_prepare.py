"""离线搜索、渲染并冻结 8C 剧本。每次生成到新目录，清单覆盖所有运行输入。"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from apply.epp_config import render_cluster_bundle, render_epp_config
from cost_model.profile import ROOT
from observer.schema import write_row
from sweep.results import digest, json_file
from .stage8b_demo import WEIGHTS, WEIGHT_KEYS
from .topology import read_yaml

OUT = ROOT / "control_loop/results/2026-12-08_stage8c_prep"
OLD = ROOT / "search/results/2026-12-08_stage7c_a800"
PROFILE = ROOT / "cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json"
OBJECTIVE = ROOT / "search/results/2026-12-07_stage7c_a800/cluster_mixed_slo/search_spec.json"
CALIB = ROOT / "search/results/2026-12-08_stage7c_calib/pd_auto_demo/throughput.json"


def read(path):
    return json.loads(path.read_bytes())


def manifest(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "sha256.json"
    }


def verify(root):
    if manifest(root) != read(root / "sha256.json"):
        raise ValueError(f"配置包 SHA-256 不一致 {root}")


def traces(out):
    def save(name, rows):
        with (out / (name + ".jsonl")).open("w") as stream:
            for row in sorted(rows, key=lambda r: r["arrival_s"]):
                write_row(stream, row)

    def row(i, at, cls, length, output, blocks=()):
        return dict(
            req_id=f"{cls}-{i}",
            arrival_s=round(at, 5),
            req_class=cls,
            input_tokens=length,
            output_tokens=output,
            block_hashes=list(blocks),
        )

    save("light", [row(i, i, "chat", 256, 16) for i in range(25)])
    save("chat", [row(i, i / 6, "chat", 256, 16) for i in range(150)])
    save("agent", [row(i, i / 2, "agent", 1024, 32, ["dialog-" + str(i % 2)] * 12) for i in range(50)])
    save(
        "mixed",
        [row(i, i / 6, ("chat", "agent", "batch")[i % 3], (256, 1024, 512)[i % 3], 32) for i in range(150)],
    )
    # 每组先由 Chat 占用并发，再到达 Batch。429 来自 EPP 实际准入。
    save(
        "capacity",
        [
            row(8 * i + j, i + 0.065 * j, ("chat", "agent", *(["batch"] * 6))[j], 512, 64)
            for i in range(25)
            for j in range(8)
        ],
    )
    waves = [row(i, i / 2, "chat", 256, 128) for i in range(360)]
    waves.extend(
        row(1000 + wave * 8 + j, 30 + wave * 60 + j * 0.04, "batch", 8192, 16)
        for wave in range(3)
        for j in range(8)
    )
    save("waves", waves)
    shutil.copyfile(OLD / "block3_load.jsonl", out / "block3_load.jsonl")


def scenarios():
    def phase(load, count, **actions):
        return dict(load=load, windows=count, **actions)

    cycle = [phase("mixed", 1, label="spike"), phase("agent", 3), phase("mixed", 3), phase("light", 2)]
    return {
        "A": dict(window_s=25, bundle="online", phases=[phase("light", 2), *cycle, *cycle]),
        "B": dict(window_s=15, bundle="fault", ttl_s=60, phases=[phase("agent", 20, hotspot=3, fault=True)]),
        "C": dict(
            window_s=25,
            bundle="capacity",
            initial_replicas=2,
            phases=[phase("capacity", 6), phase("light", 3, scale_in=2)],
        ),
        "D": dict(
            window_s=25,
            bundle="online",
            phases=[
                phase("chat", 2),
                phase("chat", 2, hotspot=3),
                phase("chat", 2, replicas=3),
                phase("chat", 2, replicas=4),
            ],
        ),
    }


def search_bundle(spec, dest):
    import sys

    dest.mkdir(parents=True)
    json_file(dest / "objective.json", spec)
    subprocess.run(
        [sys.executable, "-m", "search.cli", dest / "objective.json", "--profile", PROFILE, "--out", dest],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    doc = read(dest / "recommendation.json")
    del doc["elapsed_seconds"]
    json_file(dest / "recommendation.json", doc)
    if not doc["recommended"]:
        raise ValueError(f"{spec['name']} 在指定网格没有满足约束的配置")
    return doc


def freeze(out, objective):
    loads = out / "loads"
    loads.mkdir()
    traces(loads)
    online = read(objective)
    path = objective.parent / online["workload"]["trace"]
    shutil.copyfile(path, loads / "business.jsonl")
    json_file(out / "objective.json", online | dict(workload=dict(trace="loads/business.jsonl")))
    json_file(out / "scenarios.json", scenarios())
    itl = read(ROOT / "control_loop/results/2026-12-08_stage8a/cluster/strict_itl/objective.json")
    json_file(out / "itl-objective.json", itl | dict(workload=dict(trace="loads/block3_load.jsonl")))
    render_options = dict(endpoints_path="endpoints.yaml", include_priority_bands=True)
    business = out / "bundles/business"
    doc = search_bundle(online | dict(workload=dict(trace="../../loads/business.jsonl")), business)
    render_cluster_bundle(doc, business, **render_options)
    winner = doc["recommended"]
    engine = winner["params"]
    # 7.9 消融保留搜索选中的 scorer、优先级和并发。与 7C 对照使用同一抓取周期。
    no_shed = winner["epp"] | dict(shed_enabled=False, shed_rules=[], metrics_scrape_interval_s=0.1)
    render_cluster_bundle(
        doc | dict(recommended=winner | dict(epp=no_shed)), out / "bundles/no_shed", **render_options
    )
    base = read(CALIB)["objective"]
    for name, budget, seqs, prefills in [
        ("online", engine["max_num_batched_tokens"], engine["max_num_seqs"], 0),
        ("agg8192", 8192, 1024, 0),
        ("agg1024", 1024, 16, 0),
        ("1P3D", 8192, 1024, 1),
        ("2P2D", 8192, 1024, 2),
        ("3P1D", 8192, 1024, 3),
    ]:
        online_scene = name == "online"
        spec = dict(online if online_scene else base)
        cluster = spec["cluster"] | dict(replicas=4, mode="aggregated", metrics_scrape_interval_s=0.1)
        if prefills:
            cluster.update(mode="disaggregated", prefill_replicas=prefills, decode_replicas=4 - prefills)
        spec.update(
            cluster=cluster,
            workload=dict(trace="../../loads/" + ("business" if online_scene else "block3_load") + ".jsonl"),
            search_space=dict(
                max_num_batched_tokens=[budget],
                max_num_seqs=[seqs],
                policies=[engine["policy"] if online_scene else "fcfs"],
                epp=dict(scorer_profiles=["llm_d_default"], shed_profiles=["no_shed"]),
            ),
        )
        # 这是固定引擎的实验对照。业务 SLO 归档后验收，不以 SLO 筛掉负对照。
        spec["constraints"] = []
        dest = out / "bundles" / name
        doc = search_bundle(spec, dest)
        render_cluster_bundle(doc, dest, **render_options)
        if online_scene:
            for bundle in ("online", "fault", "capacity"):
                folder = out / "bundles" / bundle
                folder.mkdir(exist_ok=True)
                candidate = doc["recommended"]
                epp = candidate["epp"]
                if bundle == "capacity":
                    epp = epp | dict(
                        shed_enabled=True,
                        shed_rules=[
                            dict(req_class="batch", max_priority=-1, concurrency_saturation_threshold=0.04)
                        ],
                    )
                options = render_options | dict(
                    fault_replica=3 if bundle == "fault" else None,
                    protect_up_to=2 if bundle == "capacity" else None,
                )
                for label, weights in WEIGHTS.items():
                    config = epp | dict(zip(WEIGHT_KEYS, weights))
                    variant = doc | dict(recommended=candidate | dict(epp=config))
                    if label == "queue":
                        render_cluster_bundle(variant, folder, label_replicas=bundle == "fault", **options)
                    if label != "bad_route" or bundle == "fault":
                        (folder / (label + ".yaml")).write_text(
                            render_epp_config(variant, pin_fault=label == "bad_route", **options)
                        )
    envoy = read_yaml((ROOT / "deploy/standalone/envoy_epp.yaml").read_text())
    (listener,) = envoy["static_resources"]["listeners"]
    listener["address"]["socket_address"]["address"] = "127.0.0.1"
    manager = listener["filter_chains"][0]["filters"][0]["typed_config"]
    manager["access_log"] = [
        dict(
            name="envoy.access_loggers.file",
            typed_config={
                "@type": "type.googleapis.com/envoy.extensions.access_loggers.file.v3.FileAccessLog",
                "path": "routes.jsonl",
                "log_format": {
                    "json_format": dict(
                        id="%REQ(X-STAGE8C-ID)%",
                        upstream="%UPSTREAM_HOST%",
                        status="%RESPONSE_CODE%",
                        cls="%REQ(X-REQUEST-CLASS)%",
                    )
                },
            },
        )
    ]
    json_file(out / "envoy.json", envoy)


def prepare(out, objective=OBJECTIVE):
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        result = Path(tmp) / "freeze"
        result.mkdir()
        freeze(result, objective)
        (result / "bin").mkdir()
        for binary, cwd in [("epp-objective", ROOT / "epp_plugins"), ("pd-sidecar", ROOT.parent / "llm-d-router")]:
            subprocess.run(
                ["go", "build", "-trimpath", "-ldflags=-s -w", "-o", result / "bin" / binary, "./cmd/" + binary],
                cwd=cwd,
                check=True,
                env=os.environ | dict(CGO_ENABLED="0", GOOS="linux", GOARCH="amd64"),
            )
        json_file(result / "sha256.json", manifest(result))
        if out.exists():
            verify(out)
            if read(out / "sha256.json") != read(result / "sha256.json"):
                raise FileExistsError(f"已有不同冻结包 {out}，请指定新 --out")
        else:
            result.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", type=Path, default=OBJECTIVE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(prepare(args.out, args.objective))
