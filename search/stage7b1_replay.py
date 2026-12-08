"""对已落盘的两套基线及推荐逐项做控制变量复测。"""
import json
import sys
from dataclasses import replace
from pathlib import Path

from apply.deployer import referenced_profile
from cost_model.model import CostModel
from simulator import EPPConfig
from simulator.archive import ROOT
from spec import evaluate_metrics, parse
from sweep.results import json_file
from .cli import inputs
from .cluster_grid import measure


def replay(directory):
    for scenario in ("agent", "mixed"):
        result = json.loads((directory / scenario / "recommendation.json").read_text())
        spec = parse(result["objective"])
        requests, source = inputs(spec, ROOT / "spec/examples")
        if source != result["input"]:
            raise ValueError("trace 与推荐的输入指纹不符")
        env = referenced_profile(spec.model, result["profile"])
        cost = CostModel.load(env.cost_path)
        slos = {k: (v.get("ttft_slo_ms", 1000), v.get("tpot_slo_ms", 50)) for k, v in spec.classes.items()}
        trials = []
        if scenario == "agent":
            for name in ("baseline_rr", "baseline_llm_d_default", "recommended"):
                for source_mode in ("approx_lru", "exact_kv"):
                    trials.append((name + "_" + source_mode, name, {}, dict(prefix_source=source_mode)))
        else:
            trials = [("recommended", "recommended", {}, {}),
                      ("fcfs", "recommended", dict(policy="fcfs"), {}),
                      ("no_propagation", "recommended", {}, dict(propagate_priority=False)),
                      ("no_admitter", "recommended", {}, dict(shed_enabled=False))]
        out = {}
        for label, name, params, changes in trials:
            row = result[name]
            cfg = replace(EPPConfig.from_dict(row["epp"]), **changes)
            params = row["params"] | params
            m = measure(requests, env, cost, params, row["hardware"], result["num_replicas"], cfg, slos)
            if params == row["params"] and cfg == EPPConfig.from_dict(row["epp"]) and m != row["metrics"]:
                raise ValueError("相同配置重放指标发生漂移")
            out[label] = dict(params=params, epp_overrides=changes, metrics=m,
                              strict=evaluate_metrics(m, spec, apply_margin=True, allow_missing_samples=True))
        json_file(directory / scenario / "controlled_replays.json", out)


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
