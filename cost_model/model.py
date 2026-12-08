"""两条路径分别最小化相对残差平方和，所有成本项非负。"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .evaluate import valid_steps
from .features import features
from .parallel import validate_cost_topology
from .registry import MIXED, architecture_for, decode_terms

_DEFAULT = object()


def matrix(rows, terms):
    return np.array([[row[k] for k in terms] for row in rows], dtype=float).reshape(-1, len(terms))


def fit_coefficients(x, y, *, offset=0.):
    if not len(y):
        raise ValueError("每条执行路径至少需要一个有效训练步")
    # QR 压缩后枚举非负解所在的面；复用 NumPy，无需额外求解器。
    a = x / y[:, None]
    scale = np.linalg.norm(a, axis=0)
    scale[scale == 0] = 1
    q, r = np.linalg.qr(a / scale, mode="reduced")
    target = q.T @ (1. - np.broadcast_to(offset, y.shape) / y)
    best = np.zeros(x.shape[1])
    loss = np.linalg.norm(target)
    for size in range(1, len(best) + 1):
        for cols in combinations(range(len(best)), size):
            sub = r[:, cols]
            values = np.linalg.lstsq(sub, target, rcond=None)[0]
            if np.all(values >= 0):
                error = np.linalg.norm(sub @ values - target)
                if error < loss:
                    best[:] = 0
                    best[list(cols)] = values
                    loss = error
    return best / scale


class CostModel:
    def __init__(self, token_term="num_decode_tokens", include_max=True, *, architecture="dense", prefill_ridge=_DEFAULT,
                 mixed_include_max=False, arch_params=None, parallel=None, mixed_graph_term="piecewise"):
        self.architecture = architecture
        arch = architecture_for(architecture)
        if arch_params is None:
            arch_params = {}
        if not isinstance(arch_params, dict) or arch_params.keys() - set(arch.param_names):
            raise ValueError("未知 arch_params 字段")
        self.arch_params = arch.params(arch_params)
        self.parallel = parallel
        if parallel is not None:
            validate_cost_topology({"architecture": architecture, **self.arch_params}, parallel)
        if mixed_graph_term not in ("piecewise", "eager"):
            raise ValueError("mixed_graph_term 须为 piecewise 或 eager")
        self.mixed_graph_term = mixed_graph_term
        self.terms = {"pure_decode": decode_terms(token_term, include_max) if arch.legacy_decode_options else arch.pure_decode,
                      "prefill_or_mixed": tuple(mixed_graph_term if t == "piecewise" else t for t in arch.prefill_or_mixed)}
        if prefill_ridge is _DEFAULT:
            prefill_ridge = None if arch.legacy_decode_options else arch.prefill_ridge
        if prefill_ridge is not None:
            if type(prefill_ridge) is not int or prefill_ridge <= 0:
                raise ValueError("Prefill 拐点须为正整数")
            self.terms["prefill_or_mixed"] += ("prefill_above_ridge",)
        if mixed_include_max:
            self.terms["prefill_or_mixed"] += ("kv_tokens_max",)
        self.prefill_ridge = prefill_ridge
        self.version = 2 if prefill_ridge is not None or mixed_include_max or mixed_graph_term == "eager" else 1
        if self.arch_params or parallel is not None:
            self.version = 3
        self.coefficients = {}

    def features(self, batch):
        return features(batch, prefill_ridge=self.prefill_ridge, architecture=self.architecture,
                        arch_params=self.arch_params)

    def fit(self, trace, *other_traces):
        """每个参数是一份独立、按时间排序的 trace，分别剔除其冷启动首步。"""
        groups = {k: [] for k in self.terms}
        for source in (trace, *other_traces):
            for row in valid_steps(source):
                f = self.features(row)
                groups[f["path"]].append((f, row["step_duration_ms"]))
        coefficients = {}
        for path, terms in self.terms.items():
            samples = groups[path]
            x = matrix((f for f, _ in samples), terms)
            values = fit_coefficients(x, np.array([t for _, t in samples]))
            coefficients[path] = dict(zip(terms, map(float, values), strict=True))
        self.coefficients = coefficients
        return self

    def predict_step(self, batch_spec):
        f = self.features(batch_spec)
        if not f["num_scheduled_tokens"]:
            return 0.0
        if not self.coefficients:
            raise ValueError("请先拟合或加载成本模型")
        return sum(c * f[k] for k, c in self.coefficients[f["path"]].items())

    def predict_trace(self, iterations):
        """逐行预测，与输入同序、等长。空步返回 0。"""
        return [self.predict_step(row) for row in iterations]

    def explain_coefficients(self):
        explanations = architecture_for(self.architecture).explanations
        return {path: {k: dict(value=v, unit=explanations[k][0], meaning=explanations[k][1])
                       for k, v in coefs.items()} for path, coefs in self.coefficients.items()}

    def save(self, path, *, version=None):
        if not self.coefficients:
            raise ValueError("请先拟合成本模型")
        if version is None:
            version = self.version
        if type(version) is not int or version not in (1, 2, 3) or version < self.version:
            raise ValueError("不兼容的成本模型版本")
        ridge = {} if self.prefill_ridge is None else {"prefill_ridge": self.prefill_ridge}
        metadata = {"arch_params": self.arch_params} if self.arch_params else {}
        if self.parallel is not None:
            metadata["parallel"] = self.parallel
        Path(path).write_text(json.dumps({"version": version, **metadata, **ridge, "coefficients": self.coefficients,
                                          **({"architecture": self.architecture} if self.architecture != "dense" else {})},
                                        indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (type(data["version"]) is not int or data["version"] not in (1, 2, 3)
                or (data["version"] < 3 and ("arch_params" in data or "parallel" in data))
                or (data["version"] == 1 and "prefill_ridge" in data)):
            raise ValueError("不支持的成本模型版本")
        coefs = data["coefficients"]
        d = coefs["pure_decode"]
        mixed = coefs.get("prefill_or_mixed")
        if not isinstance(mixed, dict):
            raise ValueError("缺少有效的混批系数表")
        graph_terms = {"piecewise", "eager"}.intersection(mixed)
        if len(graph_terms) != 1 or (data["version"] == 1 and "eager" in graph_terms):
            raise ValueError("混批图模式项或成本模型版本无效")
        model = cls("padded_tokens" if "padded_tokens" in d else "num_decode_tokens", "kv_tokens_max" in d,
                    architecture=data.get("architecture", "dense"), prefill_ridge=data.get("prefill_ridge"),
                    arch_params=data.get("arch_params"), parallel=data.get("parallel"),
                    mixed_graph_term=graph_terms.pop(), mixed_include_max=data["version"] >= 2 and "kv_tokens_max" in mixed)
        if (set(coefs) != set(model.terms) or any(set(coefs[p]) != set(terms) for p, terms in model.terms.items())
                or any(type(c) not in (float, int) or not np.isfinite(c) or c < 0
                       for group in coefs.values() for c in group.values())):
            raise ValueError("成本模型项或系数无效")
        model.version = data["version"]
        model.coefficients = coefs
        return model
