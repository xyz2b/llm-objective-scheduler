"""把同一日的请求需求、观测与质量审计作为一个不可变目录发布。"""
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, fields, replace
from datetime import date, datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from apply.thermal import thermal_gate
from bench.benchmark import percentile
from cost_model.profile import GATE_DEFAULTS
from observer.schema import iterations, objects, write_row
from simulator import RequestSpec
from sweep.results import digest, json_file
from .interfaces import BaseTraceSource, GpuSample, RawRequestRecord, RequestMetadata, TraceSource


def _pick(row, cls):
    return {f.name: row[f.name] for f in fields(cls) if f.name in row}


def _timestamp(value):
    try:
        return float(value)
    except ValueError:
        try:
            stamp = datetime.fromisoformat(value.replace("/", "-"))
        except ValueError as exc:
            raise ValueError(f"gpu.csv.timestamp 无效：{value}") from exc
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.timestamp()


def _gpu_rows(path):
    with path.open() as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        for row in rows:
            if rows.line_num == 1 and row[0] in ("timestamp_s", "timestamp"):
                header = [s.strip().split(" [")[0] for s in row]
                break
            if len(row) not in (6, 7):
                raise ValueError("gpu.csv 无表头行须为 timestamp,util,memory,power,temp,sm")
            yield GpuSample(_timestamp(row[0]), 0, float(row[4]), float(row[5]), float(row[1]),
                            int(row[6], 0) if len(row) == 7 else None)
        else:
            return
        aliases = {"timestamp": "timestamp_s", "index": "gpu_index", "temperature.gpu": "temp_c",
                   "clocks.current.sm": "sm_mhz", "clocks_throttle_reasons.active": "throttle_mask", "utilization.gpu": "util_pct"}
        for row in rows:
            values = dict(zip([aliases.get(k, k) for k in header], row, strict=True))
            for key in ("timestamp_s", "temp_c", "sm_mhz", "util_pct"):
                if key not in values:
                    raise ValueError(f"gpu.csv 缺少 {key}")
            yield GpuSample(_timestamp(values["timestamp_s"]), int(values.get("gpu_index", 0)),
                            float(values["temp_c"]), float(values["sm_mhz"]), float(values["util_pct"]),
                            int(values["throttle_mask"], 0) if values.get("throttle_mask") else None)


class LocalFileTraceSource(BaseTraceSource):
    """请求 JSONL 或 bench 目录；同目录可自动发现迭代与温频文件。"""
    def __init__(self, requests, *, metadata=None, iterations_path=None, gpu_csv=None):
        path = Path(requests)
        self.requests = path / "requests.jsonl" if path.is_dir() else path
        self.metadata = Path(metadata) if metadata else None
        self.steps = self._optional(iterations_path, "iterations.jsonl")
        self.gpu = self._optional(gpu_csv, "gpu.csv")

    def _optional(self, explicit, name):
        if explicit is not None:
            return Path(explicit)
        sibling = self.requests.with_name(name)
        return sibling if sibling.exists() else None

    def read_requests(self) -> list[RawRequestRecord]:
        result = []
        self._raw_bytes = self.requests.read_bytes()
        for line_no, line in enumerate(self._raw_bytes.splitlines(), 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"requests 第 {line_no} 行 JSON 无效") from exc
            if not isinstance(row, dict):
                raise ValueError(f"requests 第 {line_no} 行须为对象")
            data = _pick(row, RawRequestRecord)
            if "req_id" not in data and "id" in row:
                data["req_id"] = str(row["id"])
            if "id" in row and row.get("send_s") is not None:
                # bench 的 arrival_s 是计划偏移，send_s 才是请求实际发出的时刻。
                data["arrival_s"] = row["send_s"]
            elif "arrival_s" not in data:
                data["arrival_s"] = row.get("planned_s")
            if "first_s" in row:
                data.setdefault("first_token_s", row["first_s"])
            result.append(RawRequestRecord.from_dict(data))
        return result

    def read_request_metadata(self) -> dict[str, RequestMetadata] | None:
        if self.metadata is None:
            return None
        result = {}
        for row in objects(self.metadata):
            record = RequestMetadata.from_dict(_pick(row, RequestMetadata))
            if record.req_id in result:
                raise ValueError(f"metadata.req_id 重复：{record.req_id}")
            result[record.req_id] = record
        return result

    def read_iterations(self) -> list[dict] | None:
        return list(iterations(self.steps)) if self.steps else None

    def read_gpu_samples(self) -> list[GpuSample] | None:
        if self.gpu:
            return list(_gpu_rows(self.gpu))
        shards = sorted(self.requests.parent.glob("gpu-[0-9]*.csv"))
        if not shards:
            return None
        samples = []
        for path in shards:
            index = int(path.stem.removeprefix("gpu-"))
            samples.extend(replace(s, gpu_index=index) for s in _gpu_rows(path))
        return samples


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            write_row(stream, row)


def _thermal(samples, profile, directory):
    if samples is None:
        return {"status": "no_samples", "passed": None}
    write_rows(directory / "gpu_samples.jsonl", (s.to_dict() for s in samples))
    if profile is None:
        return {"status": "no_profile", "passed": None}
    limits = {k: profile.gpu[k] for k in (*GATE_DEFAULTS, "nominal_sm_mhz", "max_power_cap_low_ratio") if k in profile.gpu}
    devices = defaultdict(list)
    for s in samples:
        devices[s.gpu_index].append(s)
    audits = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "gpu.csv"
        for index, group in sorted(devices.items()):
            if not any(s.util_pct >= 80 for s in group):
                audits[str(index)] = {"passed": False, "busy_samples": 0, "reason": "繁忙期采样不足"}
                continue
            with path.open("w") as stream:
                writer = csv.writer(stream)
                for s in group:
                    writer.writerow([s.timestamp_s, s.util_pct, 0, 0, s.temp_c, s.sm_mhz]
                                    + ([] if s.throttle_mask is None else [s.throttle_mask]))
            audits[str(index)] = thermal_gate(path, **limits)
    passed = bool(audits) and all(a["passed"] for a in audits.values())
    return dict(status="evaluated", passed=passed, by_gpu=audits, limits=limits)


def _demand(records, metadata):
    replay, seen, classes = [], set(), Counter()
    counts = dict(total=len(records), ok=0, dropped_429=0, other_error=0,
                  backfilled_dropped=0, unattributed_dropped=0)
    for raw in sorted(records, key=lambda r: r.arrival_s):
        if raw.req_id in seen:
            raise ValueError(f"req_id 重复：{raw.req_id}")
        seen.add(raw.req_id)
        dropped = raw.http_status == 429
        failed = bool(raw.error) or (raw.http_status is not None and raw.http_status >= 400)
        category = "ok"
        if dropped:
            category = "dropped_429"
        elif failed:
            category = "other_error"
        counts[category] += 1
        meta = metadata.get(raw.req_id)
        if meta and meta.req_id != raw.req_id:
            raise ValueError(f"metadata.req_id 与键 {raw.req_id} 不符")
        values = _pick(raw.to_dict(), RequestSpec)
        missing = raw.input_tokens is None or raw.output_tokens is None
        if meta:
            for key in ("input_tokens", "output_tokens", "req_class", "block_hashes", "prefix_tokens"):
                if values[key] in (None, "", (), 0):
                    values[key] = getattr(meta, key)
        classes[values["req_class"]] += 1
        if values["input_tokens"] is None or values["output_tokens"] is None:
            if dropped:
                counts["unattributed_dropped"] += 1
            elif not failed:
                raise ValueError(f"input_tokens/output_tokens 缺失：成功请求 {raw.req_id}")
            continue
        if dropped and missing:
            counts["backfilled_dropped"] += 1
        if not replay:
            start = raw.arrival_s
        values["arrival_s"] -= start
        replay.append(RequestSpec(**values))
    return replay, counts, classes


def archive_day(source: TraceSource, archive_root, day_str, *, profile=None) -> Path:
    try:
        canonical = date.fromisoformat(day_str).isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError("date 须为 YYYY-MM-DD") from exc
    if canonical != day_str:
        raise ValueError("date 须为 YYYY-MM-DD")
    root = Path(archive_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / day_str
    raw = source.read_requests()
    replay, counts, classes = _demand(raw, source.read_request_metadata() or {})
    with TemporaryDirectory(dir=root) as tmp:
        directory = Path(tmp) / "day"
        directory.mkdir()
        raw_path = directory / "raw_requests.jsonl"
        if isinstance(source, LocalFileTraceSource) and hasattr(source, "_raw_bytes"):
            raw_path.write_bytes(source._raw_bytes)
        else:
            write_rows(raw_path, (r.to_dict() for r in raw))
        write_rows(directory / "replay_requests.jsonl", (asdict(r) for r in replay))
        steps = source.read_iterations()
        if steps is not None:
            path = directory / "iterations.jsonl"
            write_rows(path, steps)
            list(iterations(path))
        gate = _thermal(source.read_gpu_samples(), profile, directory)
        duration = max((r.arrival_s for r in raw), default=0) - min((r.arrival_s for r in raw), default=0)
        hashes = [h for r in replay for h in r.block_hashes]
        manifest = dict(date=day_str, files_sha256={p.name: digest(p) for p in sorted(directory.iterdir())},
                        counts=counts, replay_count=len(replay), unattributed_dropped_count=counts["unattributed_dropped"],
                        survivorship_bias_warning=counts["unattributed_dropped"] > 0, duration_s=duration,
                        arrival_rps=len(raw) / duration if duration else None,
                        class_counts=dict(classes), replay_class_counts=dict(Counter(r.req_class for r in replay)),
                        prefix_block_reuse_rate=1 - len(set(hashes)) / len(hashes) if hashes else None,
                        iterations_count=len(steps or ()), thermal_gate=gate, dirty=gate["passed"] is False)
        for key in ("input_tokens", "output_tokens"):
            for pct in (50, 95):
                manifest[f"{key}_p{pct}"] = percentile([getattr(r, key) for r in replay], pct)
        json_file(directory / "manifest.json", manifest)
        try:
            directory.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            previous, _ = load_day_archive(target, allow_dirty=True)
            if previous != manifest:
                raise ValueError(f"date {day_str} 已归档且内容不同")
    return target


def load_day_archive(day_dir, *, allow_dirty=False) -> tuple[dict, list[RequestSpec]]:
    directory = Path(day_dir)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["date"] != directory.name:
        raise ValueError("manifest.date 与归档目录名不符")
    files = manifest["files_sha256"]
    required = {"raw_requests.jsonl", "replay_requests.jsonl"}
    allowed = required | {"iterations.jsonl", "gpu_samples.jsonl"}
    present = {p.name for p in directory.iterdir() if p.name != "manifest.json"}
    if not required <= set(files) <= allowed or present != set(files):
        raise ValueError("files_sha256 遗漏归档文件或含未知文件")
    for name, sha in files.items():
        path = directory / name
        if path.is_symlink() or digest(path) != sha:
            raise ValueError(f"files_sha256 校验失败：{name}")
    if type(manifest["dirty"]) is not bool or manifest["dirty"] != (manifest["thermal_gate"]["passed"] is False):
        raise ValueError("manifest.dirty 与 thermal_gate.passed 不一致")
    if manifest["dirty"] and not allow_dirty:
        raise ValueError("dirty 温频异常，拒绝回放")
    replay = []
    for row in objects(directory / "replay_requests.jsonl"):
        row["block_hashes"] = tuple(row.get("block_hashes", ()))
        replay.append(RequestSpec(**row))
    if len(replay) != manifest["replay_count"]:
        raise ValueError("manifest.replay_count 与回放数据行数不一致")
    return manifest, replay
