"""迭代 trace v1。写入缓冲 JSONL，读取时逐行检查字段、守恒关系和顺序。"""
import json
import math


def objects(path):
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("每行须为对象")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            yield obj


def write_row(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def natural(value):
    return type(value) is int and value >= 0


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_step(row):
    if row.get("schema_version", 1) != 1:
        raise ValueError("不支持的 trace 版本")
    counts = ("step_id num_running_reqs num_waiting_reqs num_scheduled_reqs num_prefill_reqs "
              "num_decode_reqs num_prefill_tokens num_decode_tokens num_scheduled_tokens "
              "kv_tokens_sum kv_tokens_max kv_blocks_used kv_blocks_total "
              "prefix_cached_tokens_admitted finished_reqs_count").split()
    for key in counts:
        if not natural(row.get(key)):
            raise ValueError(f"{key} 应为非负整数")
    for key in ("ts_wall_s", "ts_mono_s", "schedule_ms", "step_duration_ms", "kv_usage_perc"):
        if not finite(row.get(key)) or row[key] < 0:
            raise ValueError(f"{key} 缺失或无效")
    if row["ts_wall_s"] <= 0:
        raise ValueError("ts_wall_s 必须使用 Unix epoch")
    for suffix in ("tokens", "reqs"):
        if row[f"num_scheduled_{suffix}"] != row[f"num_prefill_{suffix}"] + row[f"num_decode_{suffix}"]:
            raise ValueError(f"{suffix} 分类之和不等于总数")
    n = row["num_scheduled_reqs"]
    if not (n <= row["num_scheduled_tokens"] <= row["kv_tokens_sum"] and
            row["kv_tokens_max"] <= row["kv_tokens_sum"] <= n * row["kv_tokens_max"]):
        raise ValueError("batch 请求数、token 数或 KV 上下文不一致")
    total, used = row["kv_blocks_total"], row["kv_blocks_used"]
    if not total or used > total or not math.isclose(row["kv_usage_perc"], used / total, abs_tol=1e-6):
        raise ValueError("KV 占用率与块数不符（占用率取 0 到 1）")
    events = row.get("preempted_reqs")
    if not isinstance(events, list):
        raise ValueError("preempted_reqs 须为列表")
    for event in events:
        if (not isinstance(event, dict) or not isinstance(event.get("req_id"), str) or not event["req_id"]
                or not all(natural(event.get(k)) for k in ("computed_tokens_lost", "freed_blocks"))):
            raise ValueError("抢占事件缺少请求 ID、丢失 token 或释放块数")
    if "recomputed_tokens" in row and not (natural(row["recomputed_tokens"])
                                            and row["recomputed_tokens"] <= row["num_scheduled_tokens"]):
        raise ValueError("重算 token 超出本轮调度量")
    if "decode_req_ids" in row:
        ids = row["decode_req_ids"]
        if (not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids)
                or len(set(ids)) != len(ids) or len(ids) != row["num_decode_reqs"]):
            raise ValueError("decode_req_ids 与 decode 请求数不符")
    if "admissions" in row and not isinstance(row["admissions"], list):
        raise ValueError("admissions 须为列表")
    for event in row.get("admissions", []):
        if (not isinstance(event, dict) or not isinstance(event.get("req_id"), str) or not event["req_id"]
                or not finite(event.get("admitted_s")) or not 0 < event["admitted_s"] <= row["ts_wall_s"]):
            raise ValueError("首次准入事件无效")
        if "enqueued_s" in event and not (finite(event["enqueued_s"]) and
                                          0 < event["enqueued_s"] <= event["admitted_s"]):
            raise ValueError("入队时间无效")
    return row


def iterations(path):
    previous = None
    for line_no, row in enumerate(objects(path), 1):
        try:
            validate_step(row)
            if previous and (row["step_id"] != previous["step_id"] + 1 or any(
                    row[k] < previous[k] for k in ("ts_mono_s", "ts_wall_s"))):
                raise ValueError("迭代步号不连续或时钟倒退")
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        yield row
        previous = row
