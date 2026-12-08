"""纯 Python 采集核心。引擎适配层负责提供调度前快照与同一输出的完成回调。"""
from .schema import validate_step, write_row


def batch_fields(scheduled, lost_until):
    """输入元组为 (请求 ID, 调度前有效上下文含缓存命中, prompt 长度, 本轮 token 数)。"""
    prefill_count = prefill_tokens = token_count = context_sum = context_max = repeated = 0
    decode_ids, chunks = [], []
    for req_id, computed, prompt, count in scheduled:
        if min(computed, prompt) < 0 or count <= 0:
            raise ValueError("无效的请求快照")
        if computed < prompt:
            prefill_count += 1
            chunks.append(dict(req_id=req_id, start=computed, tokens=min(count, prompt - computed)))
        else:
            decode_ids.append(req_id)
        prefill_tokens += min(count, max(0, prompt - computed))
        token_count += count
        context = computed + count
        context_sum += context
        context_max = max(context_max, context)
        repeated += min(count, max(0, lost_until.get(req_id, 0) - computed))
    return dict(num_scheduled_reqs=prefill_count + len(decode_ids), num_prefill_reqs=prefill_count,
                num_decode_reqs=len(decode_ids), num_scheduled_tokens=token_count,
                num_prefill_tokens=prefill_tokens, num_decode_tokens=token_count - prefill_tokens,
                kv_tokens_sum=context_sum, kv_tokens_max=context_max, recomputed_tokens=repeated,
                decode_req_ids=decode_ids, prefill_chunks=chunks)


class IterationRecorder:
    def __init__(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.stream = path.open("x", buffering=256 * 1024, encoding="utf-8")
        self.last_end = None
        self.next_step = 0

    def complete(self, fields, *, started, scheduled, ended, wall):
        if not started <= scheduled <= ended or (self.last_end is not None and ended < self.last_end):
            raise ValueError("迭代时钟顺序错误")
        # 异步流水线中只取相邻完成间隔，单个请求到来前的空闲时间不计入。
        begin = started if self.last_end is None else max(self.last_end, started)
        row = dict(fields, schema_version=1, step_id=self.next_step, ts_wall_s=wall, ts_mono_s=ended,
                   schedule_ms=(scheduled - started) * 1000, step_duration_ms=(ended - begin) * 1000)
        write_row(self.stream, validate_step(row))
        if self.next_step % 128 == 127:
            self.stream.flush()
        self.last_end = ended
        self.next_step += 1

    def close(self):
        self.stream.close()
