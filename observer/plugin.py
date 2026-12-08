"""--scheduler-cls observer.plugin.ObserverScheduler，云端核实后接入单引擎。"""
import atexit
import os
import json
import re
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .recording import IterationRecorder, batch_fields


class ObserverScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.scheduler_config.async_scheduling:
            raise RuntimeError("ObserverScheduler 需要启用异步调度")
        self.trace = IterationRecorder(Path(os.environ["OBSERVER_ITERATIONS"]))
        self.pending_steps = {}
        self.labels = {}
        self.enqueued = {}
        self.lost_until = {}
        self.preemptions = []
        self.finished = 0
        atexit.register(self.trace.close)
        print("OBSERVER_CONFIG " + json.dumps(dict(async_scheduling=True,
              mro=[c.__name__ for c in type(self).__mro__], budget=self.scheduler_config.max_num_batched_tokens,
              max_seqs=self.scheduler_config.max_num_seqs)), flush=True)
        if os.environ.get("OBSERVER_CACHE_LAYOUT"):
            groups = []
            for group in self.kv_cache_config.kv_cache_groups:
                spec = group.kv_cache_spec
                groups.append(dict(layers=group.layer_names, spec=repr(spec), block_size=spec.block_size,
                                   page_bytes=spec.page_size_bytes,
                                   real_page_bytes=getattr(spec, "real_page_size_bytes", None)))
            print("OBSERVER_CACHE_LAYOUT " + json.dumps(dict(groups=groups,
                  blocks=self.kv_cache_config.num_blocks, coordinator=type(self.kv_cache_manager.coordinator).__name__,
                  tensor_bytes=sum(t.size for t in self.kv_cache_config.kv_cache_tensors))), flush=True)

    def add_request(self, request):
        req_id = request.request_id
        # 0.34.0 的单输入 Chat 路径加 chatcmpl-，InputProcessor 再追加八位随机十六进制。
        label = re.sub(r"-[0-9a-f]{8}$", "", req_id.removeprefix("chatcmpl-"))
        self.labels[req_id] = label
        self.enqueued[req_id] = time.time()
        return super().add_request(request)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        pool = self.kv_cache_manager.block_pool
        before = pool.get_num_free_blocks()
        lost = request.num_computed_tokens
        label = self.labels[request.request_id]
        self.lost_until[label] = max(lost, self.lost_until.get(label, 0))
        inflight = request.num_in_flight_tokens
        result = super()._preempt_request(request, timestamp, drop_stale_output)
        self.preemptions.append(dict(req_id=label, computed_tokens_lost=lost,
                                     ts_wall_s=time.time(), in_flight_tokens=inflight, free_blocks_before=before,
                                     freed_blocks=pool.get_num_free_blocks() - before))
        return result

    def _free_request(self, request, delay_free_blocks=False):
        result = super()._free_request(request, delay_free_blocks)
        label = self.labels.pop(request.request_id)
        self.enqueued.pop(request.request_id, None)
        self.lost_until.pop(label, None)
        self.finished += 1
        return result

    def capture_schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        # _update_after_schedule 刚好加上本步配额；前缀命中已在此之前写回 computed。
        scheduled = []
        for internal, count in output.num_scheduled_tokens.items():
            request = self.requests[internal]
            scheduled.append((self.labels[internal], request.num_computed_tokens - count,
                              request.num_prompt_tokens, count))
        fields = batch_fields(scheduled, self.lost_until)
        admitted = time.time()
        events = []
        resumed = []
        hits = 0
        for new in output.scheduled_new_reqs:
            queued = self.enqueued.pop(new.req_id, None)
            if queued is not None:
                hits += new.num_computed_tokens
                events.append(dict(req_id=self.labels[new.req_id], admitted_s=admitted, enqueued_s=queued))
            else:
                resumed.append(dict(req_id=self.labels[new.req_id], reused_tokens=new.num_computed_tokens))
        pool = self.kv_cache_manager.block_pool
        total = pool.num_gpu_blocks - 1
        used = total - pool.get_num_free_blocks()
        running, waiting = self.get_request_counts()
        fields.update(num_running_reqs=running, num_waiting_reqs=waiting, admissions=events,
                      schedule_decision_s=admitted, resumptions=resumed,
                      prefix_cached_tokens_admitted=hits, kv_blocks_total=total, kv_blocks_physical=total+1,
                      kv_blocks_used=used, kv_usage_perc=used/total, preempted_reqs=self.preemptions)
        self.preemptions = []
        return output, fields

    def schedule(self, *args, **kwargs):
        started = time.monotonic()
        output, fields = self.capture_schedule(*args, **kwargs)
        self.pending_steps[id(output)] = (fields, started, time.monotonic())
        return output

    def update_from_output(self, scheduler_output, *args, **kwargs):
        result = super().update_from_output(scheduler_output, *args, **kwargs)
        ended = time.monotonic()
        wall = time.time()
        fields, started, scheduled = self.pending_steps.pop(id(scheduler_output))
        fields["finished_reqs_count"] = self.finished
        self.finished = 0
        self.trace.complete(fields, started=started, scheduled=scheduled, ended=ended, wall=wall)
        if not self.requests:
            self.trace.stream.flush()
        return result

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            self.trace.close()
