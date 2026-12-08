"""冷却与逐场热降频检查。"""
import csv
import math
import statistics
import subprocess
import time

from cost_model.profile import GATE_DEFAULTS
from sweep import server
from sweep.results import GPU_FIELDS, GPU_FIELDS_EXTENDED, json_file


def cool(below_c=60, timeout=90, *, gpu_ids=None):
    cmd = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits",
           *server.gpu_selector(gpu_ids)]
    end = time.monotonic() + timeout
    while True:
        readings = subprocess.check_output(cmd, text=True)
        temp = max(map(int, readings.splitlines()))
        if temp < below_c:
            return temp
        if time.monotonic() >= end:
            raise RuntimeError(f"等待冷却超过 {timeout} 秒，当前 {temp}°C")
        time.sleep(1)


def gpu_readings(path):
    with path.open() as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) not in (len(GPU_FIELDS), len(GPU_FIELDS_EXTENDED)) or not row[0]:
                raise ValueError("GPU 采样字段缺失")
            util, memory, power, temp, sm = map(float, row[1:6])
            if not all(math.isfinite(v) and v >= 0 for v in (util, memory, power, temp, sm)) or util > 100:
                raise ValueError("GPU 采样数值无效")
            reason = int(row[6], 0) if len(row) == 7 else None
            if reason is not None and reason < 0:
                raise ValueError("降频位掩码无效")
            yield util, temp, sm, reason


def busy_samples(path):
    return ((temp, sm) for util, temp, sm, _ in gpu_readings(path) if util >= 80)


def thermal_gate(path, *, max_temp_c=85, min_sm_mhz=2100, max_low_clock_samples=3,
                 nominal_sm_mhz=None, max_power_cap_low_ratio=0.03, allow_idle=False):
    if (nominal_sm_mhz is not None and (type(nominal_sm_mhz) not in (float, int)
                                        or not math.isfinite(nominal_sm_mhz) or nominal_sm_mhz <= 0)
            or type(max_power_cap_low_ratio) not in (float, int) or not 0 <= max_power_cap_low_ratio <= 1):
        raise ValueError("标称频率须为有限正数，低频占比须在 [0,1] 内")
    readings = list(gpu_readings(path))
    busy = [(t, s, mask) for util, t, s, mask in readings if util >= 80]
    hw = sum(bool((mask or 0) & 0xc8) for _, _, _, mask in readings)
    if not busy:
        if allow_idle and readings:
            peak = max(t for _, t, _, _ in readings)
            return dict(passed=False if hw or peak >= max_temp_c else None, busy_samples=0,
                        max_temp_c=peak, hardware_slowdown_samples=hw)
        raise ValueError("缺少利用率达到 80% 的繁忙期采样")
    temp = max(t for t, _, _ in busy)
    masks = [mask for _, s, mask in busy if s < min_sm_mhz]
    low = len(masks)
    median = statistics.median(s for _, s, _ in busy)
    passed = low <= max_low_clock_samples
    extra = {}
    if nominal_sm_mhz is not None or any(mask is not None for _, _, _, mask in readings):
        temp = max(t for _, t, _, _ in readings)
        ratio = low / len(busy)
        power, unknown = masks.count(0x04), masks.count(None)
        extra = dict(power_cap_only_low_samples=power, unknown_reason_low_samples=unknown,
                     low_clock_ratio=ratio, hardware_slowdown_samples=hw)
        if nominal_sm_mhz is not None:
            passed = low == 0 or (median >= .95 * nominal_sm_mhz and ratio <= max_power_cap_low_ratio
                                  and power + unknown == low)
            extra.update(nominal_sm_mhz=nominal_sm_mhz, max_power_cap_low_ratio=max_power_cap_low_ratio)
    return dict(passed=temp < max_temp_c and not hw and passed, busy_samples=len(busy), max_temp_c=temp,
                median_sm_mhz=median, low_clock_samples=low, **extra,
                max_temp_c_limit=max_temp_c, min_sm_mhz_limit=min_sm_mhz, max_low_clock_samples=max_low_clock_samples)


class ThermalFailure(RuntimeError):
    """两次热降频的场次不能进入结论。"""


def measure(folder, run, *, thermal_cfg=None, gpu_ids=None):
    """保留两次原始数据，只交付通过门禁的场次。"""
    cfg = thermal_cfg or {}
    limits = {k: cfg[k] for k in (*GATE_DEFAULTS, "nominal_sm_mhz", "max_power_cap_low_ratio") if k in cfg}
    for attempt in (1, 2):
        dest = folder / f"attempt-{attempt}"
        dest.mkdir(parents=True)
        metrics = run(dest)
        audit = thermal_gate(dest / "gpu.csv", **limits)
        json_file(dest / "thermal.json", audit)
        if audit["passed"]:
            return dict(attempt=attempt, thermal=audit, metrics=metrics)
        if attempt == 1:
            cool(below_c=cfg.get("cool_below_c", 60), gpu_ids=gpu_ids)
    raise ThermalFailure(f"两次压测均触发热降频，排除测点 {folder}")
