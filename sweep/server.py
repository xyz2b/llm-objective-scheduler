"""管理数据盘实验服务。只回收已确认属于本实验的进程。"""
import contextlib
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

if __package__:
    from .results import GPU_FIELDS, GPU_FIELDS_EXTENDED, json_file
else:
    from results import GPU_FIELDS, GPU_FIELDS_EXTENDED, json_file

LAB = Path(os.environ.get("LLM_LAB_DIR", os.environ.get("VLLM_LAB", "/opt/vllm-lab")))
PY = LAB / ".venv/bin/python"
VLLM = LAB / ".venv/bin/vllm"
MODELS = {"qwen3-32b": (LAB / "models/Qwen3-32B", "hermes"),
          "qwen3.5-4b": (LAB / "models/Qwen3.5-4B", "qwen3_coder")}
URL = "http://127.0.0.1:8000"
STATE = LAB / "sweep/service.json"


def command(model, params, *, model_cfg=None, port=8000):
    legacy = model_cfg is None
    if legacy:
        weights, parser = MODELS[model]
        model_cfg = dict(weights_path=str(weights), max_model_len=32768, tool_call_parser=parser,
                         reasoning_parser="qwen3", default_chat_template_kwargs={"enable_thinking": False})
    cmd = [str(VLLM), "serve", model_cfg["weights_path"], "--served-model-name", model,
           "--host", "127.0.0.1", "--port", str(port), "--max-model-len", str(model_cfg["max_model_len"])]
    if model_cfg.get("tool_call_parser"):
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", model_cfg["tool_call_parser"]])
    if model_cfg.get("reasoning_parser"):
        cmd.extend(["--reasoning-parser", model_cfg["reasoning_parser"]])
    if "default_chat_template_kwargs" in model_cfg:
        cmd.extend(["--default-chat-template-kwargs",
                    json.dumps(model_cfg["default_chat_template_kwargs"], separators=(",", ":"))])
    for key, value in sorted((model_cfg.get("extra_serve_args", {}) | params).items()):
        flag = key.replace("_", "-")
        if key == "tensor_parallel_size":
            if type(value) is not int or value < 1:
                raise ValueError("tensor_parallel_size 须为正整数")
            if value > 1:
                cmd.extend(["--tensor-parallel-size", str(value)])
        elif key == "enable_expert_parallel":
            if type(value) is not bool:
                raise ValueError("enable_expert_parallel 须为布尔值")
            if value:
                cmd.append("--enable-expert-parallel")
        elif legacy:
            cmd.extend(["--" + flag, str(value)])
        elif isinstance(value, bool):
            cmd.append(("--" if value else "--no-") + flag)
        else:
            cmd.extend(["--" + flag, json.dumps(value) if isinstance(value, (dict, list)) else str(value)])
    return cmd


def log_info(log):
    contents = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
    def last(pattern):
        matches = re.findall(pattern, contents)
        return matches[-1].replace(",", "") if matches else None
    tokens = last(r"GPU KV cache size:\s*([\d,]+) tokens")
    blocks = last(r"([\d,]+) KV cache blocks") or last(r"Extended KV cache to ([\d,]+) blocks")
    if not tokens or not blocks:
        raise ValueError("启动日志缺少 KV token 数或 block 数")
    return {"kv_tokens": int(tokens), "kv_blocks": int(blocks),
            "attention_backend": (last(r"Using AttentionBackendEnum\.([A-Z0-9_]+) backend\b")
                                  or last(r"Using ([A-Z0-9_]+) attention backend")),
            "effective_gpu_memory_utilization": last(r"Desired GPU memory utilization is \(([\d.]+),")}


def env():
    return dict(os.environ, HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(LAB / "cache/vllm"),
                TRITON_CACHE_DIR=str(LAB / "cache/triton"), XDG_CACHE_HOME=str(LAB / "cache"),
                FLASHINFER_WORKSPACE_BASE=str(LAB / "cache"), PATH=f"{LAB}/.venv/bin:" + os.environ["PATH"])


def defaults(model):
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext
    if vllm.__version__ != "0.34.0":
        raise RuntimeError("数据盘 vLLM 版本不符 " + vllm.__version__)
    cfg = EngineArgs(model=str(MODELS[model][0]), max_model_len=32768).create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER)
    sc, cc = cfg.scheduler_config, cfg.cache_config
    return dict(version=vllm.__version__, model=model, max_model_len=cfg.model_config.max_model_len,
                max_num_seqs=sc.max_num_seqs, max_num_batched_tokens=sc.max_num_batched_tokens,
                gpu_memory_utilization=cc.gpu_memory_utilization, kv_cache_dtype=cc.cache_dtype,
                enable_chunked_prefill=sc.enable_chunked_prefill, enable_prefix_caching=cc.enable_prefix_caching)


def start_tick(pid):
    try:
        # Linux /proc 的 comm 字段可以包含空格。
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def alive(state):
    pid = state["pid"]
    return state["start_tick"] is not None and start_tick(pid) == state["start_tick"] and os.getpgid(pid) == pid


def normalize_gpu_ids(gpu_ids, *, count=None):
    """保留物理卡号顺序，同时生成 CUDA 与 nvidia-smi 共用的列表。"""
    if gpu_ids is None:
        return (), None
    if isinstance(gpu_ids, str):
        parts = [part.strip() for part in gpu_ids.split(",")]
        if not all(re.fullmatch(r"[0-9]+", part) for part in parts):
            raise ValueError("gpu_ids 须为逗号分隔的非负整数")
        ids = tuple(str(int(part)) for part in parts)
    elif isinstance(gpu_ids, Sequence) and not isinstance(gpu_ids, (bytes, bytearray)):
        if not all(type(i) is int and i >= 0 for i in gpu_ids):
            raise ValueError("gpu_ids 须为非负整数序列")
        ids = tuple(map(str, gpu_ids))
    else:
        raise ValueError("gpu_ids 须为逗号分隔字符串或非负整数序列")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("gpu_ids 不能为空或含重复卡号")
    if count is not None and len(ids) != count:
        raise ValueError(f"gpu_ids 选中 {len(ids)} 张卡，预期 {count} 张")
    return ids, ",".join(ids)


def gpu_selector(gpu_ids):
    _, selected = normalize_gpu_ids(gpu_ids)
    return ["-i", selected] if selected is not None else []


def gpu_idle(timeout=90, *, count=1, gpu_ids=None):
    ids, selected = normalize_gpu_ids(gpu_ids)
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if ids:
        cmd.extend(["-i", selected])
        count = len(ids)
    end = time.monotonic() + timeout
    while True:
        lines = subprocess.check_output(cmd, text=True).splitlines()
        if len(lines) == count and all(int(line) < 1024 for line in lines):
            return
        if time.monotonic() > end:
            raise RuntimeError(f"设备数量不符或显存未释放（MiB）{lines}")
        time.sleep(1)


def health():
    try:
        with urlopen(URL + "/health", timeout=2) as r:
            return r.status == 200
    except (OSError, URLError):
        return False


def _within_selection(proc_dir, ids, recorded=None):
    if not ids:
        return True
    if recorded is None:
        # 旧服务没有记录卡号，只有进程显式绑定到所选卡时才可回收。
        try:
            environ = (proc_dir / "environ").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            return False
        prefix = b"CUDA_VISIBLE_DEVICES="
        recorded = next((v[len(prefix):].decode(errors="replace") for v in environ if v.startswith(prefix)), "")
    return set(recorded.split(",")).issubset(ids)


def stop(*, gpu_count=1, gpu_ids=None):
    ids, selected = normalize_gpu_ids(gpu_ids)
    if STATE.exists():
        state = json.loads(STATE.read_text())
        if alive(state):
            if not _within_selection(Path("/proc") / str(state["pid"]), ids, state.get("gpu_ids")):
                raise RuntimeError("现有服务的 GPU 绑定超出所选范围或无法确认，请核对服务状态")
            os.killpg(state["pid"], signal.SIGTERM)
            for _ in range(60):
                if not alive(state):
                    break
                time.sleep(1)
            if alive(state):
                os.killpg(state["pid"], signal.SIGKILL)
        STATE.unlink()
    # 阶段 0 serve.sh exec 的原始命令可精确识别；不按进程名批量终止。
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = proc.read_bytes().decode(errors="replace").rstrip("\0").split("\0")
            at = argv.index(str(VLLM))
            if (at in (0, 1) and argv[at+1:at+2] == ["serve"] and argv[at+2:at+3] in
                    [[str(p)] for p, _ in MODELS.values()] and "--host" in argv
                    and argv[argv.index("--host")+1] == "127.0.0.1" and _within_selection(proc.parent, ids)):
                os.kill(int(proc.parent.name), signal.SIGTERM)
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            continue
    gpu_idle(count=gpu_count, gpu_ids=selected)
    if health():
        raise RuntimeError("服务端口仍被占用，请核对进程身份")


def launch(model, params, folder, reuse=True, *, model_cfg=None, extra_env=None, startup_timeout=600,
           gpu_count=None, gpu_ids=None):
    ids, selected = normalize_gpu_ids(gpu_ids, count=gpu_count)
    if gpu_count is None:
        gpu_count = len(ids) or 1
    extra_env = dict(extra_env or {})
    if ids:
        if extra_env.get("CUDA_VISIBLE_DEVICES", selected) != selected:
            raise ValueError("CUDA_VISIBLE_DEVICES 与 gpu_ids 不符")
        extra_env["CUDA_VISIBLE_DEVICES"] = selected
    cmd = command(model, params, model_cfg=model_cfg)
    if reuse and STATE.exists():
        state = json.loads(STATE.read_text())
        old_log = Path(state["log"])
        if (state["cmd"] == cmd and state.get("gpu_ids") == selected and old_log.parent.parent == folder.parent
                and alive(state) and health() and old_log.is_file()):
            return state
    stop(gpu_count=gpu_count, gpu_ids=selected)
    log = folder / "startup.log"
    live = folder / "service.log"
    with live.open("w") as f:
        proc = subprocess.Popen(cmd, env=env() | extra_env, stdin=subprocess.DEVNULL, stdout=f,
                                stderr=subprocess.STDOUT, start_new_session=True)
    state = dict(cmd=cmd, pid=proc.pid, start_tick=start_tick(proc.pid), log=str(log))
    if ids:
        state["gpu_ids"] = selected
    json_file(STATE, state)
    json_file(folder / "command.json", cmd)
    end = time.monotonic() + startup_timeout
    while proc.poll() is None and time.monotonic() < end:
        if health():
            with urlopen(URL + "/v1/models", timeout=5) as r:
                if model not in [m["id"] for m in json.load(r)["data"]]:
                    raise RuntimeError("已监听服务的模型名不符")
            shutil.copyfile(live, log)
            return state
        time.sleep(2)
    raise RuntimeError(f"引擎启动失败或超时，退出码 {proc.poll()}，日志 {live}")


def gpu_sample_command(*, gpu_ids=None, extended=False):
    return ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS_EXTENDED if extended else GPU_FIELDS), "--format=csv,noheader,nounits",
            "-l", "1", *gpu_selector(gpu_ids)]


@contextlib.contextmanager
def gpu_samples(path, *, gpu_ids=None, extended=False):
    cmd = gpu_sample_command(gpu_ids=gpu_ids, extended=extended)
    with path.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=f)
        try:
            yield
            if proc.poll() is not None:
                raise RuntimeError(f"GPU 采样器提前退出 {proc.returncode}")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    # 在独立进程解析默认值，释放配置探测产生的 CUDA 上下文后再启动服务。
    model, output = sys.argv[1:]
    json_file(Path(output), defaults(model))

