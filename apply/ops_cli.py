"""Unified operator CLI (`llm-obj-ctl`) for fast Greenfield and Brownfield onboarding."""
import argparse
from dataclasses import asdict
from datetime import date
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from apply.epp_config import render_cluster_bundle
from control_loop.advisor import advise, write_advisory
from control_loop.applier import BundleExportApplier, approve_advisory, reject_advisory
from control_loop.archive import LocalFileTraceSource, archive_day
from control_loop.interfaces import ApplyReceipt, EngineParams, SCOPES
from control_loop.topology import DeployedTopology, FileBundleTopologyProvider, StaticTopologyProvider
from cost_model.profile import PROFILES, ROOT, load_profile, metadata as validate_meta
from cost_model.registry import LOOP_DIMENSIONS
from search.cli import inputs as load_workload_inputs
from search.cluster_grid import search as cluster_search
from search.grid import search as single_search
from search.parallel_grid import search as parallel_search, topology as parallel_topology
from spec import load as load_spec, parse as parse_spec
from sweep.results import json_file


def _find_epp_binary(explicit: Path | None = None) -> Path | None:
    candidates = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend([
        ROOT / "epp_plugins/bin/epp-objective",
        ROOT / "bin/epp-objective",
    ])
    on_path = shutil.which("epp-objective")
    if on_path:
        candidates.append(Path(on_path))
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def _discover_profiles() -> list[tuple[Path, object]]:
    found = []
    for path in sorted(PROFILES.rglob("env_*.json")):
        if ".cost-" in path.name:
            continue
        try:
            found.append((path, load_profile(path)))
        except Exception:
            continue
    return found


def _cmd_doctor(args) -> int:
    print("LLM Objective Scheduler · Environment Preflight Check")
    print("=" * 56)
    py_ok = sys.version_info >= (3, 12)
    print(f"[{'OK' if py_ok else 'FAIL'}] Python: {sys.version.split()[0]} (requires >= 3.12)")
    try:
        import numpy
        np_ok = True
        print(f"[OK]   NumPy: {numpy.__version__}")
    except ImportError:
        np_ok = False
        print("[FAIL] NumPy: not installed (run: pip install -e .)")

    for pkg, label in (("aiohttp", "aiohttp (bench / live warmup)"),
                       ("yaml", "PyYAML (optional YAML parser)"),
                       ("matplotlib", "matplotlib (optional plotting)")):
        if importlib.util.find_spec(pkg) is not None:
            print(f"[OK]   {label}: installed")
        else:
            print(f"[OPT]  {label}: not installed (install via: pip install -e '.[all]')")

    go_bin = shutil.which("go")
    print(f"[{'OK' if go_bin else 'OPT'}]  Go compiler: {go_bin or 'not found (needed to build epp-objective from source)'}")
    epp_bin = _find_epp_binary(args.epp_bin)
    print(f"[{'OK' if epp_bin else 'OPT'}]  epp-objective binary: {epp_bin or 'not built yet (run: ./scripts/install.sh)'}")
    for tool, role in (("envoy", "standalone gateway proxy"),
                       ("vllm", "GPU inference engine"),
                       ("nvidia-smi", "NVIDIA GPU host telemetry")):
        path = shutil.which(tool)
        print(f"[{'OK' if path else 'OPT'}]  {tool}: {path or f'not found ({role})'}")

    profiles = _discover_profiles()
    print(f"[{'OK' if profiles else 'FAIL'}] Calibrated profiles verified: {len(profiles)}")
    print("-" * 56)
    if py_ok and np_ok and profiles:
        print("Core control plane is READY. Run `llm-obj-ctl profiles` or `llm-obj-ctl init --help` next.")
        return 0
    print("Core preflight failed. Fix [FAIL] items above.")
    return 1


def _cmd_profiles(_args) -> int:
    profiles = _discover_profiles()
    print(f"{'PROFILE ID':<30} {'MODEL':<22} {'ARCH':<8} {'GPU':<16} {'TP':>2}  PATH")
    print("-" * 115)
    for path, prof in profiles:
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        tp = prof.baseline.get("tensor_parallel_size", 1)
        gpu = f"{prof.gpu['name_match']} x{prof.gpu['count']}"
        print(f"{prof.profile_id:<30} {prof.model['served_name']:<22} {prof.model['architecture']:<8} {gpu:<16} {tp:>2}  {rel}")
    return 0


def _build_objective(preset: str, model: str, replicas: int, trace_path: str | None) -> dict:
    if preset == "chat-smooth":
        return {
            "name": f"{model}_smooth_chat",
            "description": "Maximize throughput while keeping interactive chat ITL smooth.",
            "model": model,
            "workload": {"trace": trace_path} if trace_path else {"name": "mixed", "rate": 6.0, "count": 64},
            "primary": {"metric": "output_tokens_s", "direction": "maximize"},
            "default_safety_margin": 0.05,
            "constraints": [
                {"metric": "tbt_ms_p99", "op": "<=", "threshold": 150.0},
                {"metric": "ttft_ms_p99", "op": "<=", "threshold": 2000.0},
            ],
        }
    if preset == "batch-throughput":
        return {
            "name": f"{model}_high_throughput",
            "description": "Maximize token throughput under relaxed latency bounds.",
            "model": model,
            "workload": {"trace": trace_path} if trace_path else {"name": "mixed", "rate": 10.0, "count": 64},
            "primary": {"metric": "output_tokens_s", "direction": "maximize"},
            "default_safety_margin": 0.05,
            "constraints": [
                {"metric": "tbt_ms_p99", "op": "<=", "threshold": 500.0},
            ],
        }
    if preset in ("cluster-mixed-slo", "cluster-pd-auto"):
        mode = "auto" if preset == "cluster-pd-auto" else "aggregated"
        cluster = {
            "replicas": max(2, replicas),
            "mode": mode,
            "prefix_source": "approx_lru",
        }
        search_space = {
            "max_num_batched_tokens": [512, 2048],
            "max_num_seqs": [8, 16],
        }
        if mode == "auto":
            cluster["pd_decode_overhead_ms"] = 10.0
            search_space["pd_prompt_tokens_grid"] = [0, 512]
        return {
            "name": f"{model}_{preset.replace('-', '_')}",
            "description": "Protect chat TTFT/ITL and admission rate while maximizing batch goodput.",
            "model": model,
            "workload": {"trace": trace_path or str((ROOT / "spec/examples/cluster_mixed_slo.jsonl").resolve())},
            "primary": {"metric": "batch_goodput_rps", "direction": "maximize"},
            "classes": {
                "chat": {"priority": 10, "ttft_slo_ms": 1000, "tpot_slo_ms": 160, "sacrifice_order": 3},
                "agent": {"priority": 0, "ttft_slo_ms": 2500, "tpot_slo_ms": 250, "sacrifice_order": 2},
                "batch": {"priority": -10, "ttft_slo_ms": 4500, "tpot_slo_ms": 500, "sacrifice_order": 1},
            },
            "cluster": cluster,
            "constraints": [
                {"metric": "chat_ttft_ms_p99", "op": "<=", "threshold": 1000.0, "safety_margin": 0.1},
                {"metric": "chat_tbt_ms_p99", "op": "<=", "threshold": 180.0, "safety_margin": 0.1},
                {"metric": "chat_admit_rate", "op": ">=", "threshold": 0.99, "safety_margin": 0.005},
            ],
            "search_space": search_space,
        }
    raise ValueError(f"Unknown preset: {preset}")


def _cmd_init(args) -> int:
    work = Path(args.dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    profile_obj = None
    profile_rel = None
    if args.profile:
        profile_path = Path(args.profile)
        if not profile_path.is_absolute() and not profile_path.exists():
            profile_path = ROOT / args.profile
        profile_obj = load_profile(profile_path)
        resolved = profile_path.resolve()
        profile_rel = str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)
        model_name = profile_obj.model["served_name"]
    else:
        model_name = args.model_name

    preset = args.preset or ("cluster-mixed-slo" if args.replicas > 1 else "chat-smooth")
    trace_arg = str(Path(args.trace).resolve()) if args.trace else None
    objective_doc = _build_objective(preset, model_name, args.replicas, trace_arg)
    parse_spec(objective_doc)
    obj_path = work / "objective.json"

    if args.mode == "greenfield":
        created = [str(obj_path)]
        meta_path = None
        if profile_obj is None:
            meta_doc = {
                "version": 1,
                "profile_id": f"{model_name.replace('.', '_')}_{args.gpu_match.lower().replace(' ', '_')}_tp1",
                "model": {
                    "served_name": model_name,
                    "weights_path": args.weights,
                    "architecture": args.arch,
                    "max_model_len": args.max_model_len,
                },
                "gpu": {
                    "name_match": args.gpu_match,
                    "count": 1,
                    "cool_below_c": 60,
                    "max_temp_c": 85,
                    "min_sm_mhz": args.min_sm_mhz,
                    "max_low_clock_samples": 3,
                },
                "baseline": {
                    "max_num_batched_tokens": 8192,
                    "max_num_seqs": 1024,
                    "kv_cache_dtype": "auto",
                    "policy": "fcfs",
                },
            }
            if args.arch == "moe":
                meta_doc["model"].update(num_experts=args.num_experts, top_k=args.top_k)
            elif args.arch == "hybrid":
                meta_doc["model"]["hybrid_align_tokens"] = args.hybrid_align_tokens
            for key in ("num_hidden_layers", *LOOP_DIMENSIONS):
                if getattr(args, key) is not None:
                    meta_doc["model"][key] = getattr(args, key)
            validate_meta(meta_doc)
            meta_path = work / "meta.json"
            json_file(meta_path, meta_doc)
            created.append(str(meta_path))

        json_file(obj_path, objective_doc)
        print(f"[OK] Initialized GREENFIELD workspace at: {work}")
        for item in created:
            print(f"     - {item}")
        print("\nNext steps:")
        if meta_path is not None:
            print("  1. Calibrate on 1 GPU (preview first with --dry-run):")
            print(f"     python3 -m cost_model.calibrate_profile --run-cloud --meta {meta_path} "
                  f"--workdir {work / 'calib'} --out {work / 'env_profile.json'} --gpu-ids 0 --dry-run")
            prof_hint = str(work / "env_profile.json")
        else:
            prof_hint = profile_rel
        print("  2. Search optimal configs & generate launch scripts:")
        cmd = f"     llm-obj-ctl plan --objective {obj_path} --profile {prof_hint} --out {work / 'bundle'}"
        if args.replicas > 1:
            cmd += f" --replicas {args.replicas}"
        print(cmd)
        return 0

    # Brownfield mode
    deployment_mode = args.deployment_mode
    pre = args.prefill_replicas
    dec = args.decode_replicas
    if deployment_mode == "cluster_disaggregated":
        if pre is None or dec is None:
            pre = max(1, args.replicas // 2)
            dec = args.replicas - pre
    else:
        pre = dec = None

    top = DeployedTopology(
        topology_id=args.topology_id or f"prod-{model_name}-{args.replicas}gpu",
        mutable_scope=args.scope,
        profile_path=profile_rel,
        deployment_mode=deployment_mode,
        gpu_count=args.replicas,
        replicas=args.replicas,
        prefill_replicas=pre,
        decode_replicas=dec,
        current_engine=EngineParams(
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
            policy=args.policy,
            kv_cache_dtype="auto",
        ),
        current_epp={
            "w_prefix": 3.0,
            "w_queue": 2.0,
            "w_kv": 2.0,
            "max_concurrency": args.max_num_seqs,
        } if deployment_mode.startswith("cluster_") else None,
        metrics_scrape_interval_s=0.1,
        flow_control=True,
    )
    top_path = work / "topology.json"
    json_file(obj_path, objective_doc)
    json_file(top_path, top.to_dict())

    ctl_bin = Path(sys.executable).with_name("llm-obj-ctl")
    ctl_default = str(ctl_bin) if ctl_bin.exists() else "llm-obj-ctl"
    cron_script = work / "run_daily.sh"
    cron_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'DAY="${1:-$(date -u +%F)}"\n'
        'REQUESTS="${2:?Usage: ./run_daily.sh YYYY-MM-DD /path/to/requests.jsonl [metadata.jsonl] [gpu.csv]}"\n'
        'META="${3:-}"\n'
        'GPU="${4:-}"\n'
        f'CTL_BIN="${{LLM_OBJ_CTL:-{shlex.quote(ctl_default)}}}"\n'
        'if [[ ! -x "$CTL_BIN" ]]; then CTL_BIN="$(command -v llm-obj-ctl || true)"; fi\n'
        'if [[ -z "$CTL_BIN" ]]; then echo "[ERROR] llm-obj-ctl not found. Activate .venv or set LLM_OBJ_CTL." >&2; exit 1; fi\n'
        f'CMD=("$CTL_BIN" daily --topology {shlex.quote(str(top_path))} '
        f'--objective {shlex.quote(str(obj_path))} '
        f'--archive-root {shlex.quote(str(work / "archive"))} '
        f'--date "$DAY" --requests "$REQUESTS" '
        f'--out {shlex.quote(str(work / "advisories"))}/"$DAY")\n'
        '[[ -n "$META" ]] && CMD+=(--metadata "$META")\n'
        '[[ -n "$GPU" ]] && CMD+=(--gpu-csv "$GPU")\n'
        '"${CMD[@]}"\n',
        encoding="utf-8",
    )
    cron_script.chmod(0o755)

    print(f"[OK] Initialized BROWNFIELD workspace at: {work}")
    print(f"     - {top_path}  (mutable_scope={args.scope}, profile={'observing_only' if not profile_rel else profile_rel})")
    print(f"     - {obj_path}")
    print(f"     - {cron_script}")
    print("\nNext steps (zero traffic impact):")
    print(f"  1. Run shadow archiving & advisory on yesterday's logs:")
    print(f"     {cron_script} {date.today().isoformat()} /path/to/requests.jsonl")
    print(f"  2. Review {work / 'advisories'}/<DATE>/advisory.md, then approve when ready:")
    print(f"     llm-obj-ctl approve --advisory {work / 'advisories'}/<DATE>/advisory.json "
          f"--reviewer <your-name> --target-dir {work / 'deployed'}")
    return 0


def _write_ops_scripts(bundle_dir: Path, launch_plan: dict, *, epp_bin: Path | None,
                       envoy_config: Path, discovery_mode: str) -> list[Path]:
    ops_dir = bundle_dir / "ops"
    ops_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ops_dir / "logs"
    pid_dir = ops_dir / "pids"
    created = []

    # 1. start_vllm.sh
    replicas = launch_plan.get("replicas")
    has_sidecar = any("sidecar_cmd" in rep for rep in (replicas or ()))
    vllm_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'LOG_DIR={shlex.quote(str(log_dir))}',
        f'PID_DIR={shlex.quote(str(pid_dir))}',
        'WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-300}"',
        'SKIP_WAIT="${SKIP_WAIT:-0}"',
        'mkdir -p "$LOG_DIR" "$PID_DIR"',
        "",
        'VLLM_BIN="${VLLM_BIN:-$(command -v vllm || true)}"',
        'if [[ -z "$VLLM_BIN" && -x "/opt/vllm-lab/.venv/bin/vllm" ]]; then',
        '  VLLM_BIN="/opt/vllm-lab/.venv/bin/vllm"',
        "fi",
        'if [[ -z "$VLLM_BIN" || ! -x "$VLLM_BIN" ]]; then',
        '  echo "[ERROR] vllm binary not found. Set VLLM_BIN=/path/to/vllm or activate your vLLM environment." >&2',
        "  exit 1",
        "fi",
        "",
    ]
    if has_sidecar:
        vllm_lines.extend([
            'SIDECAR_BIN="${SIDECAR_BIN:-$(command -v pd-sidecar || true)}"',
            'if [[ -z "$SIDECAR_BIN" || ! -x "$SIDECAR_BIN" ]]; then',
            '  echo "[ERROR] pd-sidecar binary not found. Set SIDECAR_BIN=/path/to/pd-sidecar." >&2',
            "  exit 1",
            "fi",
            "",
        ])

    health_checks = []
    if replicas:
        for i, rep in enumerate(replicas):
            env_str = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in rep.get("env", {}).items())
            args_str = shlex.join(rep["cmd"][1:])
            role = rep.get("role", "aggregated")
            vllm_lines.append(f'echo "Starting vLLM replica {i} ({role}) on port {rep["port"]}..."')
            vllm_lines.append(f'({env_str} nohup "$VLLM_BIN" {args_str} </dev/null > "$LOG_DIR/vllm-{i}.log" 2>&1 & echo $! > "$PID_DIR/vllm-{i}.pid")')
            health_checks.append((f"vllm-{i}", int(rep["port"])))
            if "sidecar_cmd" in rep:
                sidecar_args = shlex.join(rep["sidecar_cmd"][1:])
                vllm_lines.append(f'echo "Starting pd-sidecar for replica {i}..."')
                vllm_lines.append(f'(nohup "$SIDECAR_BIN" {sidecar_args} </dev/null > "$LOG_DIR/sidecar-{i}.log" 2>&1 & echo $! > "$PID_DIR/sidecar-{i}.pid")')
            vllm_lines.append("")
    else:
        args_str = shlex.join(launch_plan["cmd"][1:])
        vllm_lines.append('echo "Starting single vLLM instance..."')
        vllm_lines.append(f'(nohup "$VLLM_BIN" {args_str} </dev/null > "$LOG_DIR/vllm-0.log" 2>&1 & echo $! > "$PID_DIR/vllm-0.pid")')
        health_checks.append(("vllm-0", 8000))

    vllm_lines.extend([
        'if [[ "$SKIP_WAIT" != "1" ]]; then',
        '  echo "Waiting for vLLM /health endpoints (timeout: ${WAIT_TIMEOUT_S}s)..."',
        "  deadline=$((SECONDS + WAIT_TIMEOUT_S))",
        "  for target in " + " ".join(f"{name}:{port}" for name, port in health_checks) + "; do",
        '    name="${target%%:*}"',
        '    port="${target##*:}"',
        '    pid=$(cat "$PID_DIR/${name}.pid")',
        '    while ! curl --noproxy "*" -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do',
        '      if ! kill -0 "$pid" 2>/dev/null; then',
        '        echo "[ERROR] ${name} exited unexpectedly. Last log lines:" >&2',
        '        tail -n 30 "$LOG_DIR/${name}.log" >&2 || true',
        "        exit 1",
        "      fi",
        '      if (( SECONDS >= deadline )); then',
        '        echo "[ERROR] Timed out waiting for ${name} on :${port}. Check $LOG_DIR/${name}.log" >&2',
        "        exit 1",
        "      fi",
        "      sleep 1",
        "    done",
        '    echo "[OK] ${name} healthy on :${port}"',
        "  done",
        "fi",
        'echo "All vLLM processes ready. Logs: $LOG_DIR"',
    ])
    start_vllm = ops_dir / "start_vllm.sh"
    start_vllm.write_text("\n".join(vllm_lines) + "\n", encoding="utf-8")
    start_vllm.chmod(0o755)
    created.append(start_vllm)

    # 2. start_gateway.sh (cluster / standalone file discovery)
    epp_yaml = bundle_dir / "epp_config.yaml"
    if epp_yaml.exists() and discovery_mode == "file":
        epp_exec = str(epp_bin) if epp_bin else str(ROOT / "epp_plugins/bin/epp-objective")
        gw_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'LOG_DIR={shlex.quote(str(log_dir))}',
            f'PID_DIR={shlex.quote(str(pid_dir))}',
            'WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-30}"',
            'mkdir -p "$LOG_DIR" "$PID_DIR"',
            f'EPP_BIN="${{EPP_BIN:-{epp_exec}}}"',
            'ENVOY_BIN="${ENVOY_BIN:-$(command -v envoy || true)}"',
            f'ENVOY_CFG="${{ENVOY_CFG:-{envoy_config}}}"',
            "",
            'if [[ ! -x "$EPP_BIN" ]]; then',
            '  echo "[ERROR] epp-objective binary not found at $EPP_BIN. Run ./scripts/install.sh or set EPP_BIN." >&2',
            "  exit 1",
            "fi",
            'if [[ -z "$ENVOY_BIN" || ! -x "$ENVOY_BIN" ]]; then',
            '  echo "[ERROR] envoy binary not found in PATH. Install Envoy or set ENVOY_BIN=/path/to/envoy." >&2',
            "  exit 1",
            "fi",
            'if [[ ! -f "$ENVOY_CFG" ]]; then',
            '  echo "[ERROR] Envoy config not found at $ENVOY_CFG" >&2',
            "  exit 1",
            "fi",
            "",
            f'"$EPP_BIN" --validate-config --config-file={shlex.quote(str(epp_yaml))} --tracing=false',
            f'(nohup "$EPP_BIN" \\',
            f'  --config-file={shlex.quote(str(epp_yaml))} \\',
            '  --watch-config-file \\',
            '  --grpc-port=9002 \\',
            '  --grpc-health-port=9003 \\',
            '  --health-checking \\',
            '  --refresh-metrics-interval=100ms \\',
            '  --secure-serving=false \\',
            '  </dev/null > "$LOG_DIR/epp.log" 2>&1 & echo $! > "$PID_DIR/epp.pid")',
            "",
            '(nohup "$ENVOY_BIN" -c "$ENVOY_CFG" </dev/null > "$LOG_DIR/envoy.log" 2>&1 & echo $! > "$PID_DIR/envoy.pid")',
            "",
            'python3 - "$PID_DIR" "$LOG_DIR" "$WAIT_TIMEOUT_S" <<\'PY\'',
            "import os, socket, sys, time",
            "from pathlib import Path",
            "pid_dir, log_dir, timeout = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])",
            "deadline = time.monotonic() + timeout",
            'for name, port in (("epp", 9003), ("envoy", 8080)):',
            '    pid = int((pid_dir / f"{name}.pid").read_text().strip())',
            "    while True:",
            "        try:",
            "            with socket.create_connection(('127.0.0.1', port), timeout=0.5):",
            "                break",
            "        except OSError:",
            "            try:",
            "                os.kill(pid, 0)",
            "            except OSError:",
            '                sys.exit(f"[ERROR] {name} exited unexpectedly. Check {log_dir}/{name}.log")',
            "            if time.monotonic() >= deadline:",
            '                sys.exit(f"[ERROR] Timed out waiting for {name} on :{port}. Check {log_dir}/{name}.log")',
            "            time.sleep(0.5)",
            '    print(f"[OK] {name} listening on :{port}")',
            "PY",
            'echo "Gateway ready: Envoy on :8080, epp-objective on gRPC :9002."',
        ]
        start_gw = ops_dir / "start_gateway.sh"
        start_gw.write_text("\n".join(gw_lines) + "\n", encoding="utf-8")
        start_gw.chmod(0o755)
        created.append(start_gw)

    # 3. warmup.sh
    model_name = launch_plan["model"]
    pre_count = sum(1 for r in (replicas or []) if r.get("role") == "prefill")
    dec_urls = [f"http://127.0.0.1:{r['port']}/metrics" for r in (replicas or []) if r.get("role") == "decode"]
    dec_count = len(dec_urls)
    gateway_url = "http://127.0.0.1:8080/v1/chat/completions" if epp_yaml.exists() else "http://127.0.0.1:8000/v1/chat/completions"
    if pre_count and dec_count:
        warmup_body = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'PY_BIN="${{PYTHON_BIN:-{shlex.quote(sys.executable)}}}"\n'
            '"$PY_BIN" - <<\'PY\'\n'
            "import asyncio\n"
            "from apply.deployer import warmup_cluster\n"
            f"receipt = asyncio.run(warmup_cluster(\n"
            f"    {gateway_url!r},\n"
            f"    model={model_name!r},\n"
            f"    prefill_replicas={pre_count},\n"
            f"    decode_replicas={dec_count},\n"
            f"    decoder_metrics_urls={dec_urls!r},\n"
            f"    out={str(ops_dir / 'warmup_receipt')!r},\n"
            "))\n"
            'print("Warmup OK:", receipt)\n'
            "PY\n"
        )
    else:
        warmup_body = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'curl --noproxy "*" -fsS {shlex.quote(gateway_url)} \\\n'
            '  -H "Content-Type: application/json" \\\n'
            '  -H "x-request-class: chat" \\\n'
            f"""  -d '{{"model":{json.dumps(model_name)},"messages":[{{"role":"user","content":"ping"}}],"max_tokens":8}}'\n"""
            'echo ""\n'
        )
    warmup = ops_dir / "warmup.sh"
    warmup.write_text(warmup_body, encoding="utf-8")
    warmup.chmod(0o755)
    created.append(warmup)

    # 4. stop_all.sh
    stop_all = ops_dir / "stop_all.sh"
    stop_all.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'PID_DIR={shlex.quote(str(pid_dir))}\n'
        'if [[ ! -d "$PID_DIR" ]]; then exit 0; fi\n'
        'for f in "$PID_DIR"/*.pid; do\n'
        '  [[ -f "$f" ]] || continue\n'
        '  pid=$(cat "$f")\n'
        '  name=$(basename "$f" .pid)\n'
        '  if kill -0 "$pid" 2>/dev/null; then\n'
        '    echo "Stopping ${name} (pid ${pid})..."\n'
        '    kill "$pid" 2>/dev/null || true\n'
        '    for _ in $(seq 1 20); do\n'
        '      kill -0 "$pid" 2>/dev/null || break\n'
        '      sleep 0.25\n'
        '    done\n'
        '    if kill -0 "$pid" 2>/dev/null; then\n'
        '      kill -9 "$pid" 2>/dev/null || true\n'
        '    fi\n'
        '  fi\n'
        '  rm -f "$f"\n'
        'done\n',
        encoding="utf-8",
    )
    stop_all.chmod(0o755)
    created.append(stop_all)

    # 5. Optional Kubernetes ConfigMap manifest if discovery_mode == k8s
    if epp_yaml.exists() and discovery_mode in ("k8s", "kubernetes"):
        k8s_dir = bundle_dir / "k8s"
        k8s_dir.mkdir(parents=True, exist_ok=True)
        indented = "\n".join("    " + line for line in epp_yaml.read_text(encoding="utf-8").splitlines())
        cm = k8s_dir / "epp-configmap.yaml"
        cm.write_text(
            "apiVersion: v1\n"
            "kind: ConfigMap\n"
            "metadata:\n"
            "  name: epp-objective-config\n"
            "data:\n"
            "  epp_config.yaml: |\n"
            f"{indented}\n",
            encoding="utf-8",
        )
        created.append(cm)

    return created


def _cmd_plan(args) -> int:
    spec = load_spec(args.objective)
    requests, source = load_workload_inputs(spec, Path(args.objective).parent, args.dataset)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    is_cluster = bool(spec.cluster) or args.replicas is not None
    if is_cluster:
        result = cluster_search(spec, requests, profile=args.profile, num_replicas=args.replicas, top_k=args.top_k)
    elif args.gpu_count is not None:
        from cost_model.profile import resolve_profile
        profiles = {(1, False): resolve_profile(spec.model, args.profile)}
        for extra in args.extra_profiles or []:
            env = resolve_profile(spec.model, extra)
            profiles[parallel_topology(env)] = env
        result = parallel_search(spec, requests, args.gpu_count, profiles,
                                 interconnect=args.interconnect, top_k=args.top_k)
    else:
        result = single_search(spec, requests, profile=args.profile, top_k=args.top_k)

    result.update(input=source, profile_sha256=result["profile"]["cost_model"]["sha256"])
    rec_path = out / "recommendation.json"
    json_file(rec_path, result)

    rec = result.get("recommended")
    if not rec:
        print(f"[WARN] No feasible configuration satisfied all strict SLOs. Diagnosis written to {rec_path}")
        for item in (result.get("diagnosis") or {}).get("extrema", []):
            print(f"       {item['metric']}: best={item['value']} (limit {item['op']} {item['limit']})")
        return 2

    print(f"[OK] Found feasible recommendation for '{spec.name}' ({result['strict_count']}/{len(result['candidates'])} passed):")
    print(f"     Engine : max_num_batched_tokens={rec['params']['max_num_batched_tokens']}, "
          f"max_num_seqs={rec['params']['max_num_seqs']}, policy={rec['params']['policy']}")
    if "scorer_profile" in rec:
        print(f"     EPP    : scorer={rec['scorer_profile']}, shed={rec['shed_profile']}")
    if "topology" in rec:
        topo = rec["topology"]
        label = f"{topo['prefill_replicas']}P{topo['decode_replicas']}D" if topo["mode"] == "disaggregated" else f"{result['num_replicas']}xAgg"
        print(f"     Layout : {label}")
    if result.get("primary_improvement_pct") is not None:
        print(f"     Gain   : {result['primary_improvement_pct']:+.2f}% on {spec.primary.metric} vs default baseline")

    from apply.deployer import plan as make_launch_plan
    if is_cluster:
        endpoints_path = str(out / "endpoints.yaml") if args.discovery_mode == "file" else "/etc/epp/endpoints.yaml"
        include_bands = args.priority_bands if args.priority_bands is not None else bool(spec.classes)
        render_cluster_bundle(
            result,
            out,
            discovery_mode=args.discovery_mode,
            endpoints_path=endpoints_path,
            include_priority_bands=include_bands,
        )
        launch_plan = json.loads((out / "vllm_launch_plan.json").read_text(encoding="utf-8"))
    else:
        launch_plan = make_launch_plan(result)
        json_file(out / "vllm_launch_plan.json", launch_plan)

    epp_bin = _find_epp_binary(args.epp_bin)
    epp_yaml = out / "epp_config.yaml"
    if epp_yaml.exists() and epp_bin is not None:
        validate_cmd = [str(epp_bin), "--validate-config", f"--config-file={epp_yaml}", "--tracing=false"]
        if args.discovery_mode in ("k8s", "kubernetes"):
            validate_cmd.append(f"--pool-name={args.pool_name or (spec.model + '-pool')}")
        proc = subprocess.run(validate_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[FAIL] epp-objective --validate-config failed:\n{proc.stderr or proc.stdout}", file=sys.stderr)
            return 1
        print(f"[OK] Validated {epp_yaml.name} with {epp_bin.name} --validate-config")
    elif epp_yaml.exists():
        print("[OPT] Skipped Go --validate-config (epp-objective binary not built yet; run ./scripts/install.sh)")

    scripts = _write_ops_scripts(
        out,
        launch_plan,
        epp_bin=epp_bin,
        envoy_config=Path(args.envoy_config).resolve(),
        discovery_mode=args.discovery_mode,
    )
    print(f"[OK] Bundle & runnable operator scripts written to: {out}")
    for script in scripts:
        print(f"     - {script}")
    return 0


def _cmd_daily(args) -> int:
    options = {"mutable_scope": args.scope} if args.scope else {}
    top = (FileBundleTopologyProvider(args.bundle, **options).snapshot()
           if args.bundle else StaticTopologyProvider(args.topology, **options).snapshot())
    spec = load_spec(args.objective)
    profiles = {g.profile_path for g in top.effective_groups()}
    prof_path = profiles.pop() if len(profiles) == 1 else None
    profile = load_profile(ROOT / prof_path) if prof_path and (ROOT / prof_path).is_file() else None
    source = LocalFileTraceSource(args.requests, metadata=args.metadata, iterations_path=args.iterations, gpu_csv=args.gpu_csv)
    day_dir = archive_day(source, args.archive_root, args.date, profile=profile)
    result = advise(spec, top, day_dir, min_gain_pct=args.min_gain_pct)
    advisory_json = write_advisory(result, args.out)
    print(f"[OK] Daily advisory generated: action={result['action']} risk={result['risk_tier']}")
    print(f"     Report: {advisory_json.with_suffix('.md')}")
    print(f"     JSON  : {advisory_json}")
    if result["action"] == "recommend_change":
        print(f"\nTo approve & export:\n  llm-obj-ctl approve --advisory {advisory_json} --reviewer <name> --target-dir <dir>")
    return 0


def _cmd_approve(args) -> int:
    result = approve_advisory(args.advisory, args.reviewer, note=args.note, target_dir=args.target_dir)
    receipt = result["receipt"]
    print(f"[OK] Approved by {args.reviewer}. Revision: {receipt['revision_id']}")
    print(f"     Target: {receipt['target_dir']}")
    print(f"     Files : {', '.join(sorted(receipt['files_sha256']))}")
    print(f"\nInstant rollback command:\n  llm-obj-ctl rollback --advisory {args.advisory}")
    return 0


def _cmd_reject(args) -> int:
    result = reject_advisory(args.advisory, args.reviewer, args.reason)
    print(f"[OK] Advisory marked {result['status']} by {args.reviewer}.")
    return 0


def _cmd_rollback(args) -> int:
    if args.advisory:
        doc = json.loads(Path(args.advisory).read_text(encoding="utf-8"))
        if "receipt" not in doc:
            raise ValueError("advisory.json does not contain an applied receipt to roll back")
        receipt = ApplyReceipt.from_dict(doc["receipt"])
    else:
        receipt = ApplyReceipt.from_dict(json.loads(Path(args.receipt).read_text(encoding="utf-8")))
    restored = BundleExportApplier(receipt.target_dir).rollback(receipt)
    print(f"[OK] Rolled back revision {receipt.revision_id} -> restored revision {restored.revision_id}")
    print(f"     Target: {restored.target_dir}")
    return 0


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="llm-obj-ctl",
        description="Unified operator CLI for LLM Objective Scheduler (Greenfield & Brownfield).",
    )
    subs = parser.add_subparsers(dest="command", required=True)

    p_doc = subs.add_parser("doctor", help="Check Python, Go, epp-objective, Envoy, vLLM, and calibrated profiles")
    p_doc.add_argument("--epp-bin", type=Path, help="Explicit path to epp-objective binary")

    subs.add_parser("profiles", help="List all built-in calibrated GPU/model EnvironmentProfiles")

    p_init = subs.add_parser("init", help="Scaffold a ready-to-run Greenfield or Brownfield workspace")
    p_init.add_argument("--mode", choices=("greenfield", "brownfield"), required=True)
    p_init.add_argument("--dir", type=Path, required=True, help="Workspace output directory")
    p_init.add_argument("--profile", type=str, help="Built-in or custom EnvironmentProfile JSON path")
    p_init.add_argument("--preset", choices=("chat-smooth", "batch-throughput", "cluster-mixed-slo", "cluster-pd-auto"))
    p_init.add_argument("--replicas", type=int, default=4, help="Number of replicas (default: 4)")
    p_init.add_argument("--trace", type=Path, help="Optional custom trace JSONL path")
    # Greenfield custom calibration metadata args
    p_init.add_argument("--model-name", default="qwen3-32b", help="Served model name when --profile is omitted")
    p_init.add_argument("--weights", default="Qwen/Qwen3-32B", help="HuggingFace repo ID or local path")
    p_init.add_argument("--arch", choices=("dense", "hybrid", "moe"), default="dense")
    p_init.add_argument("--max-model-len", type=int, default=32768)
    p_init.add_argument("--gpu-match", default="A800", help="GPU substring for nvidia-smi matching")
    p_init.add_argument("--min-sm-mhz", type=float, default=1250.0)
    p_init.add_argument("--num-experts", type=int, default=128)
    p_init.add_argument("--top-k", type=int, default=8)
    p_init.add_argument("--hybrid-align-tokens", type=int, default=576)
    p_init.add_argument("--num-hidden-layers", type=int, help="Total physical layers (required with --num-recurrent-layers)")
    p_init.add_argument("--num-loop-steps", type=int, help="Static executions of the recurrent block")
    p_init.add_argument("--num-recurrent-layers", type=int, help="Physical layers inside the recurrent block")
    p_init.add_argument("--kv-loop-multiplier", type=int, help="KV copies retained per recurrent layer")
    # Brownfield topology args
    p_init.add_argument("--topology-id", help="Deployment identifier for Brownfield mode")
    p_init.add_argument("--scope", choices=SCOPES, default="epp_routing_only", help="Initial mutable_scope (default: epp_routing_only)")
    p_init.add_argument("--deployment-mode", choices=("single", "cluster_aggregated", "cluster_disaggregated"), default="cluster_aggregated")
    p_init.add_argument("--prefill-replicas", type=int)
    p_init.add_argument("--decode-replicas", type=int)
    p_init.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p_init.add_argument("--max-num-seqs", type=int, default=256)
    p_init.add_argument("--policy", choices=("fcfs", "priority"), default="fcfs")

    p_plan = subs.add_parser("plan", help="Search optimal parameters, validate EPP YAML, and generate startup scripts")
    p_plan.add_argument("--objective", type=Path, required=True)
    p_plan.add_argument("--profile", type=Path)
    p_plan.add_argument("--out", type=Path, required=True, help="Output bundle directory")
    p_plan.add_argument("--replicas", type=int, help="Override cluster replica count")
    p_plan.add_argument("--dataset", type=Path, help="Optional dataset JSONL (when objective uses named workload)")
    p_plan.add_argument("--gpu-count", type=int, help="Enable TP/DP/EP parallel search")
    p_plan.add_argument("--interconnect", default="nvlink")
    p_plan.add_argument("--extra-profiles", type=Path, nargs="+")
    p_plan.add_argument("--discovery-mode", choices=("file", "k8s"), default="file")
    p_plan.add_argument("--pool-name", help="Kubernetes InferencePool name used for --validate-config in k8s mode")
    p_plan.add_argument("--priority-bands", action=argparse.BooleanOptionalAction, default=None)
    p_plan.add_argument("--epp-bin", type=Path)
    p_plan.add_argument("--envoy-config", type=Path, default=ROOT / "deploy/standalone/envoy_epp.yaml")
    p_plan.add_argument("--top-k", type=int, default=3)

    p_daily = subs.add_parser("daily", help="Archive daily traffic and generate an approval-gated advisory")
    grp = p_daily.add_mutually_exclusive_group(required=True)
    grp.add_argument("--topology", type=Path)
    grp.add_argument("--bundle", type=Path)
    p_daily.add_argument("--objective", type=Path, required=True)
    p_daily.add_argument("--requests", type=Path, required=True)
    p_daily.add_argument("--metadata", type=Path)
    p_daily.add_argument("--iterations", type=Path)
    p_daily.add_argument("--gpu-csv", type=Path)
    p_daily.add_argument("--archive-root", type=Path, required=True)
    p_daily.add_argument("--date", required=True)
    p_daily.add_argument("--scope", choices=SCOPES)
    p_daily.add_argument("--min-gain-pct", type=float, default=3.0)
    p_daily.add_argument("--out", type=Path, required=True)

    p_app = subs.add_parser("approve", help="Approve a pending advisory and atomically export versioned configs")
    p_app.add_argument("--advisory", type=Path, required=True)
    p_app.add_argument("--reviewer", required=True)
    p_app.add_argument("--target-dir", type=Path, required=True)
    p_app.add_argument("--note", default="")

    p_rej = subs.add_parser("reject", help="Reject a pending advisory with an audit reason")
    p_rej.add_argument("--advisory", type=Path, required=True)
    p_rej.add_argument("--reviewer", required=True)
    p_rej.add_argument("--reason", required=True)

    p_rb = subs.add_parser("rollback", help="Roll back the latest applied revision using an advisory or receipt JSON")
    rb_grp = p_rb.add_mutually_exclusive_group(required=True)
    rb_grp.add_argument("--advisory", type=Path)
    rb_grp.add_argument("--receipt", type=Path)

    args = parser.parse_args(argv)
    handlers = {
        "doctor": _cmd_doctor,
        "profiles": _cmd_profiles,
        "init": _cmd_init,
        "plan": _cmd_plan,
        "daily": _cmd_daily,
        "approve": _cmd_approve,
        "reject": _cmd_reject,
        "rollback": _cmd_rollback,
    }
    try:
        rc = handlers[args.command](args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"[ERROR] {exc}\n")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
