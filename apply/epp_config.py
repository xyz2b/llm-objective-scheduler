"""将集群推荐渲染为 llm-d.ai/v1 配置和逐副本启动参数。"""
import ipaddress
import json
import re
from pathlib import Path

from simulator import EPPConfig
from sweep.results import json_file
from .deployer import plan


def scalar(value):
    # 普通标识符保持可读，端口、保留字及任意用户字符串用 JSON 转义（YAML 流式标量）。
    if (isinstance(value, str) and re.fullmatch(r"[A-Za-z_/][a-zA-Z0-9._/-]*", value)
            and value.lower() not in {"true", "false", "on", "off", "yes", "no", "y", "n", "null"}):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def yaml_lines(obj, indent=0):
    prefix = " " * indent
    for key, value in obj.items():
        label = prefix + scalar(key) + ":"
        if isinstance(value, dict) and value:
            yield label
            yield from yaml_lines(value, indent + 2)
        elif isinstance(value, list) and value:
            yield label
            for item in value:
                if isinstance(item, dict):
                    first, *rest = yaml_lines(item, indent + 4)
                    yield prefix + "  - " + first.lstrip()
                    yield from rest
                else:
                    yield prefix + "  - " + scalar(item)
        else:
            yield label + " " + scalar(value)


def render_epp_config(recommendation, *, discovery_mode="file", endpoints_path="/etc/epp/endpoints.yaml",
                      include_custom_plugins=True, include_priority_bands: bool = False,
                      fault_replica=None, pin_fault=False, protect_up_to=None):
    if discovery_mode not in ("file", "kubernetes", "k8s"):
        raise ValueError("discovery_mode 需要 file 或 kubernetes")
    row = recommendation.get("recommended")
    if not row:
        raise ValueError("缺少可行的集群推荐")
    cfg = EPPConfig.from_dict(row["epp"])
    plugins, scheduling = [], []
    def plugin(name, params=None):
        entry = dict(name=name, type=name)
        if params:
            entry["parameters"] = params
        plugins.append(entry)
    data = {}
    prefix_params = {}
    size = row["hardware"]["block_size"]
    selective = cfg.mode == "disaggregated" and cfg.pd_prompt_tokens > 0
    if cfg.prefix_source == "approx_lru" or selective:
        model = recommendation["profile"]["model"]
        approx = dict(autoTune=False, blockSizeTokens=size, lruCapacityPerServer=cfg.lru_capacity_per_server,
                      maxPrefixTokensToMatch=model["max_model_len"])
        if selective and model.get("architecture") == "hybrid":
            approx["excludeDecodeWhenDisaggregated"] = True
        plugin("approx-prefix-cache-producer", approx)
    if cfg.prefix_source == "exact_kv":
        model = recommendation["objective"]["model"]
        plugin("token-producer", dict(modelName=model, vllm=dict(url="http://127.0.0.1:8000")))
        plugin("precise-prefix-cache-producer", dict(tokenProcessorConfig=dict(blockSizeTokens=size)))
        plugin("endpoint-notification-source")
        data["sources"] = [dict(pluginRef="endpoint-notification-source",
                                extractors=[dict(pluginRef="precise-prefix-cache-producer")])]
        prefix_params["prefixMatchInfoProducerName"] = "precise-prefix-cache-producer"
    if cfg.match_length_weight:
        prefix_params.update(matchLengthWeight=cfg.match_length_weight, matchLengthScaleTokens=cfg.match_length_scale_tokens)
    for name, weight, params in (("queue-scorer", cfg.w_queue, {}), ("kv-cache-utilization-scorer", cfg.w_kv, {}),
                                 ("prefix-cache-scorer", cfg.w_prefix, prefix_params),
                                 ("running-requests-size-scorer", cfg.w_running, {})):
        if weight or name != "running-requests-size-scorer":
            plugin(name, params)
        if weight:
            scheduling.append(dict(pluginRef=name, weight=weight))
    if fault_replica is not None:
        plugin("label-selector-filter", dict(matchLabels={"stage8c-replica": str(fault_replica)}))
    if pin_fault:
        if fault_replica is None:
            raise ValueError("故障路由需要指定副本")
        scheduling.insert(0, dict(pluginRef="label-selector-filter"))
    plugin("max-score-picker")
    scheduling.append(dict(pluginRef="max-score-picker"))
    plugin("concurrency-detector", dict(maxConcurrency=cfg.max_concurrency, concurrencyMode="requests"))
    if cfg.metrics_scrape_interval_s:
        plugin("metrics-data-source", dict(interval=f"{cfg.metrics_scrape_interval_s:.9f}s"))
        plugin("core-metrics-extractor")
        data.setdefault("sources", []).append(dict(pluginRef="metrics-data-source",
                                                   extractors=[dict(pluginRef="core-metrics-extractor")]))
    if discovery_mode == "file":
        plugin("file-discovery", dict(path=str(endpoints_path), watchFile=True))
        data["discovery"] = dict(endpoints=dict(pluginRef="file-discovery"))
    if include_custom_plugins and cfg.class_priorities:
        plugin("objective-classifier", dict(classHeader="x-request-class", defaultClass=cfg.default_class,
                                           classPriorities=cfg.class_priorities,
                                           tokenThresholds=dict(shortMaxInputTokens=cfg.short_max_input_tokens,
                                                                longMinInputTokens=cfg.long_min_input_tokens)))
    if include_custom_plugins and cfg.shed_enabled:
        rules = []
        classes = recommendation["objective"].get("classes", {})
        for r in sorted(cfg.shed_rules, key=lambda r: classes.get(r.req_class, {}).get("sacrifice_order", float("inf"))):
            rule = {"class": r.req_class, "maxPriority": r.max_priority}
            rules.append(rule | {k: v for k, v in (("kvUsageThreshold", r.kv_usage_threshold),
                                  ("waitingQueueThreshold", r.waiting_queue_threshold),
                                  ("concurrencySaturationThreshold", r.concurrency_saturation_threshold)) if v is not None})
        admission = dict(saturationDetectorRef="concurrency-detector", rules=rules)
        if protect_up_to is not None:
            if type(protect_up_to) is not int or protect_up_to < 1:
                raise ValueError("保护档副本上限须为正整数")
            admission["maxEndpoints"] = protect_up_to
        plugin("objective-slo-admitter", admission)
    doc = dict(apiVersion="llm-d.ai/v1", kind="EndpointPickerConfig", featureGates=["flowControl"],
               requestHandler=dict(propagatePriority=row["params"]["policy"] == "priority"), plugins=plugins,
               schedulingProfiles=[dict(name="default", plugins=scheduling)],
               flowControl=dict(saturationDetector=dict(pluginRef="concurrency-detector")))
    if include_priority_bands and cfg.class_priorities:
        priorities = sorted(set(cfg.class_priorities.values()), reverse=True)
        doc["flowControl"]["priorityBands"] = [dict(priority=p) for p in priorities]
    if cfg.mode == "disaggregated":
        cfg.validate_replicas(recommendation["num_replicas"])
        decider = "prefix-based-pd-decider" if selective else "always-disagg-pd-decider"
        plugin(decider, dict(promptTokens=cfg.pd_prompt_tokens, nonCachedTokens=cfg.non_cached_tokens,
                             prefixMatchInfoProducerName="approx-prefix-cache-producer") if selective else None)
        plugin("disagg-profile-handler", dict(deciders=dict(prefill=decider)))
        doc["schedulingProfiles"] = []
        for role in ("prefill", "decode"):
            plugin(role + "-filter")
            doc["schedulingProfiles"].append(dict(name=role, plugins=[dict(pluginRef=role + "-filter"), *scheduling]))
    if data:
        doc["dataLayer"] = data
    return "\n".join(yaml_lines(doc)) + "\n"


def render_endpoints_yaml(replicas, *, host="127.0.0.1", namespace="default", kv_events=False, prefill_replicas=None, label_replicas=False):
    if type(replicas) is not int or not 1 <= replicas <= (65536 - 8000) // (4 if prefill_replicas is not None else 2 if kv_events else 1):
        raise ValueError("副本数超出可用端口范围")
    address = str(ipaddress.IPv4Address(host))
    rows = [dict(name=f"vllm-{i}", namespace=namespace, address=address, port=str(8000+i),
                 labels={"llm-d.ai/engine-type": "vllm"}) for i in range(replicas)]
    if label_replicas:
        for i, row in enumerate(rows):
            row["labels"]["stage8c-replica"] = str(i)
    if prefill_replicas is not None:
        if type(prefill_replicas) is not int or not 0 < prefill_replicas < replicas:
            raise ValueError("P/D 两侧均须有端点")
        for i, row in enumerate(rows):
            row["labels"]["llm-d.ai/role"] = "prefill" if i < prefill_replicas else "decode"
            if i >= prefill_replicas:
                row["port"] = str(8000 + i + 2 * replicas)
    if kv_events:
        for i, row in enumerate(rows):
            row["zmqPort"] = 8000 + replicas + i
    return "\n".join(yaml_lines(dict(endpoints=rows))) + "\n"


def render_cluster_bundle(recommendation, out_dir, *, discovery_mode="file", label_replicas=False, **epp_options):
    deployment = plan(recommendation)
    config = render_epp_config(recommendation, discovery_mode=discovery_mode, **epp_options)
    exact = recommendation["recommended"]["epp"]["prefix_source"] == "exact_kv"
    cfg = EPPConfig.from_dict(recommendation["recommended"]["epp"])
    pre = cfg.prefill_replicas if cfg.mode == "disaggregated" else None
    endpoints = render_endpoints_yaml(recommendation["num_replicas"], kv_events=exact,
                                      prefill_replicas=pre, label_replicas=label_replicas) if discovery_mode == "file" else None
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "epp_config.yaml").write_text(config, encoding="utf-8")
    if endpoints is not None:
        (directory / "endpoints.yaml").write_text(endpoints, encoding="utf-8")
    json_file(directory / "vllm_launch_plan.json", deployment)
