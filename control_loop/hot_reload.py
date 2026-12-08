"""受限的 EPP 文件发布，以及可逐行验真的本地审计。"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from apply.epp_config import yaml_lines
from .applier import BundleExportApplier, _read, _verify, locked
from .interfaces import AdvisoryNotice, ApplyPlan, ApplyReceipt, SwitchAuditEvent
from .topology import _rendered_yaml


def _canonical(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"无效或重复字段 {key!r}")
        result[key] = value
    return result


def _config(raw):
    """拒绝重复键，避免 Python 与 Go 将同一文件解释为不同配置。"""
    if len(raw) > 1 << 20:
        raise ValueError("EPP 配置超过 FileWatcher 的 1 MiB 上限")
    source = raw.decode()
    if source.lstrip().startswith("{"):
        doc = json.loads(source, object_pairs_hook=_unique)
    else:
        try:
            import yaml
        except ImportError:
            doc = _rendered_yaml(source)
            lines = [line.rstrip() for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#")]
            if lines != list(yaml_lines(doc)):
                raise ValueError("精简 YAML 读取器仅接受项目渲染格式或 JSON，拒绝含歧义的标量")
        else:
            class StrictLoader(yaml.SafeLoader):
                def construct_mapping(self, node, deep=False):
                    return _unique(self.construct_pairs(node, deep=deep))
            try:
                doc = yaml.load(source, Loader=StrictLoader)
            except yaml.YAMLError as exc:
                raise ValueError("EPP YAML 无效") from exc
    if not isinstance(doc, dict):
        raise ValueError("EPP YAML 须为映射")
    profiles = doc.pop("schedulingProfiles", None)
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("缺少 schedulingProfiles")
    names = set()
    registered = set()
    plugins = doc.get("plugins", [])
    if not isinstance(plugins, list):
        raise ValueError("plugins 须为列表")
    for plugin in plugins:
        key = plugin.get("name", plugin.get("type")) if isinstance(plugin, dict) else None
        if not isinstance(key, str) or not key or key in registered:
            raise ValueError("插件名称无效或重复")
        registered.add(key)
    for profile in profiles:
        if not isinstance(profile, dict) or set(profile) != {"name", "plugins"}:
            raise ValueError("profile 字段无效")
        name, refs = profile["name"], profile["plugins"]
        if not isinstance(name, str) or not name or name in names or not isinstance(refs, list) or not refs:
            raise ValueError("profile 名称重复或插件列表无效")
        names.add(name)
        seen = set()
        for ref in refs:
            if (not isinstance(ref, dict) or set(ref) - {"pluginRef", "weight"}
                    or not isinstance(ref.get("pluginRef"), str) or ref["pluginRef"] not in registered):
                raise ValueError("profile 引用未知插件或字段")
            if ref["pluginRef"] in seen:
                raise ValueError("profile 中存在重复插件引用")
            seen.add(ref["pluginRef"])
            weight = ref.get("weight", 1)
            if type(weight) not in (int, float) or not math.isfinite(weight):
                raise ValueError("profile 权重须为有限数")
    return _canonical(doc), names


class FileHotReloadApplier(BundleExportApplier):
    """在版本锁内验证现役与候选，再用 rename 发布到同一个监视文件。"""
    def __init__(self, config_path: Path):
        self.path = Path(config_path).absolute()
        self.allowed_artifacts = self.allowed_artifacts | {self.path.name}
        super().__init__(self.path.parent)

    def _plan_files(self, plan):
        return {self.path.name: plan.rendered_epp_yaml.encode()}

    def apply(self, plan: ApplyPlan, *, target_dir: Path | None = None) -> ApplyReceipt:
        if target_dir is not None and Path(target_dir).resolve() != self.path.parent.resolve():
            raise ValueError("target_dir 与绑定的 EPP 文件不符")
        if plan.mutable_scope != "epp_routing_only" or not plan.rendered_epp_yaml:
            raise ValueError("热重载只接受 epp_routing_only 的 EPP 配置")
        return super().apply(plan)

    def _validate_apply(self, plan, target, store):
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("现役 EPP 配置须为已有的普通文件")
        head = _read(store / "head")
        if head:
            info = _read(store / head / "revision.json")
            _verify(target, info["receipt"]["files_sha256"], info["names"], self.allowed_artifacts)
        if _config(self.path.read_bytes()) != _config(plan.rendered_epp_yaml.encode()):
            raise ValueError("只允许调整 schedulingProfiles，且须保留 profile 名称集合")

    def _validate_rollback(self, target, before):
        snapshot = before / self.path.name
        if not snapshot.is_file() or _config(self.path.read_bytes()) != _config(snapshot.read_bytes()):
            raise ValueError("回滚快照超出 schedulingProfiles 热重载范围")

    def rollback(self, previous: ApplyReceipt) -> ApplyReceipt:
        if (previous.mutable_scope != "epp_routing_only" or Path(previous.target_dir) != self.path.parent.resolve()
                or set(previous.files_sha256) != {self.path.name}):
            raise ValueError("回执不属于该热重载目标")
        return super().rollback(previous)


def _append(path, data):
    with path.open("ab") as stream:
        stream.write(_canonical(data) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _audit(path):
    events = []
    previous = None
    if path.exists():
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line, object_pairs_hook=_unique)
                checksum = row.pop("sha256", None)
                if (not line.endswith(b"\n") or checksum != sha256(_canonical(row)).hexdigest()
                        or "prev_sha256" not in row or row.pop("prev_sha256") != previous):
                    raise ValueError(f"审计第 {number} 行哈希校验失败")
                events.append(SwitchAuditEvent.from_dict(row))
                previous = checksum
    return events, previous


def read_audit_log(path: Path) -> list[SwitchAuditEvent]:
    path = Path(path)
    with locked(path.parent):
        return _audit(path)[0]


class JsonlAuditNotificationSink:
    """串行追加审计哈希链和运维通知，每次写入后刷盘。"""
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def notify_advisory(self, notice: AdvisoryNotice) -> None:
        with locked(self.directory):
            _append(self.directory / "notices.jsonl", notice.to_dict())

    def notify_switch(self, event: SwitchAuditEvent) -> None:
        path = self.directory / "audit.jsonl"
        with locked(self.directory):
            events, previous = _audit(path)
            if events and events[-1] == event:
                return
            row = dict(event.to_dict(), prev_sha256=previous)
            _append(path, dict(row, sha256=sha256(_canonical(row)).hexdigest()))
