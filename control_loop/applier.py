"""本地审批与版本化导出。回执只在所有目标文件写入完成后发布。"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from sweep.results import digest
from .interfaces import ApplyAdapter, ApplyPlan, ApplyReceipt

ARTIFACTS = {"epp_config.yaml", "endpoints.yaml", "launch_plan.json", "vllm_launch_plan.json"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _bytes(doc):
    return (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def atomic_write(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def locked(directory):
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def _files(plan):
    files = {}
    if plan.rendered_epp_yaml is not None:
        files["epp_config.yaml"] = plan.rendered_epp_yaml.encode()
    if plan.rendered_endpoints_yaml is not None:
        files["endpoints.yaml"] = plan.rendered_endpoints_yaml.encode()
    if plan.launch_plan is not None:
        name = "vllm_launch_plan.json" if "num_replicas" in plan.launch_plan else "launch_plan.json"
        files[name] = _bytes(plan.launch_plan)
    return files


def _snapshot(directory, names, allowed=ARTIFACTS):
    files = {}
    for name in names:
        if name not in allowed:
            raise ValueError(f"files_sha256 含未知产物 {name}")
        path = directory / name
        if path.is_symlink():
            raise ValueError(f"target_dir 中 {name} 是符号链接")
        if path.exists():
            files[name] = path.read_bytes()
    return files


def _restore(target, snapshot, names):
    for name in names:
        path = snapshot / name
        if path.exists():
            atomic_write(target / name, path.read_bytes())
        else:
            (target / name).unlink(missing_ok=True)


def _verify(directory, expected, names, allowed=ARTIFACTS):
    _snapshot(directory, names, allowed)
    actual = {n: digest(directory / n) for n in names if (directory / n).exists()}
    if actual != expected:
        raise ValueError("files_sha256 与当前版本不符，检测到手工修改或快照损坏")


class BundleExportApplier:
    """保存变更前后逐文件快照，串行发布并拒绝过期回滚。"""
    allowed_artifacts = ARTIFACTS
    _plan_files = staticmethod(_files)

    def __init__(self, target_dir=None):
        self.target_dir = target_dir

    @contextmanager
    def _store(self, directory):
        if directory is None:
            raise ValueError("target_dir 未指定导出目录")
        target = Path(directory).resolve()
        store = target / ".control_loop"
        store.mkdir(parents=True, exist_ok=True)
        with locked(store):
            pending = _read(store / "pending")
            if pending:
                revision = store / pending["revision"]
                if _read(store / "head") != revision.name:
                    _restore(target, revision / "before", pending["names"])
                (store / "pending").unlink()
            yield target, store

    def _revision_id(self):
        return uuid4().hex

    def _publish(self, target, store, plan_id, scope, files, names, *, rollback_from=None, identity=None):
        before = _snapshot(target, names, self.allowed_artifacts)
        revision_id = self._revision_id()
        revision = store / revision_id
        with TemporaryDirectory(dir=store) as tmp:
            staged = Path(tmp) / "revision"
            for label, snapshot in (("before", before), ("after", files)):
                folder = staged / label
                folder.mkdir(parents=True)
                for name, contents in snapshot.items():
                    (folder / name).write_bytes(contents)
            hashes = {name: digest(staged / "after" / name) for name in files}
            receipt = ApplyReceipt(revision_id, plan_id, scope, str(target), hashes, _now(), rollback_from)
            info = dict(receipt=receipt.to_dict(), names=names, identity=identity,
                        before_sha256={name: digest(staged / "before" / name) for name in before})
            (staged / "revision.json").write_bytes(_bytes(info))
            staged.rename(revision)
        pending = store / "pending"
        atomic_write(pending, _bytes(dict(revision=revision_id, names=names)))
        try:
            _restore(target, revision / "after", names)
            _verify(target, hashes, names, self.allowed_artifacts)
            atomic_write(store / "head", _bytes(revision_id))
        except BaseException:
            _restore(target, revision / "before", names)
            pending.unlink()
            raise
        pending.unlink()
        return receipt

    def _validate_apply(self, plan, target, store):
        """适配器可在同一个发布锁内校验现役文件。"""

    def apply(self, plan: ApplyPlan, *, target_dir: Path | None = None) -> ApplyReceipt:
        files = self._plan_files(plan)
        names = sorted(files)
        with self._store(target_dir or self.target_dir) as (target, store):
            self._validate_apply(plan, target, store)
            head = _read(store / "head")
            if head:
                info = _read(store / head / "revision.json")
                previous = ApplyReceipt.from_dict(info["receipt"])
                if previous.plan_id == plan.plan_id and previous.rollback_from is None:
                    if info["identity"] != json.loads(_bytes(plan.to_dict())):
                        raise ValueError("plan_id 已绑定不同内容")
                    _verify(target, previous.files_sha256, info["names"], self.allowed_artifacts)
                    return previous
            return self._publish(target, store, plan.plan_id, plan.mutable_scope, files, names,
                                 identity=plan.to_dict())

    def _validate_rollback(self, target, before):
        """适配器可在恢复快照前校验发布边界。"""

    def rollback(self, previous: ApplyReceipt) -> ApplyReceipt:
        with self._store(previous.target_dir) as (target, store):
            head = _read(store / "head")
            if head is None:
                raise ValueError("revision_id 在 target_dir 中不存在")
            info = _read(store / head / "revision.json")
            current = ApplyReceipt.from_dict(info["receipt"])
            if current.rollback_from == previous.revision_id:
                _verify(target, current.files_sha256, info["names"], self.allowed_artifacts)
                return current
            if previous != current:
                raise ValueError("revision_id 不是当前回执，拒绝覆盖后续版本")
            names = info["names"]
            _verify(target, previous.files_sha256, names, self.allowed_artifacts)
            before = store / head / "before"
            _verify(before, info["before_sha256"], names, self.allowed_artifacts)
            self._validate_rollback(target, before)
            return self._publish(target, store, previous.plan_id, previous.mutable_scope,
                                 _snapshot(before, names, self.allowed_artifacts), names, rollback_from=head)


def _decide(path, reviewer, note, adapter, target_dir):
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("reviewer 不能为空")
    path = Path(path)
    if path.is_dir():
        path = path / "advisory.json"
    with locked(path.parent):
        advisory = _read(path)
        if not advisory or advisory.get("status") != "pending_approval":
            raise ValueError("status 须为 pending_approval")
        if advisory.get("action") != "recommend_change":
            raise ValueError("action 须为 recommend_change 才能审批")
        plan = ApplyPlan.from_dict(advisory["apply_plan"])
        for key in ("topology_id", "mutable_scope", "risk_tier"):
            if advisory.get(key) != getattr(plan, key):
                raise ValueError(f"apply_plan.{key} 与建议单不一致")
        status = "rejected"
        if adapter is not None:
            receipt = adapter.apply(plan, target_dir=target_dir)
            advisory["receipt"] = receipt.to_dict()
            status = "approved"
        advisory.update(status=status, review=dict(reviewer=reviewer, time=_now(), note=note))
        atomic_write(path, _bytes(advisory))
        md = path.with_suffix(".md")
        if md.exists():
            rendered = md.read_text().replace("状态 `pending_approval`", f"状态 `{status}`")
            atomic_write(md, (rendered + f"\n审批人 {reviewer}。{note}\n").encode())
        return advisory


def approve_advisory(path, reviewer, *, note="", adapter: ApplyAdapter | None = None, target_dir=None):
    return _decide(path, reviewer, note, adapter or BundleExportApplier(), target_dir)


def reject_advisory(path, reviewer, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason 拒绝理由不能为空")
    return _decide(path, reviewer, reason, None, None)
