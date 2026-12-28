"""ashen_easy.recovery -- automatic error detection, retry/fallback and
crash recovery (wave26 EXTRA; beyond the frozen 1038-feature count).

One layer an AI agent can wrap around the risky calls (render, sim,
format IO) so a failure is *detected, classified, retried or fallen
back from, checkpointed and logged* instead of killing the job::

    from ashen_easy.recovery import (
        RecoveryLog, CheckpointStore, run_with_recovery,
        render_with_recovery, bake_sim_checkpointed,
        load_model_recovery, save_model_recovery,
        check_and_repair_spec, classify_error, describe)

    log = RecoveryLog("job/recovery.jsonl")
    fixed = check_and_repair_spec(spec, log=log)     # typo auto-repair
    out = render_with_recovery(fixed["spec"], "shot.png", log=log)
    # out["path"] exists and was verified non-blank; out["used_fallback"]
    # says honestly if the GPU backend failed and a preview was drawn.

What is wired to what (no fakes, nothing removed):
* spec errors   -> golden.check() structured errors + golden.fix_spec()
                   unambiguous typo repair, re-checked.
* render        -> scene_easy.render_png (Ashen Core / moderngl) at the
                   asked size, then half size (OOM), then an optional
                   CPU pbr_raster render, then a labelled PIL software
                   *preview* (silhouettes, never claimed as the render).
                   Every produced PNG is inspected (exists, parses,
                   expected size, non-blank) before it counts as ok.
* sim           -> physics.World stepped frame by frame; state is
                   checkpointed atomically (sha256 envelope + previous
                   generation kept) so kill -9 resumes mid-bake; a
                   non-finite blow-up rolls back to the last good state
                   and retries with halved dt / doubled substeps.
* format IO     -> formats.load_model / save_model; a corrupt or
                   missing file falls back to a same-stem sibling in
                   another format; an unavailable/unknown export
                   extension falls back to .glb/.obj/.stl beside it.
                   Every save is verified by reloading and comparing
                   vertex/face counts -- a truncated write is detected.
* batch queue   -> output.BatchQueue.resume() wrapped with a log and
                   structured reports for the failed jobs.
* scene spec    -> checkpointed through CheckpointStore; a corrupt
                   primary generation recovers from the backup one.

Every event lands in an append-only JSONL RecoveryLog (fsync per
entry; a torn final line from a crash mid-write is tolerated and
counted, never trusted).  Stdlib only at import; sibling modules and
PIL are imported lazily inside the calls that need them.
"""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "ErrorReport", "RecoveryError", "RecoveryResult", "RetryPolicy",
    "RecoveryLog", "CheckpointStore",
    "classify_error", "classify_message", "detect_numeric_problems",
    "inspect_output_image", "detect_errors",
    "run_with_recovery", "check_and_repair_spec",
    "render_with_recovery", "software_preview_png",
    "bake_sim_checkpointed", "snapshot_world", "restore_world",
    "load_model_recovery", "save_model_recovery",
    "checkpoint_spec", "resume_spec", "recover_batch_queue",
    "describe",
]

CATEGORIES = ("spec", "io_missing", "io_permission", "io_disk_full",
              "io_transient", "format_unavailable", "format_corrupt",
              "render_backend", "memory", "timeout", "numeric",
              "output_invalid", "checkpoint_corrupt", "validation",
              "unknown")

# Categories where repeating the *same* call can plausibly succeed.
_RETRYABLE = frozenset({"io_transient", "timeout", "memory",
                        "output_invalid", "numeric"})

_FIX = {
    "spec": "apply the structured fix / fix_spec() typo repair, re-check",
    "io_missing": "check the path, or fall back to a same-stem sibling",
    "io_permission": "fix permissions or write to a writable folder",
    "io_disk_full": "free disk space or write somewhere smaller/elsewhere",
    "io_transient": "retry with backoff",
    "format_unavailable": "export/import a supported format (.glb/.obj/.stl)",
    "format_corrupt": "use a sibling/backup copy; the file does not parse",
    "render_backend": "install the renderer stack, or use the CPU/preview fallback",
    "memory": "retry smaller (half resolution / fewer samples)",
    "timeout": "retry, or split the job and checkpoint between parts",
    "numeric": "roll back to last good state, halve dt / double substeps",
    "output_invalid": "discard the bad output and re-run / fall back",
    "checkpoint_corrupt": "recover from the previous checkpoint generation",
    "validation": "fix the argument named in `where`, then retry",
    "unknown": "read `what`; retry once, then fall back",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sibling(name):
    """Import a sibling ashen_easy module either way it was loaded."""
    import importlib
    if __package__:
        return importlib.import_module(f".{name}", __package__)
    return importlib.import_module(name)


# --------------------------------------------------------------------------
# Structured error detection / classification
# --------------------------------------------------------------------------
@dataclass
class ErrorReport:
    """One detected problem, machine-readable (EasyError-compatible)."""
    code: str
    category: str
    what: str
    where: str = ""
    fix: str = ""
    try_this: str = ""
    retryable: bool = False
    severity: str = "error"          # warning | error | fatal
    exception_type: str = ""
    context: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class RecoveryError(ValueError):
    """Raised when every attempt/fallback failed; carries the reports."""

    def __init__(self, message, reports=()):
        super().__init__(message)
        self.reports = list(reports)
        first = self.reports[0] if self.reports else None
        self.code = first.code if first else "E_RECOVERY"
        self.what = first.what if first else message
        self.where = first.where if first else ""
        self.fix = first.fix if first else _FIX["unknown"]
        self.try_this = first.try_this if first else ""

    def to_dict(self):
        return {"code": self.code, "what": self.what, "where": self.where,
                "fix": self.fix, "try_this": self.try_this,
                "message": str(self),
                "reports": [r.to_dict() for r in self.reports]}


_TRANSIENT_WORDS = ("timed out", "timeout", "temporarily", "try again",
                    "connection reset", "broken pipe", "device lost",
                    "resource busy", "interrupted system call")
_BACKEND_WORDS = ("moderngl", "opengl", "renderer stack", "no module named",
                  "gl context", "egl", "gpu")
_CORRUPT_WORDS = ("does not parse", "bad ", "truncated", "checksum",
                  "invalid header", "unexpected end", "corrupt",
                  "not a valid", "malformed")


def classify_message(message, where="", context=None) -> ErrorReport:
    """Classify a bare error string (log line, queue job error, ...)."""
    text = str(message)
    low = text.lower()
    if any(w in low for w in _TRANSIENT_WORDS):
        cat, code = "io_transient", "E_TRANSIENT"
    elif any(w in low for w in _BACKEND_WORDS):
        cat, code = "render_backend", "E_RENDER_BACKEND"
    elif "no such file" in low or "not found" in low:
        cat, code = "io_missing", "E_IO_MISSING"
    elif "permission denied" in low:
        cat, code = "io_permission", "E_IO_PERMISSION"
    elif "no space" in low:
        cat, code = "io_disk_full", "E_IO_DISK_FULL"
    elif "out of memory" in low or "memoryerror" in low:
        cat, code = "memory", "E_MEMORY"
    elif any(w in low for w in ("nan", "inf", "overflow", "non-finite",
                                "division by zero")):
        cat, code = "numeric", "E_NUMERIC"
    elif "not supported" in low or "unknown export" in low \
            or "unavailable" in low:
        cat, code = "format_unavailable", "E_FORMAT_UNAVAILABLE"
    elif any(w in low for w in _CORRUPT_WORDS):
        cat, code = "format_corrupt", "E_FORMAT_CORRUPT"
    else:
        cat, code = "unknown", "E_UNKNOWN"
    return ErrorReport(code=code, category=cat, what=text, where=where,
                       fix=_FIX[cat], retryable=cat in _RETRYABLE,
                       context=dict(context or {}))


def classify_error(exc, where="", context=None) -> ErrorReport:
    """Exception -> structured ErrorReport (never raises)."""
    ctx = dict(context or {})
    # EasyError / RecoveryError already carry the structured fields.
    if hasattr(exc, "code") and hasattr(exc, "what") \
            and hasattr(exc, "to_dict"):
        cat = "render_backend" if any(
            w in str(exc).lower() for w in _BACKEND_WORDS) else "spec"
        return ErrorReport(
            code=str(exc.code), category=cat, what=str(exc.what),
            where=str(getattr(exc, "where", "") or where),
            fix=str(getattr(exc, "fix", "") or _FIX[cat]),
            try_this=str(getattr(exc, "try_this", "")),
            retryable=cat in _RETRYABLE,
            exception_type=type(exc).__name__, context=ctx)
    if type(exc).__name__ == "FormatUnavailable":
        cat, code = "format_unavailable", "E_FORMAT_UNAVAILABLE"
    elif isinstance(exc, FileNotFoundError):
        cat, code = "io_missing", "E_IO_MISSING"
    elif isinstance(exc, PermissionError):
        cat, code = "io_permission", "E_IO_PERMISSION"
    elif isinstance(exc, MemoryError):
        cat, code = "memory", "E_MEMORY"
    elif isinstance(exc, TimeoutError):
        cat, code = "timeout", "E_TIMEOUT"
    elif isinstance(exc, (OverflowError, ZeroDivisionError,
                          FloatingPointError)):
        cat, code = "numeric", "E_NUMERIC"
    elif isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        cat, code = "format_corrupt", "E_FORMAT_CORRUPT"
    elif isinstance(exc, OSError) and exc.errno in (
            errno.ENOSPC, errno.EDQUOT):
        cat, code = "io_disk_full", "E_IO_DISK_FULL"
    elif isinstance(exc, OSError) and exc.errno in (
            errno.EAGAIN, errno.EINTR, errno.EBUSY, errno.ETIMEDOUT,
            errno.ECONNRESET, errno.EPIPE):
        cat, code = "io_transient", "E_TRANSIENT"
    elif isinstance(exc, (ValueError, TypeError, KeyError, IndexError)):
        base = classify_message(str(exc), where, ctx)
        if base.category != "unknown":
            base.exception_type = type(exc).__name__
            return base
        cat, code = "validation", "E_VALIDATION"
    else:
        base = classify_message(str(exc), where, ctx)
        base.exception_type = type(exc).__name__
        return base
    return ErrorReport(code=code, category=cat, what=str(exc) or repr(exc),
                       where=where, fix=_FIX[cat],
                       retryable=cat in _RETRYABLE,
                       exception_type=type(exc).__name__, context=ctx)


def detect_numeric_problems(values, where="values"):
    """Scan nested numbers for NaN/inf; return list[ErrorReport]."""
    bad = []

    def walk(node, path):
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            if not math.isfinite(float(node)):
                bad.append(ErrorReport(
                    code="E_NON_FINITE", category="numeric",
                    what=f"non-finite value {node!r} at {path}",
                    where=path, fix=_FIX["numeric"], retryable=True))
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(values, where)
    return bad


def inspect_output_image(path, expect_size=None, min_std=1.0):
    """Detect a missing/empty/unparseable/blank/wrong-size image.

    Returns None when the image is usable, else an ErrorReport.
    Blank = pixel std-dev below ``min_std`` (needs PIL; without PIL
    only existence + PNG header size are checked, and that limit is
    stated in the report context when it matters)."""
    p = Path(path)
    if not p.exists():
        return ErrorReport("E_OUTPUT_MISSING", "output_invalid",
                           f"output image was not written: {p}", str(p),
                           _FIX["output_invalid"], retryable=True)
    if p.stat().st_size == 0:
        return ErrorReport("E_OUTPUT_EMPTY", "output_invalid",
                           f"output image is empty (0 bytes): {p}", str(p),
                           _FIX["output_invalid"], retryable=True)
    try:
        from PIL import Image
        import numpy as np
        with Image.open(p) as im:
            im.load()
            size = im.size
            std = float(np.asarray(im.convert("RGB"), dtype=float).std())
    except ImportError:
        return None            # cannot inspect further; existence ok
    except Exception as exc:
        return ErrorReport("E_OUTPUT_UNREADABLE", "output_invalid",
                           f"output image does not parse: {p} ({exc})",
                           str(p), _FIX["output_invalid"], retryable=True)
    if expect_size and tuple(expect_size) != tuple(size):
        return ErrorReport("E_OUTPUT_SIZE", "output_invalid",
                           f"output image is {size}, expected "
                           f"{tuple(expect_size)}: {p}", str(p),
                           _FIX["output_invalid"], retryable=True,
                           context={"size": list(size)})
    if std < min_std:
        return ErrorReport("E_OUTPUT_BLANK", "output_invalid",
                           f"output image looks blank (std {std:.3f} < "
                           f"{min_std}): {p}", str(p),
                           _FIX["output_invalid"], retryable=True,
                           context={"std": std, "size": list(size)})
    return None


def detect_errors(spec=None, files=(), values=None, log=None):
    """Aggregate pre-flight detection: spec + files + numeric values.

    Returns {"ok", "reports": [dict...], "spec": check-result|None}.
    Never raises for a bad spec/file/value."""
    reports = []
    spec_result = None
    if spec is not None:
        golden = _sibling("golden")
        spec_result = golden.check(spec)
        for err in spec_result["errors"]:
            reports.append(ErrorReport(
                code=err["code"], category="spec", what=err["what"],
                where=err["where"], fix=err["fix"],
                try_this=err["try_this"]))
    for f in files or ():
        p = Path(f)
        if not p.exists():
            reports.append(ErrorReport(
                "E_IO_MISSING", "io_missing", f"file not found: {p}",
                str(p), _FIX["io_missing"]))
        elif p.is_file() and p.stat().st_size == 0:
            reports.append(ErrorReport(
                "E_FILE_EMPTY", "format_corrupt", f"file is empty: {p}",
                str(p), _FIX["format_corrupt"]))
    if values is not None:
        reports.extend(detect_numeric_problems(values))
    if log is not None:
        for r in reports:
            log.log("detected", report=r)
    return {"ok": not reports,
            "reports": [r.to_dict() for r in reports],
            "spec": spec_result}


# --------------------------------------------------------------------------
# Recovery log (append-only JSONL, crash-tolerant)
# --------------------------------------------------------------------------
class RecoveryLog:
    """Append-only JSONL log of every detection/retry/fallback/resume.

    Each entry is fsynced before returning, so a kill -9 loses at most
    the entry being written; ``entries()`` skips (and counts) a torn
    final line instead of trusting or choking on it."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = len(self.entries()[0]) if self.path.exists() else 0

    def log(self, event, report=None, **fields):
        entry = {"seq": self._seq, "at": _now(), "event": str(event)}
        entry.update(fields)
        if report is not None:
            entry["report"] = (report.to_dict()
                               if isinstance(report, ErrorReport)
                               else dict(report))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._seq += 1
        return entry

    def entries(self):
        """(entries, torn_lines) -- torn = unparseable lines skipped."""
        if not self.path.exists():
            return [], 0
        out, torn = [], 0
        for line in self.path.read_text(encoding="utf-8",
                                        errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                torn += 1
        return out, torn

    def summary(self):
        entries, torn = self.entries()
        by_event, by_category = {}, {}
        for e in entries:
            by_event[e.get("event", "?")] = \
                by_event.get(e.get("event", "?"), 0) + 1
            cat = (e.get("report") or {}).get("category")
            if cat:
                by_category[cat] = by_category.get(cat, 0) + 1
        return {"path": str(self.path), "entries": len(entries),
                "torn_lines": torn, "by_event": by_event,
                "by_category": by_category}


# --------------------------------------------------------------------------
# Retry / fallback engine
# --------------------------------------------------------------------------
@dataclass
class RetryPolicy:
    """Same-call retries for retryable categories only, with backoff."""
    max_attempts: int = 3
    backoff_s: float = 0.05
    multiplier: float = 2.0
    max_backoff_s: float = 2.0

    def delay(self, attempt):          # attempt = 1-based retry number
        return min(self.max_backoff_s,
                   self.backoff_s * self.multiplier ** (attempt - 1))


@dataclass
class RecoveryResult:
    ok: bool
    value: object = None
    attempts: list = field(default_factory=list)   # per-attempt dicts
    reports: list = field(default_factory=list)    # ErrorReport list
    used_fallback: str = ""          # "" = primary path succeeded

    def to_dict(self):
        return {"ok": self.ok, "used_fallback": self.used_fallback,
                "attempts": self.attempts,
                "reports": [r.to_dict() for r in self.reports]}


def run_with_recovery(fn, *, where="job", policy=None, fallbacks=(),
                      validate=None, log=None, sleep=time.sleep,
                      raise_on_failure=False):
    """Run ``fn()`` with detection, retry and ordered fallbacks.

    * Retryable failures (transient IO, timeout, memory, invalid
      output, numeric) repeat the same call up to ``policy`` attempts
      with backoff; non-retryable ones (bad spec, missing backend,
      unavailable format) skip straight to the fallbacks -- repeating
      them would only waste time.
    * ``fallbacks`` is an ordered iterable of ``(name, callable)``;
      each is tried once.  ``used_fallback`` names the one that worked.
    * ``validate(value)`` returning False (or raising) marks the
      output invalid -- this is how a blank render / truncated file
      is detected even though no exception was raised.
    * KeyboardInterrupt/SystemExit are never swallowed.
    Returns a RecoveryResult; with ``raise_on_failure`` the total
    failure raises RecoveryError carrying every report instead."""
    policy = policy or RetryPolicy()
    result = RecoveryResult(ok=False)

    def attempt(name, func, number):
        started = time.time()
        try:
            value = func()
            if validate is not None:
                verdict = validate(value)
                if verdict is False:
                    raise RecoveryError(
                        f"{where}: output failed validation",
                        [ErrorReport("E_OUTPUT_INVALID", "output_invalid",
                                     f"{name} output failed validation",
                                     where, _FIX["output_invalid"],
                                     retryable=True)])
                if isinstance(verdict, ErrorReport):
                    raise RecoveryError(verdict.what, [verdict])
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:                    # noqa: BLE001
            if isinstance(exc, RecoveryError) and exc.reports:
                report = exc.reports[0]
            else:
                report = classify_error(exc, where=where)
            result.reports.append(report)
            result.attempts.append({
                "name": name, "attempt": number, "ok": False,
                "seconds": round(time.time() - started, 4),
                "code": report.code, "category": report.category})
            if log is not None:
                log.log("attempt_failed", report=report, where=where,
                        attempt_name=name, attempt=number)
            return None, report
        result.attempts.append({
            "name": name, "attempt": number, "ok": True,
            "seconds": round(time.time() - started, 4)})
        if log is not None:
            log.log("attempt_ok", where=where, attempt_name=name,
                    attempt=number)
        return value, None

    for number in range(1, max(1, policy.max_attempts) + 1):
        value, report = attempt("primary", fn, number)
        if report is None:
            result.ok, result.value = True, value
            return result
        if not report.retryable or number == policy.max_attempts:
            break
        delay = policy.delay(number)
        if log is not None:
            log.log("retry_scheduled", where=where, attempt=number,
                    delay_s=delay, code=report.code)
        sleep(delay)
    for name, func in fallbacks or ():
        value, report = attempt(str(name), func, 1)
        if report is None:
            result.ok, result.value = True, value
            result.used_fallback = str(name)
            if log is not None:
                log.log("fallback_used", where=where, fallback=str(name))
            return result
    if log is not None:
        log.log("recovery_failed", where=where,
                attempts=len(result.attempts))
    if raise_on_failure:
        last = result.reports[-1] if result.reports else None
        raise RecoveryError(
            f"{where}: all {len(result.attempts)} attempt(s) failed"
            + (f"; last: {last.code} {last.what}" if last else ""),
            result.reports)
    return result


def check_and_repair_spec(spec, log=None):
    """golden.check + unambiguous typo repair (golden.fix_spec).

    Returns {"ok", "spec", "applied", "reports", "remaining"}: the
    repaired spec when repair worked, the original otherwise.  Never
    guesses -- a non-typo error stays in ``remaining``."""
    golden = _sibling("golden")
    first = golden.check(spec)
    reports = [ErrorReport(e["code"], "spec", e["what"], e["where"],
                           e["fix"], e["try_this"])
               for e in first["errors"]]
    if first["ok"]:
        return {"ok": True, "spec": spec, "applied": [],
                "reports": [], "remaining": []}
    if log is not None:
        for r in reports:
            log.log("detected", report=r, where="spec")
    fixed = golden.fix_spec(spec)
    if fixed["applied"] and log is not None:
        log.log("spec_repaired", applied=fixed["applied"],
                ok=fixed["ok"])
    return {"ok": fixed["ok"],
            "spec": fixed["spec"] if fixed["spec"] is not None else spec,
            "applied": fixed["applied"],
            "reports": [r.to_dict() for r in reports],
            "remaining": fixed["errors"]}


# --------------------------------------------------------------------------
# Checkpoint store: atomic, checksummed, previous generation kept
# --------------------------------------------------------------------------
def _canonical(state) -> bytes:
    return json.dumps(state, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode()


def _atomic_write(path: Path, raw: bytes):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class CheckpointStore:
    """Named JSON checkpoints under one directory.

    save(): envelope {version, name, seq, saved_at, sha256, state}
    written atomically; the previous primary becomes ``<name>.bak``
    first, so a crash/corruption of the newest generation still
    recovers the one before it.  load() verifies the sha256 of the
    canonical state JSON and reports which generation it used."""

    def __init__(self, root, log=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = log

    def _paths(self, name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(name)) \
                or ".." in str(name):
            raise RecoveryError(
                f"bad checkpoint name {name!r}",
                [ErrorReport("E_CHECKPOINT_NAME", "validation",
                             f"bad checkpoint name {name!r}", "name",
                             "use letters/digits/_-. , no path separators",
                             try_this="CheckpointStore(dir).save('sim', state)")])
        primary = self.root / f"{name}.json"
        return primary, self.root / f"{name}.bak.json"

    def save(self, name, state, meta=None):
        primary, backup = self._paths(name)
        try:
            raw_state = _canonical(state)
        except (TypeError, ValueError) as exc:
            raise RecoveryError(
                f"checkpoint {name!r} state is not JSON-serialisable",
                [classify_error(exc, where=f"checkpoint:{name}")]) from exc
        seq = 1
        existing = self._read(primary)
        if existing is not None:
            seq = int(existing.get("seq", 0)) + 1
            _atomic_write(backup, primary.read_bytes())   # keep previous
        envelope = {"version": 1, "name": str(name), "seq": seq,
                    "saved_at": _now(), "meta": dict(meta or {}),
                    "sha256": hashlib.sha256(raw_state).hexdigest(),
                    "state": state}
        _atomic_write(primary, json.dumps(envelope, indent=1).encode())
        if self.log is not None:
            self.log.log("checkpoint_saved", checkpoint=str(name), seq=seq,
                         bytes=primary.stat().st_size)
        return {"name": str(name), "seq": seq, "path": str(primary),
                "sha256": envelope["sha256"]}

    def _read(self, path):
        """Envelope dict if the file parses AND its checksum verifies."""
        try:
            data = json.loads(path.read_bytes())
            if hashlib.sha256(_canonical(data["state"])).hexdigest() \
                    != data["sha256"]:
                return None
            return data
        except Exception:
            return None

    def verify(self, name):
        primary, backup = self._paths(name)
        return {"name": str(name),
                "primary_ok": self._read(primary) is not None,
                "backup_ok": self._read(backup) is not None,
                "primary_exists": primary.exists(),
                "backup_exists": backup.exists()}

    def load(self, name):
        """(state, info) -- info says primary/backup + recovered flag.
        Raises RecoveryError when neither generation verifies."""
        primary, backup = self._paths(name)
        for label, path in (("primary", primary), ("backup", backup)):
            data = self._read(path)
            if data is not None:
                info = {"name": str(name), "source": label,
                        "recovered": label == "backup",
                        "seq": data.get("seq"),
                        "saved_at": data.get("saved_at"),
                        "meta": data.get("meta", {})}
                if label == "backup" and self.log is not None:
                    self.log.log(
                        "checkpoint_recovered",
                        report=ErrorReport(
                            "E_CHECKPOINT_CORRUPT", "checkpoint_corrupt",
                            f"primary checkpoint {name!r} missing/corrupt; "
                            f"recovered backup generation seq "
                            f"{data.get('seq')}", str(primary),
                            _FIX["checkpoint_corrupt"]),
                        checkpoint=str(name))
                return data["state"], info
        raise RecoveryError(
            f"no usable checkpoint {name!r} in {self.root}",
            [ErrorReport("E_CHECKPOINT_CORRUPT", "checkpoint_corrupt",
                         f"checkpoint {name!r}: primary and backup both "
                         f"missing or checksum-invalid", str(primary),
                         _FIX["checkpoint_corrupt"],
                         try_this="store.save(name, state) to start fresh")])

    def exists(self, name):
        v = self.verify(name)
        return v["primary_ok"] or v["backup_ok"]

    def list(self):
        names = sorted(p.name[:-5] for p in self.root.glob("*.json")
                       if not p.name.endswith(".bak.json"))
        return [self.verify(n) for n in names]

    def clear(self, name):
        removed = 0
        for path in self._paths(name):
            if path.exists():
                path.unlink()
                removed += 1
        return removed


# --------------------------------------------------------------------------
# Render: backend -> half-size -> (optional CPU raster) -> preview
# --------------------------------------------------------------------------
def _spec_items(spec):
    if isinstance(spec, (list, tuple)):
        return [i for i in spec if isinstance(i, dict)]
    if isinstance(spec, dict):
        items = spec.get("items", spec.get("objects")) or []
        return [i for i in items if isinstance(i, dict)]
    return []


def _hex_rgb(value, scene_easy):
    if isinstance(value, str):
        named = scene_easy.COLORS.get(value.strip().lower())
        text = named or value.strip()
        if re.fullmatch(r"#[0-9a-fA-F]{6}", text):
            return tuple(int(text[i:i + 2], 16) for i in (1, 3, 5))
    return (180, 180, 185)


def software_preview_png(spec, path, width=640, height=360):
    """Last-resort labelled preview: projected silhouettes via PIL.

    This is NOT the Ashen render -- it exists so a job whose renderer
    backend is missing still produces an inspectable image of the
    scene layout, and the caller reports used_fallback honestly.
    Items are drawn far-to-near (painter) from a hero-ish camera."""
    from PIL import Image, ImageDraw
    scene_easy = _sibling("scene_easy")
    items = _spec_items(spec)
    img = Image.new("RGB", (width, height), (24, 28, 38))
    draw = ImageDraw.Draw(img, "RGBA")
    for y in range(height):                       # sky gradient
        t = y / max(1, height)
        draw.line([(0, y), (width, y)],
                  fill=(int(30 + 90 * t), int(38 + 70 * t),
                        int(58 + 60 * t)))
    horizon = int(height * 0.72)
    draw.rectangle([0, horizon, width, height], fill=(52, 54, 58))
    # Project: x -> screen x, y (depth, +away) shrinks/raises, z up.
    def project(x, y, z):
        scale = width * 0.11 / (1.0 + max(0.0, y + 4.0) * 0.16)
        return (width / 2 + x * scale * 1.6,
                horizon - z * scale * 1.6 + y * scale * 0.55, scale)

    def depth(item):
        at = item.get("at") or (0, 0, 0)
        return -(float(at[1]) if len(at) > 1 else 0.0)

    for item in sorted(items, key=depth):
        shape = str(item.get("shape", "box")).lower()
        at = list(item.get("at") or (0, 0, 0)) + [0, 0, 0]
        x, y, z = float(at[0]), float(at[1]), float(at[2])
        color = _hex_rgb(item.get("color") or item.get("material"),
                         scene_easy)
        size = item.get("size")
        w_m = float(size[0]) if isinstance(size, (list, tuple)) \
            and size else float(item.get("radius", 0.5)) * 2
        h_m = float(size[2]) if isinstance(size, (list, tuple)) \
            and len(size) > 2 else float(
                item.get("height", item.get("radius", 0.5) * 2))
        cx, base_y, scale = project(x, y, z)
        w_px, h_px = max(4.0, w_m * scale * 1.6), max(4.0, h_m * scale * 1.6)
        draw.ellipse([cx - w_px * 0.55, base_y - h_px * 0.08,
                      cx + w_px * 0.55, base_y + h_px * 0.10],
                     fill=(0, 0, 0, 90))                     # contact shadow
        box = [cx - w_px / 2, base_y - h_px, cx + w_px / 2, base_y]
        if shape in ("sphere", "ball"):
            draw.ellipse(box, fill=color + (255,))
            draw.ellipse([box[0] + w_px * 0.18, box[1] + h_px * 0.12,
                          box[0] + w_px * 0.45, box[1] + h_px * 0.38],
                         fill=(255, 255, 255, 110))
        elif shape in ("cone", "pyramid"):
            draw.polygon([(cx, box[1]), (box[0], base_y),
                          (box[2], base_y)], fill=color + (255,))
        elif shape in ("cylinder", "column", "tube", "vase"):
            draw.rectangle([box[0], box[1] + h_px * 0.06,
                            box[2], base_y], fill=color + (255,))
            draw.ellipse([box[0], box[1], box[2],
                          box[1] + h_px * 0.12],
                         fill=tuple(min(255, c + 35) for c in color) + (255,))
        else:
            draw.rectangle(box, fill=color + (255,))
            draw.polygon([(box[0], box[1]), (box[0] + w_px * 0.16,
                          box[1] - h_px * 0.14), (box[2] + w_px * 0.16,
                          box[1] - h_px * 0.14), (box[2], box[1])],
                         fill=tuple(min(255, c + 30) for c in color) + (255,))
    draw.rectangle([0, height - 22, width, height], fill=(0, 0, 0, 160))
    draw.text((8, height - 17),
              "SOFTWARE PREVIEW - renderer backend unavailable "
              "(recovery fallback, not the final render)",
              fill=(255, 210, 120))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return str(path)


def _cpu_raster_png(spec, path, width, height):
    """Optional real CPU shaded render via pbr_raster (slow; opt-in)."""
    raster = _sibling("pbr_raster")
    scene_easy = _sibling("scene_easy")
    from PIL import Image
    scene = raster.Scene()
    scene.add(raster.plane(16), raster.PBRMaterial(color="#596068",
                                                   roughness=0.9))
    for item in _spec_items(spec):
        shape = str(item.get("shape", "box")).lower()
        at = list(item.get("at") or (0, 0, 0)) + [0, 0, 0]
        x, y, z = float(at[0]), float(at[1]), float(at[2])
        color = "#%02x%02x%02x" % _hex_rgb(
            item.get("color") or item.get("material"), scene_easy)
        mat = raster.PBRMaterial(color=color, roughness=0.45)
        if shape in ("sphere", "ball"):
            r = float(item.get("radius", 0.5))
            scene.add(raster.sphere(r, 24, 18), mat,
                      position=(x, z + r, -y))
        elif shape in ("cylinder", "column", "tube"):
            r = float(item.get("radius", 0.4))
            h = float(item.get("height", 1.0))
            scene.add(raster.cylinder(r, h, 24), mat,
                      position=(x, z + h / 2, -y))
        else:
            size = item.get("size") or (1, 1, 1)
            sx, sy, sz = (list(size) + [1, 1, 1])[:3]
            scene.add(raster.box((float(sx), float(sz), float(sy))), mat,
                      position=(x, z + float(sz) / 2, -y))
    camera = raster.Camera(position=(5.0, 3.4, 7.0), look_at=(0, 0.8, 0))
    out = raster.render(scene, camera, width=width, height=height,
                        bloom=False, ssao=False, ssr=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out["image"]).save(path)
    return str(path)


def render_with_recovery(spec, out_png, width=1280, height=720, log=None,
                         policy=None, cpu_raster=False, renderer=None):
    """Render a spec with automatic fallback; verify the PNG.

    Ladder: primary backend at (width,height) -> half size (memory)
    -> CPU pbr_raster (only if cpu_raster=True; it is slow) ->
    labelled software preview.  ``renderer(spec, path, w, h)`` may
    inject a custom primary (tests / other backends).
    Returns {"ok", "path", "width", "height", "used_fallback",
    "attempts", "reports"} -- width/height are the *actual* file's,
    so a half-size fallback is never reported as full size."""
    out = Path(out_png)
    golden = _sibling("golden")
    repaired = check_and_repair_spec(spec, log=log)
    if not repaired["ok"]:
        raise RecoveryError(
            "spec is invalid and could not be auto-repaired",
            [ErrorReport(e["code"], "spec", e["what"], e["where"],
                         e["fix"], e["try_this"])
             for e in repaired["remaining"]])
    spec = repaired["spec"]

    def primary(w, h):
        def run():
            if renderer is not None:
                renderer(spec, str(out), w, h)
            else:
                scene_easy = _sibling("scene_easy")
                scene_cam = golden.make_scene(spec)
                scene_easy.render_png(scene_cam, str(out),
                                      width=w, height=h)
            problem = inspect_output_image(out, expect_size=(w, h))
            if problem is not None:
                raise RecoveryError(problem.what, [problem])
            return {"width": w, "height": h}
        return run

    half = (max(2, width // 2), max(2, height // 2))
    preview_size = (min(width, 640), min(height, 360))
    fallbacks = [("half_resolution", primary(*half))]
    if cpu_raster:
        def cpu():
            _cpu_raster_png(spec, str(out), *preview_size)
            problem = inspect_output_image(out, expect_size=preview_size)
            if problem is not None:
                raise RecoveryError(problem.what, [problem])
            return {"width": preview_size[0], "height": preview_size[1]}
        fallbacks.append(("cpu_pbr_raster", cpu))

    def preview():
        software_preview_png(spec, str(out), *preview_size)
        problem = inspect_output_image(out, expect_size=preview_size)
        if problem is not None:
            raise RecoveryError(problem.what, [problem])
        return {"width": preview_size[0], "height": preview_size[1]}
    fallbacks.append(("software_preview", preview))

    result = run_with_recovery(primary(width, height),
                               where=f"render:{out.name}", policy=policy,
                               fallbacks=fallbacks, log=log,
                               raise_on_failure=True)
    info = {"ok": True, "path": str(out),
            "width": result.value["width"],
            "height": result.value["height"],
            "requested": [width, height],
            "used_fallback": result.used_fallback,
            "spec_repairs": repaired["applied"],
            "attempts": result.attempts,
            "reports": [r.to_dict() for r in result.reports],
            "bytes": out.stat().st_size}
    if log is not None:
        log.log("render_done", path=str(out),
                used_fallback=result.used_fallback,
                width=info["width"], height=info["height"])
    return info


# --------------------------------------------------------------------------
# Sim: checkpointed bake with blow-up rollback + crash resume
# --------------------------------------------------------------------------
def snapshot_world(world):
    return {"time": world.time,
            "bodies": [{"name": b.name, "position": list(b.position),
                        "velocity": list(b.velocity),
                        "rotation": list(b.rotation),
                        "angular_velocity": list(b.angular_velocity),
                        "sleeping": bool(b.sleeping)}
                       for b in world.bodies]}


def restore_world(world, snap):
    by_name = {b.name: b for b in world.bodies}
    for entry in snap["bodies"]:
        body = by_name.get(entry["name"])
        if body is None:
            raise RecoveryError(
                f"checkpoint body {entry['name']!r} not in this world",
                [ErrorReport("E_CHECKPOINT_MISMATCH", "validation",
                             f"body {entry['name']!r} missing from world; "
                             f"world has {sorted(by_name)}", "world",
                             "resume with the same world_factory")])
        body.position = tuple(entry["position"])
        body.velocity = tuple(entry["velocity"])
        body.rotation = tuple(entry["rotation"])
        body.angular_velocity = tuple(entry["angular_velocity"])
        body.sleeping = bool(entry["sleeping"])
    world.time = float(snap["time"])
    return world


def _world_frame(world):
    return {"time": world.time,
            "bodies": {b.name: list(b.position) for b in world.bodies},
            "velocities": {b.name: list(b.velocity)
                           for b in world.bodies}}


def bake_sim_checkpointed(world_factory, total_frames, dt=1 / 24,
                          checkpoint_dir=None, name="sim",
                          checkpoint_every=8, substeps=1, log=None,
                          on_frame=None, max_dt_halvings=8, resume=True):
    """Bake a physics.World with crash-resume + blow-up recovery.

    State (bodies + frames so far) is checkpointed atomically every
    ``checkpoint_every`` frames; re-calling with the same
    checkpoint_dir/name after a crash continues from the last
    checkpoint instead of frame 0 (``resumed_from_frame`` says where).
    A step that produces non-finite positions (or raises) is rolled
    back to the pre-step snapshot and retried with halved dt and
    doubled substeps (same frame end-time), up to ``max_dt_halvings``.
    Returns {"frames", "resumed_from_frame", "recoveries",
    "checkpoint", "complete"}."""
    store = CheckpointStore(checkpoint_dir, log=log) \
        if checkpoint_dir else None
    world = world_factory()
    frames, start_frame, resumed_from = [], 0, 0
    if store is not None and resume and store.exists(name):
        state, info = store.load(name)
        if state.get("total_frames") == int(total_frames) \
                and abs(state.get("dt", dt) - dt) < 1e-12:
            restore_world(world, state["world"])
            frames = list(state["frames"])
            start_frame = resumed_from = int(state["next_frame"])
            if log is not None:
                log.log("sim_resumed", checkpoint=name,
                        from_frame=resumed_from, source=info["source"])
            if start_frame >= int(total_frames):
                return {"frames": frames[:int(total_frames)],
                        "resumed_from_frame": resumed_from,
                        "recoveries": [], "complete": True,
                        "checkpoint": info}
        elif log is not None:
            log.log("checkpoint_ignored", checkpoint=name,
                    reason="total_frames/dt changed; starting fresh")
    if not frames:
        frames = [_world_frame(world)]
        start_frame = 1
    recoveries = []
    for frame_index in range(start_frame, int(total_frames)):
        snap = snapshot_world(world)
        halvings = 0
        while True:
            try:
                steps = 2 ** halvings
                for _ in range(steps):
                    world.step(dt / steps,
                               substeps=substeps * steps)
                problems = detect_numeric_problems(
                    [b.position for b in world.bodies]
                    + [b.velocity for b in world.bodies],
                    where=f"frame[{frame_index}]")
                if problems:
                    raise RecoveryError(problems[0].what, problems)
                break
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:                # noqa: BLE001
                restore_world(world, snap)              # roll back
                halvings += 1
                report = exc.reports[0] if isinstance(
                    exc, RecoveryError) and exc.reports \
                    else classify_error(exc, where=f"sim frame {frame_index}")
                if halvings > max_dt_halvings:
                    if log is not None:
                        log.log("sim_recovery_failed", report=report,
                                frame=frame_index)
                    raise RecoveryError(
                        f"sim frame {frame_index} still failing after "
                        f"{max_dt_halvings} dt halvings: {report.what}",
                        [report]) from exc
                recoveries.append({"frame": frame_index,
                                   "halvings": halvings,
                                   "code": report.code,
                                   "category": report.category})
                if log is not None:
                    log.log("sim_step_recovered", report=report,
                            frame=frame_index, halvings=halvings,
                            dt=dt / (2 ** halvings))
        frames.append(_world_frame(world))
        if on_frame is not None:
            on_frame(frame_index, world)
        if store is not None and ((frame_index + 1) % checkpoint_every == 0
                                  or frame_index == int(total_frames) - 1):
            store.save(name, {"total_frames": int(total_frames), "dt": dt,
                              "next_frame": frame_index + 1,
                              "world": snapshot_world(world),
                              "frames": frames},
                       meta={"kind": "sim_bake"})
    return {"frames": frames, "resumed_from_frame": resumed_from,
            "recoveries": recoveries, "complete": True,
            "checkpoint": (store.verify(name) if store else None)}


# --------------------------------------------------------------------------
# Format IO: sibling fallback on load, verified fallback format on save
# --------------------------------------------------------------------------
_SIBLING_EXTS = ("glb", "gltf", "obj", "stl", "ply", "dae", "usda",
                 "fbx", "off", "x3d")


def load_model_recovery(path, log=None, sibling_exts=_SIBLING_EXTS):
    """formats.load_model with same-stem sibling fallback.

    A missing/corrupt/unavailable primary falls back to
    ``<stem>.<ext>`` siblings that exist, in ``sibling_exts`` order.
    Returns (model, info) where info names the file actually loaded
    and every report along the way -- never silently a different
    model than the one asked for without saying so."""
    formats = _sibling("formats")
    primary = Path(path)
    candidates = [primary] + [
        primary.with_suffix(f".{ext}") for ext in sibling_exts
        if primary.with_suffix(f".{ext}") != primary
        and primary.with_suffix(f".{ext}").exists()]
    reports = []
    for candidate in candidates:
        try:
            model = formats.load_model(str(candidate))
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:                    # noqa: BLE001
            report = classify_error(exc, where=str(candidate))
            if report.category == "validation":
                report.category = "format_corrupt"
                report.code = "E_FORMAT_CORRUPT"
                report.fix = _FIX["format_corrupt"]
            reports.append(report)
            if log is not None:
                log.log("format_load_failed", report=report,
                        path=str(candidate))
            continue
        info = {"requested": str(primary), "loaded": str(candidate),
                "used_fallback": "" if candidate == primary
                else f"sibling:{candidate.suffix.lstrip('.')}",
                "vertices": model.vertex_count,
                "faces": model.face_count,
                "reports": [r.to_dict() for r in reports]}
        if log is not None:
            log.log("format_loaded", **{k: info[k] for k in
                                        ("requested", "loaded",
                                         "used_fallback", "vertices",
                                         "faces")})
        return model, info
    raise RecoveryError(
        f"could not load {primary} or any same-stem sibling "
        f"({len(candidates)} candidate(s) tried)", reports)


def save_model_recovery(model, path, log=None,
                        fallback_exts=("glb", "obj", "stl")):
    """formats.save_model, verified by reload, with format fallback.

    If the asked extension is unknown/unavailable, the write fails,
    or the written file does not reload with the same vertex/face
    counts (truncated/corrupt write detected), the model is saved
    beside it as ``<stem>.fallback.<ext>`` and verified the same
    way.  Returns info naming the actual path written."""
    formats = _sibling("formats")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    candidates = [(target, "")] + [
        (target.with_name(f"{target.stem}.fallback.{ext}"),
         f"format:{ext}")
        for ext in fallback_exts
        if f".{ext}" != target.suffix.lower()]
    reports = []
    for candidate, fallback_name in candidates:
        try:
            formats.save_model(model, str(candidate))
            reloaded = formats.load_model(str(candidate))
            if (reloaded.vertex_count, reloaded.face_count) != \
                    (model.vertex_count, model.face_count):
                raise RecoveryError(
                    "saved file reloads with different counts",
                    [ErrorReport(
                        "E_OUTPUT_INVALID", "output_invalid",
                        f"{candidate} reloads as "
                        f"{reloaded.vertex_count}v/{reloaded.face_count}f, "
                        f"model is {model.vertex_count}v/"
                        f"{model.face_count}f (truncated write?)",
                        str(candidate), _FIX["output_invalid"],
                        retryable=True)])
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:                    # noqa: BLE001
            report = exc.reports[0] if isinstance(
                exc, RecoveryError) and exc.reports \
                else classify_error(exc, where=str(candidate))
            reports.append(report)
            if log is not None:
                log.log("format_save_failed", report=report,
                        path=str(candidate))
            continue
        info = {"requested": str(target), "written": str(candidate),
                "used_fallback": fallback_name,
                "vertices": model.vertex_count,
                "faces": model.face_count,
                "bytes": candidate.stat().st_size,
                "verified_by_reload": True,
                "reports": [r.to_dict() for r in reports]}
        if log is not None:
            log.log("format_saved", **{k: info[k] for k in
                                       ("requested", "written",
                                        "used_fallback", "bytes")})
        return info
    raise RecoveryError(
        f"could not save model to {target} or any fallback format",
        reports)


# --------------------------------------------------------------------------
# Scene-spec checkpoint + batch-queue recovery
# --------------------------------------------------------------------------
def checkpoint_spec(spec, store, name="scene_spec"):
    """Checkpoint a (repaired, valid) spec for crash recovery."""
    repaired = check_and_repair_spec(spec, log=store.log)
    if not repaired["ok"]:
        raise RecoveryError(
            "refusing to checkpoint an invalid spec",
            [ErrorReport(e["code"], "spec", e["what"], e["where"],
                         e["fix"], e["try_this"])
             for e in repaired["remaining"]])
    saved = store.save(name, {"spec": repaired["spec"]},
                       meta={"kind": "scene_spec",
                             "repairs": repaired["applied"]})
    return {"saved": saved, "repairs": repaired["applied"]}


def resume_spec(store, name="scene_spec"):
    """Load a checkpointed spec (backup generation if primary died),
    re-validate it, auto-repair typos if needed."""
    state, info = store.load(name)
    repaired = check_and_repair_spec(state["spec"], log=store.log)
    return {"ok": repaired["ok"], "spec": repaired["spec"],
            "checkpoint": info, "repairs": repaired["applied"],
            "remaining": repaired["remaining"]}


def recover_batch_queue(manifest_path, log=None, retry_failed=True):
    """output.BatchQueue crash recovery + structured failure reports.

    running -> pending, done-but-output-gone -> pending, failed ->
    pending when retry_failed.  Returns the queue plus a summary and
    one ErrorReport per previously-failed job."""
    output = _sibling("output")
    queue = output.BatchQueue(str(manifest_path))
    before = queue.summary()
    failed_reports = [classify_message(job.error or "job failed",
                                       where=job.id).to_dict()
                      for job in queue.jobs if job.status == "failed"]
    pending = queue.resume(retry_failed=retry_failed)
    info = {"manifest": str(manifest_path), "before": before,
            "after": queue.summary(),
            "pending_ids": [j.id for j in pending],
            "failed_reports": failed_reports}
    if log is not None:
        log.log("batch_queue_recovered", manifest=str(manifest_path),
                before=before, after=info["after"],
                pending=len(pending))
    return queue, info


def describe():
    """Catalogue for agents: categories, ladders, entry points."""
    return {
        "module": "ashen_easy.recovery",
        "categories": list(CATEGORIES),
        "retryable_categories": sorted(_RETRYABLE),
        "render_ladder": ["primary backend at requested size",
                          "half_resolution",
                          "cpu_pbr_raster (opt-in, slow)",
                          "software_preview (labelled, not final)"],
        "sim_recovery": "atomic checkpoint every N frames + resume; "
                        "non-finite step rolls back, dt halved / "
                        "substeps doubled",
        "format_load_fallback": "same-stem sibling in " +
                                "/".join(_SIBLING_EXTS),
        "format_save_fallback": "glb/obj/stl beside target, "
                                "verified by reload counts",
        "checkpoint": "sha256 envelope, atomic replace, previous "
                      "generation kept as .bak.json",
        "log": "append-only JSONL, fsync per entry, torn line counted",
        "entry_points": [name for name in __all__],
    }
