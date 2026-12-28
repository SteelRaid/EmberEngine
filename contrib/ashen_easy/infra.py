"""Wave26 INFRA: scheduler, job queue, resources, cache, assets, plugin
events, structured logging, sandbox execution, deterministic mode.

One facade wires the pieces together (and to what already exists -- the
phase-6 plugin loader in ``plugins.py``, ``assets.AssetLibrary`` and
``disk_cache.spec_key``; nothing here re-implements those)::

    from ashen_easy.infra import Infra
    infra = Infra(workers=4, memory_mb=2048, cache_dir="cache/infra")
    job = infra.jobs.submit(render_frame, 12, priority=10, name="frame12")
    infra.scheduler.every(60, autosave, name="autosave")
    data = infra.cache.get_or_compute("hdri:sunset", load_hdri, tags=["hdri"])
    with infra.assets.acquire("chair.obj") as asset: ...
    infra.events.on("job_finished", lambda e: print(e["name"]))
    result = infra.sandbox.run("result = sum(range(n))", {"n": 100})
    with infra.deterministic(seed=7): ...   # seeded, single-order, virtual clock

Honest limits: sandbox = isolated subprocess + rlimits + scrubbed env +
timeout, NOT a security boundary against hostile native code (no seccomp /
namespaces); deterministic mode cannot fix PYTHONHASHSEED of an already
running interpreter (it reports it) nor make inherently racy user code
deterministic -- it pins seeds, ordering and clocks for code that uses
them.  Resource budgets are accounting enforced at acquire time, not OS
cgroups (the sandbox does apply real rlimits to its child).
"""
from __future__ import annotations

import contextvars
import hashlib
import heapq
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "InfraError", "QueueFull", "ResourceExhausted", "SandboxError",
    "VirtualClock", "StructuredLogger", "get_logger", "log_context",
    "PluginEventBus", "ResourceManager", "CacheManager", "Job", "JobQueue",
    "Scheduler", "AssetManager", "Sandbox", "DeterministicMode",
    "fingerprint", "deterministic_id", "Infra", "self_test",
]

LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}


class InfraError(RuntimeError):
    pass


class QueueFull(InfraError):
    pass


class ResourceExhausted(InfraError):
    pass


class SandboxError(InfraError):
    pass


def _canonical_default(obj):
    if isinstance(obj, (set, frozenset)):
        return {"__set__": sorted((_canonical(v) for v in obj))}
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": bytes(obj).hex()}
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=_canonical_default)


def fingerprint(obj):
    """Stable SHA-256 of canonical JSON (dict order never matters)."""
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def deterministic_id(*parts, length=16):
    return fingerprint(list(parts))[:length]


class VirtualClock:
    """Manually advanced clock: scheduling tests/deterministic runs never
    sleep in real time."""

    def __init__(self, start=0.0):
        self._t = float(start)
        self._lock = threading.Lock()

    def now(self):
        with self._lock:
            return self._t

    __call__ = now

    def advance(self, seconds):
        if seconds < 0:
            raise InfraError("virtual clock cannot go backwards")
        with self._lock:
            self._t += float(seconds)
            return self._t


# ---------------------------------------------------------------- logging
_log_ctx = contextvars.ContextVar("ashen_log_ctx", default=None)


@contextmanager
def log_context(**fields):
    token = _log_ctx.set({**(_log_ctx.get() or {}), **fields})
    try:
        yield
    finally:
        _log_ctx.reset(token)


class StructuredLogger:
    """JSON-lines logger: every record is one dict {ts, level, logger,
    event, ...fields, ...context}.  Memory ring buffer (queryable) plus
    optional file sink with size rotation.  Never raises into caller code
    for unserialisable fields (they are repr'd)."""

    def __init__(self, name="ashen.infra", level="info", file=None,
                 max_records=1000, max_bytes=1_000_000, clock=None):
        if level not in LEVELS:
            raise InfraError(f"unknown log level {level!r}")
        self.name, self.level = name, LEVELS[level]
        self.file = Path(file) if file else None
        self.max_bytes = int(max_bytes)
        self._clock = clock or time.time
        self._records = deque(maxlen=int(max_records))
        self._lock = threading.Lock()
        self.counts = {k: 0 for k in LEVELS}
        self.dropped_below_level = 0
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)

    def log(self, level, event, **fields):
        if level not in LEVELS:
            raise InfraError(f"unknown log level {level!r}")
        if LEVELS[level] < self.level:
            with self._lock:
                self.dropped_below_level += 1
            return None
        rec = dict(_log_ctx.get() or {})
        for k, v in fields.items():
            try:
                json.dumps(v)
                rec[k] = v
            except (TypeError, ValueError):
                rec[k] = repr(v)
        # core fields always win: context/fields cannot forge ts/level/event
        rec.update({"ts": self._clock(), "level": level,
                    "logger": self.name, "event": str(event)})
        line = _canonical(rec)
        with self._lock:
            self._records.append(rec)
            self.counts[level] += 1
            if self.file:
                if (self.file.exists()
                        and self.file.stat().st_size + len(line) > self.max_bytes):
                    os.replace(self.file, self.file.with_suffix(
                        self.file.suffix + ".1"))
                with open(self.file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        return rec

    def debug(self, event, **f):
        return self.log("debug", event, **f)

    def info(self, event, **f):
        return self.log("info", event, **f)

    def warning(self, event, **f):
        return self.log("warning", event, **f)

    def error(self, event, **f):
        return self.log("error", event, **f)

    @contextmanager
    def timer(self, event, **fields):
        t0 = time.perf_counter()
        try:
            yield
        except Exception as exc:
            self.error(event, ok=False, error=f"{type(exc).__name__}: {exc}",
                       ms=round((time.perf_counter() - t0) * 1000, 3), **fields)
            raise
        self.info(event, ok=True,
                  ms=round((time.perf_counter() - t0) * 1000, 3), **fields)

    def query(self, level=None, event=None, contains=None):
        with self._lock:
            out = list(self._records)
        if level:
            out = [r for r in out if LEVELS[r["level"]] >= LEVELS[level]]
        if event:
            out = [r for r in out if r["event"] == event]
        if contains:
            out = [r for r in out if contains in _canonical(r)]
        return out

    def stats(self):
        with self._lock:
            return {"counts": dict(self.counts), "buffered": len(self._records),
                    "dropped_below_level": self.dropped_below_level,
                    "file": str(self.file) if self.file else None}


_LOGGERS = {}


def get_logger(name="ashen.infra", **kw):
    if name not in _LOGGERS or kw:
        _LOGGERS[name] = StructuredLogger(name, **kw)
    return _LOGGERS[name]


# ------------------------------------------------------------- plugin events
class PluginEventBus:
    """Typed event layer ON TOP of plugins.PluginManager (phase-6 loader):
    priority listeners, once-listeners, ``*`` wildcard, error isolation,
    bounded history + replay.  emit() also forwards to the manager's hooks
    so real plugins receive infra events (job_finished, cache_evicted...)
    through the existing register_hook path -- no second loader."""

    EVENTS = ("job_submitted", "job_started", "job_finished", "job_failed",
              "job_cancelled", "schedule_fired", "cache_hit", "cache_miss",
              "cache_evicted", "asset_acquired", "asset_released",
              "asset_reloaded", "resource_acquired", "resource_released",
              "sandbox_run", "deterministic_entered")

    def __init__(self, manager=None, history=500, logger=None):
        self.manager = manager
        self.logger = logger
        self._listeners = {}          # event -> [(priority, seq, fn, once)]
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._history = deque(maxlen=int(history))
        self.emitted = 0
        self.listener_errors = 0
        self.plugin_errors = 0

    def on(self, event, fn, priority=0, once=False):
        if not callable(fn):
            raise InfraError(f"listener for {event!r} is not callable")
        with self._lock:
            self._listeners.setdefault(event, []).append(
                (-int(priority), next(self._seq), fn, bool(once)))
            self._listeners[event].sort(key=lambda t: (t[0], t[1]))
        return fn

    def once(self, event, fn, priority=0):
        return self.on(event, fn, priority=priority, once=True)

    def off(self, event, fn):
        with self._lock:
            before = len(self._listeners.get(event, []))
            self._listeners[event] = [t for t in self._listeners.get(event, [])
                                      if t[2] is not fn]
            return before - len(self._listeners[event])

    def emit(self, event, **payload):
        record = {"event": event, **payload}
        with self._lock:
            self.emitted += 1
            self._history.append(record)
            listeners = (list(self._listeners.get(event, []))
                         + list(self._listeners.get("*", [])))
            listeners.sort(key=lambda t: (t[0], t[1]))
            for name in (event, "*"):
                self._listeners[name] = [t for t in self._listeners.get(name, [])
                                         if not t[3]]
        results = []
        for _prio, _seq, fn, _once in listeners:
            try:
                results.append({"ok": True, "result": fn(record)})
            except Exception as exc:  # isolated, reported, never blocks rest
                self.listener_errors += 1
                results.append({"ok": False,
                                "error": f"{type(exc).__name__}: {exc}"})
        plugin_results = []
        if self.manager is not None:
            try:
                plugin_results = self.manager.emit(event, record) or []
            except Exception as exc:  # a raising manager must not kill callers/workers
                self.plugin_errors += 1
                plugin_results = [{"ok": False,
                                   "error": f"{type(exc).__name__}: {exc}"}]
        if self.logger:
            self.logger.debug("plugin_event", name=event,
                              listeners=len(listeners),
                              plugin_listeners=len(plugin_results))
        return {"event": event, "listeners": results,
                "plugins": plugin_results}

    def history(self, event=None):
        with self._lock:
            out = list(self._history)
        return [r for r in out if event is None or r["event"] == event]

    def replay(self, fn, event=None):
        records = self.history(event)
        for rec in records:
            fn(rec)
        return len(records)

    def stats(self):
        with self._lock:
            return {"emitted": self.emitted,
                    "listener_errors": self.listener_errors,
                    "plugin_errors": self.plugin_errors,
                    "listeners": {k: len(v) for k, v in self._listeners.items()},
                    "history": len(self._history),
                    "bridged_to_plugin_manager": self.manager is not None}


# ---------------------------------------------------------------- resources
class ResourceManager:
    """Named capacity pools (cpu slots, memory MB, gpu, ...) with leases.
    Acquire is all-or-nothing across pools, FIFO-fair when waiting, and
    refuses (never silently overcommits) past capacity."""

    def __init__(self, pools=None, events=None, logger=None):
        self._capacity = dict(pools or {"cpu": os.cpu_count() or 1,
                                        "memory_mb": 4096})
        for k, v in self._capacity.items():
            if v <= 0:
                raise InfraError(f"pool {k!r} capacity must be > 0")
        self._used = {k: 0 for k in self._capacity}
        self._cond = threading.Condition()
        self._waiters = deque()
        self._leases = {}
        self._seq = itertools.count(1)
        self.events, self.logger = events, logger
        self.peak = dict(self._used)
        self.grants = self.denials = self.waits = 0

    def _fits(self, needs):
        return all(self._used[k] + v <= self._capacity[k]
                   for k, v in needs.items())

    def _validate(self, needs):
        for k, v in needs.items():
            if k not in self._capacity:
                raise InfraError(f"unknown resource pool {k!r}; "
                                 f"have {sorted(self._capacity)}")
            if v <= 0:
                raise InfraError(f"need for {k!r} must be > 0")
            if v > self._capacity[k]:
                raise ResourceExhausted(
                    f"{k}: need {v} > capacity {self._capacity[k]} (never fits)")

    def acquire(self, needs=None, timeout=None, owner=""):
        needs = dict(needs or {"cpu": 1})
        self._validate(needs)
        ticket = object()
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            self._waiters.append(ticket)
            try:
                while True:
                    head = self._waiters[0] is ticket
                    if head and self._fits(needs):
                        break
                    if timeout is not None and timeout <= 0:
                        self.denials += 1
                        raise ResourceExhausted(
                            f"no capacity for {needs}; used={self._used}")
                    remaining = (None if deadline is None
                                 else deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        self.denials += 1
                        raise ResourceExhausted(
                            f"timed out waiting for {needs}; used={self._used}")
                    self.waits += 1
                    self._cond.wait(remaining)
            finally:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    self._cond.notify_all()
            lease_id = next(self._seq)
            for k, v in needs.items():
                self._used[k] += v
                self.peak[k] = max(self.peak[k], self._used[k])
            self._leases[lease_id] = {"needs": needs, "owner": owner}
            self.grants += 1
        if self.events:
            self.events.emit("resource_acquired", lease=lease_id,
                             needs=needs, owner=owner)
        return _Lease(self, lease_id)

    def release(self, lease_id):
        with self._cond:
            lease = self._leases.pop(lease_id, None)
            if lease is None:
                raise InfraError(f"unknown/released lease {lease_id}")
            for k, v in lease["needs"].items():
                self._used[k] -= v
            self._cond.notify_all()
        if self.events:
            self.events.emit("resource_released", lease=lease_id,
                             needs=lease["needs"], owner=lease["owner"])
        return lease

    @contextmanager
    def hold(self, needs=None, timeout=None, owner=""):
        lease = self.acquire(needs, timeout=timeout, owner=owner)
        try:
            yield lease
        finally:
            lease.release()

    def stats(self):
        with self._cond:
            return {"capacity": dict(self._capacity), "used": dict(self._used),
                    "peak": dict(self.peak), "active_leases": len(self._leases),
                    "waiters": len(self._waiters), "grants": self.grants,
                    "denials": self.denials, "waits": self.waits}


class _Lease:
    def __init__(self, mgr, lease_id):
        self._mgr, self.id, self._released = mgr, lease_id, False

    def release(self):
        if not self._released:
            self._released = True
            return self._mgr.release(self.id)
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


# -------------------------------------------------------------------- cache
class CacheManager:
    """Two-tier cache: byte-budgeted LRU memory tier (TTL, tags) over an
    optional disk tier (JSON, atomic write, keyed via disk_cache.spec_key).
    get_or_compute is stampede-safe: concurrent misses for one key run the
    producer once."""

    def __init__(self, max_bytes=64 * 1024 * 1024, disk_dir=None,
                 default_ttl=None, events=None, logger=None, clock=None):
        self.max_bytes = int(max_bytes)
        self.disk_dir = Path(disk_dir) if disk_dir else None
        if self.disk_dir:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl
        self.events, self.logger = events, logger
        self._clock = clock or time.monotonic
        self._mem = OrderedDict()      # key -> {value, bytes, expires, tags}
        self._bytes = 0
        self._lock = threading.Lock()
        self._key_locks = {}   # key -> [lock, refcount]
        self._tmp_seq = itertools.count()
        self.hits = self.misses = self.disk_hits = 0
        self.evictions = self.expirations = self.computes = 0

    @staticmethod
    def _size(value):
        return len(_canonical(value).encode())

    def _disk_path(self, key):
        from .disk_cache import spec_key
        return self.disk_dir / (spec_key({"cache_key": key}) + ".json")

    def _expired(self, entry):
        return entry["expires"] is not None and self._clock() >= entry["expires"]

    def put(self, key, value, ttl=None, tags=(), _expires=None,
            _write_disk=True):
        size = self._size(value)
        if size > self.max_bytes:
            raise InfraError(f"value for {key!r} is {size}B > cache budget "
                             f"{self.max_bytes}B")
        ttl = self.default_ttl if ttl is None else ttl
        evicted = []
        with self._lock:
            old = self._mem.pop(key, None)
            if old:
                self._bytes -= old["bytes"]
            while self._bytes + size > self.max_bytes and self._mem:
                evict_key, evict = self._mem.popitem(last=False)
                self._bytes -= evict["bytes"]
                self.evictions += 1
                evicted.append((evict_key, evict["bytes"]))
            expires = _expires if _expires is not None else (
                None if ttl is None else self._clock() + ttl)
            self._mem[key] = {"value": value, "bytes": size, "tags": set(tags),
                              "expires": expires}
            self._bytes += size
        if self.events:
            for evict_key, evict_bytes in evicted:
                self.events.emit("cache_evicted", key=evict_key,
                                 bytes=evict_bytes)
        if self.disk_dir and _write_disk:
            path = self._disk_path(key)
            tmp = path.with_suffix(
                f".tmp{os.getpid()}.{threading.get_ident()}."
                f"{next(self._tmp_seq)}")
            # expiry in both clock domain (virtual/monotonic, same process)
            # and wall time (survives restart); either passing = expired
            wall_exp = (None if expires is None else
                        time.time() + max(0.0, expires - self._clock()))
            try:
                tmp.write_text(_canonical(
                    {"key": key, "value": value, "tags": sorted(tags),
                     "expires_clock": expires, "expires_wall": wall_exp}))
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        return value

    def get(self, key, default=None):
        with self._lock:
            entry = self._mem.get(key)
            if entry is not None and self._expired(entry):
                self._bytes -= entry["bytes"]
                del self._mem[key]
                self.expirations += 1
                entry = None
            if entry is not None:
                self._mem.move_to_end(key)
                self.hits += 1
                value = entry["value"]
                hit = True
            else:
                hit, value = False, default
        if hit:
            if self.events:
                self.events.emit("cache_hit", key=key, tier="memory")
            return value
        if self.disk_dir:
            path = self._disk_path(key)
            if path.is_file():
                try:
                    data = json.loads(path.read_text())
                    if data.get("key") == key:
                        exp_c, exp_w = (data.get("expires_clock"),
                                        data.get("expires_wall"))
                        if ((exp_c is not None and self._clock() >= exp_c)
                                or (exp_w is not None
                                    and time.time() >= exp_w)):
                            path.unlink(missing_ok=True)
                            with self._lock:
                                self.expirations += 1
                        else:
                            with self._lock:
                                self.disk_hits += 1
                            self.put(key, data["value"],
                                     tags=data.get("tags", ()),
                                     _expires=exp_c, _write_disk=False)
                            if self.events:
                                self.events.emit("cache_hit", key=key,
                                                 tier="disk")
                            return data["value"]
                except (ValueError, OSError):
                    pass          # corrupt disk entry = miss, never trusted
        with self._lock:
            self.misses += 1
        if self.events:
            self.events.emit("cache_miss", key=key)
        return default

    def get_or_compute(self, key, producer, ttl=None, tags=()):
        sentinel = object()
        value = self.get(key, sentinel)
        if value is not sentinel:
            return value
        with self._lock:
            entry = self._key_locks.setdefault(key, [threading.Lock(), 0])
            entry[1] += 1
            lock = entry[0]
        try:
            with lock:                   # stampede guard per key
                value = self.get(key, sentinel)
                if value is not sentinel:
                    return value
                with self._lock:
                    self.computes += 1
                value = producer()
                return self.put(key, value, ttl=ttl, tags=tags)
        finally:
            with self._lock:
                entry[1] -= 1
                if entry[1] <= 0 and self._key_locks.get(key) is entry:
                    del self._key_locks[key]

    def invalidate(self, key=None, tag=None, prefix=None):
        removed = []
        with self._lock:
            for k in list(self._mem):
                entry = self._mem[k]
                if ((key is not None and k == key)
                        or (tag is not None and tag in entry["tags"])
                        or (prefix is not None and k.startswith(prefix))):
                    self._bytes -= entry["bytes"]
                    del self._mem[k]
                    removed.append(k)
        if self.disk_dir:
            for k in removed:
                self._disk_path(k).unlink(missing_ok=True)
            # cold entries live only on disk: scan them too, or a later
            # get() resurrects an invalidated tag/prefix/key
            for p in self.disk_dir.glob("*.json"):
                try:
                    data = json.loads(p.read_text())
                except (ValueError, OSError):
                    continue
                k = data.get("key")
                if not isinstance(k, str) or k in removed:
                    continue
                if ((key is not None and k == key)
                        or (tag is not None and tag in data.get("tags", []))
                        or (prefix is not None and k.startswith(prefix))):
                    p.unlink(missing_ok=True)
                    removed.append(k)
        return removed

    def clear(self):
        with self._lock:
            n = len(self._mem)
            self._mem.clear()
            self._bytes = 0
        if self.disk_dir:
            for p in self.disk_dir.glob("*.json"):
                p.unlink(missing_ok=True)
        return n

    def stats(self):
        with self._lock:
            return {"entries": len(self._mem), "bytes": self._bytes,
                    "max_bytes": self.max_bytes, "hits": self.hits,
                    "misses": self.misses, "disk_hits": self.disk_hits,
                    "evictions": self.evictions,
                    "expirations": self.expirations, "computes": self.computes,
                    "disk_dir": str(self.disk_dir) if self.disk_dir else None}


# ---------------------------------------------------------------- job queue
@dataclass
class Job:
    id: int
    name: str
    fn: object = field(repr=False)
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    priority: int = 0
    retries: int = 0
    needs: dict = None
    tags: tuple = ()
    status: str = "queued"     # queued|running|done|failed|cancelled
    result: object = None
    error: str = None
    attempts: int = 0
    submitted_at: float = 0.0
    started_at: float = None
    finished_at: float = None
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise TimeoutError(f"job {self.id} ({self.name}) not done "
                               f"in {timeout}s; status={self.status}")
        if self.status == "failed":
            raise InfraError(f"job {self.id} ({self.name}) failed: {self.error}")
        if self.status == "cancelled":
            raise InfraError(f"job {self.id} ({self.name}) was cancelled")
        return self.result

    def info(self):
        return {"id": self.id, "name": self.name, "status": self.status,
                "priority": self.priority, "attempts": self.attempts,
                "error": self.error, "tags": list(self.tags),
                "seconds": (None if self.finished_at is None
                            or self.started_at is None
                            else round(self.finished_at - self.started_at, 4))}


class JobQueue:
    """Priority job queue over a worker pool.  Higher priority first, FIFO
    within a priority.  Bounded (QueueFull backpressure), cancellable while
    queued, retries, per-job resource lease, plugin events + structured
    logs.  ``deterministic=True``: no threads -- jobs run inline in exact
    priority/FIFO order when drain()ed (or immediately on submit)."""

    def __init__(self, workers=2, max_pending=1000, resources=None,
                 events=None, logger=None, deterministic=False,
                 max_history=1000):
        self.deterministic = bool(deterministic)
        self.workers = 0 if self.deterministic else max(1, int(workers))
        self.max_pending = int(max_pending)
        # Retained terminal jobs for get()/stats(); oldest pruned past
        # this (None = unbounded).  Callers holding the Job object keep
        # it alive regardless; only queue-side lookup expires.
        self.max_history = (None if max_history is None
                            else max(0, int(max_history)))
        self.resources, self.events, self.logger = resources, events, logger
        self._heap = []                # (-priority, seq, job)
        self._seq = itertools.count()
        self._ids = itertools.count(1)
        self._cond = threading.Condition()
        self._jobs = {}
        self._threads = []
        self._stopped = False
        self.submitted = self.completed = self.failed = self.cancelled = 0
        self._pending = 0
        for i in range(self.workers):
            t = threading.Thread(target=self._worker, daemon=True,
                                 name=f"ashen-job-{i}")
            t.start()
            self._threads.append(t)

    def submit(self, fn, *args, name=None, priority=0, retries=0,
               needs=None, tags=(), **kwargs):
        if not callable(fn):
            raise InfraError("job fn is not callable")
        with self._cond:
            if self._stopped:
                raise InfraError("job queue is shut down")
            if self._pending >= self.max_pending:
                raise QueueFull(f"{self._pending} pending >= max_pending "
                                f"{self.max_pending}")
            job = Job(id=next(self._ids),
                      name=name or getattr(fn, "__name__", "job"),
                      fn=fn, args=args, kwargs=kwargs,
                      priority=int(priority), retries=int(retries),
                      needs=needs, tags=tuple(tags),
                      submitted_at=time.monotonic())
            self._jobs[job.id] = job
            heapq.heappush(self._heap, (-job.priority, next(self._seq), job))
            self.submitted += 1
            self._pending += 1
            self._cond.notify()
        self._emit("job_submitted", id=job.id, name=job.name,
                   priority=job.priority)
        if self.logger:
            self.logger.debug("job_submitted", job=job.id, name=job.name)
        return job

    def _prune_history(self):   # caller holds _cond
        if self.max_history is None:
            return
        terminal = [j for j in self._jobs.values()
                    if j.status in ("done", "failed", "cancelled")]
        for job in terminal[:max(0, len(terminal) - self.max_history)]:
            del self._jobs[job.id]

    def _emit(self, event, **payload):
        if self.events:
            try:
                self.events.emit(event, **payload)
            except Exception:  # events must never break jobs/workers
                pass

    def _pop(self):   # caller holds _cond (worker/drain) or is sole thread
        while self._heap:
            _p, _s, job = heapq.heappop(self._heap)
            if job.status == "queued":
                self._pending -= 1
                return job
        return None

    def _run(self, job):
        job.status = "running"
        job.started_at = time.monotonic()
        self._emit("job_started", id=job.id, name=job.name)
        lease = None
        try:
            if self.resources is not None and job.needs:
                lease = self.resources.acquire(job.needs, owner=job.name)
            while True:
                job.attempts += 1
                try:
                    with log_context(job=job.id, job_name=job.name):
                        job.result = job.fn(*job.args, **job.kwargs)
                    break
                except Exception:
                    if job.attempts > job.retries:
                        raise
            job.status = "done"
            self.completed += 1
        except Exception as exc:  # noqa: BLE001 - recorded on the job
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            self.failed += 1
        finally:
            if lease is not None:
                lease.release()
            job.finished_at = time.monotonic()
            job._done.set()
        with self._cond:
            self._prune_history()
        event = "job_finished" if job.status == "done" else "job_failed"
        self._emit(event, id=job.id, name=job.name,
                   attempts=job.attempts, error=job.error)
        if self.logger:
            self.logger.log("info" if job.status == "done" else "error",
                            event, job=job.id, name=job.name,
                            attempts=job.attempts, error=job.error)
        return job

    def _worker(self):
        while True:
            with self._cond:
                while not self._heap and not self._stopped:
                    self._cond.wait()
                if self._stopped and not self._heap:
                    return
                job = self._pop()
            if job is not None:
                try:
                    self._run(job)
                except Exception:  # worker must survive any job/event fault
                    if not job._done.is_set():
                        job.status, job.error = "failed", "worker fault"
                        job.finished_at = time.monotonic()
                        job._done.set()

    def drain(self, timeout=None):
        """Run/wait until no queued or running jobs.  Deterministic mode
        executes inline in priority/FIFO order here."""
        deadline = None if timeout is None else time.monotonic() + timeout
        if self.deterministic:
            order = []
            while True:
                with self._cond:
                    job = self._pop()
                if job is None:
                    return order
                self._run(job)
                order.append(job.id)
        with self._cond:
            snapshot = [j.id for j in self._jobs.values()
                        if j.status in ("queued", "running")]
        while True:
            with self._cond:
                active = [j for j in self._jobs.values()
                          if j.status in ("queued", "running")]
            if not active:
                return snapshot
            remaining = (None if deadline is None
                         else deadline - time.monotonic())
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"drain timed out; active="
                                   f"{[j.id for j in active]}")
            for job in active:
                job._done.wait(min(remaining or 0.05, 0.05))

    def cancel(self, job_id):
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                raise InfraError(f"no job {job_id}")
            if job.status != "queued":
                return False
            job.status = "cancelled"
            self._pending -= 1
            job.finished_at = time.monotonic()
            job._done.set()
            self.cancelled += 1
            self._prune_history()
        self._emit("job_cancelled", id=job.id, name=job.name)
        return True

    def get(self, job_id):
        job = self._jobs.get(job_id)
        if job is None:
            raise InfraError(f"no job {job_id}")
        return job

    def map(self, fn, items, **kw):
        jobs = [self.submit(fn, item, **kw) for item in items]
        if self.deterministic:
            self.drain()
        return [j.wait() for j in jobs]

    def shutdown(self, wait=True):
        if wait:
            self.drain()       # deterministic too: queued jobs must finish
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if not wait and self.deterministic:
            # no workers will ever run these: cancel so wait() cannot hang
            with self._cond:
                queued = [j for j in self._jobs.values()
                          if j.status == "queued"]
            for job in queued:
                self.cancel(job.id)
        for t in self._threads:
            t.join(timeout=2)
        self._threads = []

    def stats(self):
        with self._cond:
            by_status = {}
            for j in self._jobs.values():
                by_status[j.status] = by_status.get(j.status, 0) + 1
            return {"workers": self.workers, "deterministic": self.deterministic,
                    "submitted": self.submitted, "completed": self.completed,
                    "failed": self.failed, "cancelled": self.cancelled,
                    "by_status": by_status, "max_pending": self.max_pending,
                    "retained": len(self._jobs),
                    "max_history": self.max_history}


# ---------------------------------------------------------------- scheduler
@dataclass
class _Task:
    name: str
    fn: object = field(repr=False)
    interval: float = None       # None = one-shot
    next_run: float = 0.0
    priority: int = 0
    depends_on: tuple = ()
    retries: int = 0
    enabled: bool = True
    runs: int = 0
    failures: int = 0
    last_error: str = None
    last_run: float = None


class Scheduler:
    """Interval/one-shot scheduler with dependency ordering.  Driven by an
    injectable clock (VirtualClock for deterministic tests); run_due()
    fires everything due, dependencies first (cycle = error at add time).
    Optionally dispatches through a JobQueue instead of inline."""

    def __init__(self, clock=None, jobs=None, events=None, logger=None):
        self._clock = clock or time.monotonic
        self.jobs, self.events, self.logger = jobs, events, logger
        self._tasks = {}
        self.fired = 0

    def _now(self):
        return self._clock.now() if isinstance(self._clock, VirtualClock) \
            else self._clock()

    def add(self, name, fn, every=None, delay=0.0, at=None, priority=0,
            depends_on=(), retries=0):
        if name in self._tasks:
            raise InfraError(f"task {name!r} already scheduled")
        if every is not None and every <= 0:
            raise InfraError("every must be > 0")
        if name in depends_on:
            raise InfraError(f"task {name!r} depends on itself")
        task = _Task(name=name, fn=fn, interval=every, priority=int(priority),
                     depends_on=tuple(depends_on), retries=int(retries),
                     next_run=(float(at) if at is not None
                               else self._now() + float(delay)))
        # cycle check: DFS from the new task through existing deps only
        stack, seen = list(task.depends_on), set()
        while stack:
            dep = stack.pop()
            if dep == name:
                raise InfraError(f"dependency cycle through {name!r}")
            if dep in seen or dep not in self._tasks:
                continue
            seen.add(dep)
            stack.extend(self._tasks[dep].depends_on)
        self._tasks[name] = task
        return task

    every = lambda self, seconds, fn, **kw: self.add(  # noqa: E731
        kw.pop("name", getattr(fn, "__name__", "task")), fn,
        every=seconds, **kw)

    def _order(self, tasks):
        by_name = {t.name: t for t in tasks}
        ordered, state = [], {}

        def visit(task, stack):
            mark = state.get(task.name)
            if mark == "done":
                return
            if mark == "open":
                raise InfraError("dependency cycle: "
                                 + " -> ".join(stack + [task.name]))
            state[task.name] = "open"
            for dep in task.depends_on:
                if dep in by_name:
                    visit(by_name[dep], stack + [task.name])
            state[task.name] = "done"
            ordered.append(task)

        for task in sorted(tasks, key=lambda t: (-t.priority, t.name)):
            visit(task, [])
        return ordered

    def due(self):
        now = self._now()
        return [t.name for t in self._order(
            [t for t in self._tasks.values()
             if t.enabled and t.next_run <= now])]

    def run_due(self):
        """Fire all due tasks (dependencies first). Returns run records.
        A failed dependency blocks its dependents this round (recorded,
        not silently run).  Interval tasks reschedule from their slot, so
        a late run_due catches up one firing, not a burst."""
        now = self._now()
        due = [t for t in self._tasks.values()
               if t.enabled and t.next_run <= now]
        records, failed, dispatched = [], set(), {}
        for task in self._order(due):
            for dep in task.depends_on:
                if dep in dispatched:  # job-dispatched dep: outcome decides
                    dep_job, dep_rec = dispatched.pop(dep)
                    if getattr(self.jobs, "deterministic", False):
                        self.jobs.drain()  # inline queue: run it, don't hang
                    try:
                        dep_job.wait()
                        dep_rec["ok"] = True
                    except Exception as exc:
                        dep_rec["ok"] = False
                        dep_rec["error"] = str(exc)
                        failed.add(dep)
                        dep_task = self._tasks.get(dep)
                        if dep_task is not None:
                            dep_task.failures += 1
                            dep_task.last_error = dep_job.error
            blocked = [d for d in task.depends_on if d in failed]
            if blocked:
                records.append({"name": task.name, "ok": False,
                                "skipped": True, "blocked_by": blocked})
                failed.add(task.name)
                continue
            if task.interval is None:
                task.enabled = False
            else:  # from its slot; skip missed slots, one firing not a burst
                slot = task.next_run
                task.next_run = slot + task.interval
                while task.next_run <= now:
                    task.next_run += task.interval
            task.last_run = now
            task.runs += 1
            self.fired += 1
            if self.events:
                self.events.emit("schedule_fired", name=task.name, at=now)
            if self.jobs is not None:
                job = self.jobs.submit(task.fn, name=task.name,
                                       priority=task.priority,
                                       retries=task.retries)
                rec = {"name": task.name, "ok": None,
                       "job": job.id, "at": now}
                records.append(rec)
                dispatched[task.name] = (job, rec)
                continue
            attempts, error = 0, None
            while attempts <= task.retries:
                attempts += 1
                try:
                    result = task.fn()
                    error = None
                    break
                except Exception as exc:  # noqa: BLE001 - recorded
                    error = f"{type(exc).__name__}: {exc}"
            if error:
                task.failures += 1
                task.last_error = error
                failed.add(task.name)
                records.append({"name": task.name, "ok": False,
                                "error": error, "attempts": attempts,
                                "at": now})
            else:
                records.append({"name": task.name, "ok": True,
                                "result": result, "attempts": attempts,
                                "at": now})
            if self.logger:
                self.logger.log("info" if not error else "error",
                                "schedule_fired", name=task.name,
                                ok=not error, error=error)
        return records

    def pause(self, name):
        self._get(name).enabled = False
        return name

    def resume(self, name, delay=0.0):
        task = self._get(name)
        task.enabled = True
        task.next_run = self._now() + delay
        return name

    def cancel(self, name):
        self._get(name)
        del self._tasks[name]
        return name

    def _get(self, name):
        if name not in self._tasks:
            raise InfraError(f"no task {name!r}; have {sorted(self._tasks)}")
        return self._tasks[name]

    def stats(self):
        return {"tasks": len(self._tasks), "fired": self.fired,
                "due": self.due(),
                "detail": {t.name: {"runs": t.runs, "failures": t.failures,
                                    "enabled": t.enabled,
                                    "next_run": t.next_run,
                                    "interval": t.interval,
                                    "last_error": t.last_error}
                           for t in self._tasks.values()}}


# ------------------------------------------------------------------- assets
class AssetManager:
    """Refcounted lazy loading over assets.AssetLibrary (existing catalog):
    acquire() loads (bytes + metadata + sha256) once, shares while held,
    unloads at refcount 0; check_reload() hot-reloads changed files;
    payloads go through CacheManager when given.  Missing file = error,
    or placeholder record when missing='placeholder'."""

    def __init__(self, library=None, root=None, cache=None, events=None,
                 logger=None, missing="error"):
        if missing not in ("error", "placeholder"):
            raise InfraError("missing must be 'error' or 'placeholder'")
        self.library = library
        if library is None and root is not None:
            from .assets import AssetLibrary
            self.library = AssetLibrary(root).scan(include_all=True)
        self.cache, self.events, self.logger = cache, events, logger
        self.missing = missing
        self._loaded = {}      # key -> {data, meta, refs, mtime, size, sha256}
        self._paths = {}       # key -> Path (direct registrations)
        self._lock = threading.Lock()
        self._load_locks = {}  # key -> [lock, waiters] (load outside _lock)
        self.loads = self.unloads = self.reloads = self.placeholders = 0

    def register(self, key, path):
        self._paths[str(key)] = Path(path)
        return str(key)

    def _resolve(self, key):
        if key in self._paths:
            return self._paths[key], {}
        if self.library is not None:
            asset = self.library.get(key)      # raises AssetError if absent
            path = Path(asset.path)
            if not path.is_absolute():
                path = self.library.root / path
            return path, {"type": getattr(asset, "type", None),
                          "name": getattr(asset, "name", key)}
        return Path(key), {}

    def _load(self, key):
        path, meta = self._resolve(key)
        if not path.is_file():
            if self.missing == "placeholder":
                with self._lock:
                    self.placeholders += 1
                return {"key": key, "path": str(path), "placeholder": True,
                        "data": b"", "size": 0, "sha256": None, **meta}
            raise InfraError(f"asset {key!r} not found at {path}")
        stat = path.stat()
        if self.cache is not None:
            cached = self.cache.get(f"asset:{key}:{stat.st_mtime_ns}:"
                                    f"{stat.st_size}")
            if cached is not None:
                data = bytes.fromhex(cached)
            else:
                data = path.read_bytes()
                self.cache.put(f"asset:{key}:{stat.st_mtime_ns}:"
                               f"{stat.st_size}", data.hex(), tags=["asset"])
        else:
            data = path.read_bytes()
        return {"key": key, "path": str(path), "placeholder": False,
                "data": data, "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "mtime": stat.st_mtime, **meta}

    @contextmanager
    def acquire(self, key):
        record = self.acquire_ref(key)
        try:
            yield record
        finally:
            self.release(key)

    def acquire_ref(self, key):
        key = str(key)
        while True:
            with self._lock:
                entry = self._loaded.get(key)
                if entry is not None:
                    entry["refs"] += 1
                    refs, record = entry["refs"], entry["record"]
                    break
                slot = self._load_locks.setdefault(
                    key, [threading.Lock(), 0])
                slot[1] += 1
            # Load under a per-key lock only: a slow disk for one key
            # blocks neither other keys nor release()/stats() (wave37 #8).
            try:
                with slot[0]:
                    with self._lock:
                        entry = self._loaded.get(key)
                    if entry is None:
                        record = self._load(key)
                        with self._lock:
                            entry = self._loaded.get(key)
                            if entry is None:
                                entry = {"record": record, "refs": 0}
                                self._loaded[key] = entry
                                self.loads += 1
            finally:
                with self._lock:
                    slot[1] -= 1
                    if slot[1] == 0:
                        self._load_locks.pop(key, None)
            # loop: take the ref under _lock (entry may have been
            # released to zero and dropped meanwhile -> reload cleanly)
        if self.events:
            self.events.emit("asset_acquired", key=key, refs=refs,
                             placeholder=record["placeholder"])
        return record

    def release(self, key):
        key = str(key)
        with self._lock:
            entry = self._loaded.get(key)
            if entry is None or entry["refs"] <= 0:
                raise InfraError(f"asset {key!r} released without acquire")
            entry["refs"] -= 1
            refs = entry["refs"]
            if refs == 0:
                del self._loaded[key]
                self.unloads += 1
        if self.events:
            self.events.emit("asset_released", key=key, refs=refs)
        return refs

    def check_reload(self):
        """Reload loaded assets whose file changed on disk. Returns keys."""
        changed = []
        with self._lock:
            keys = list(self._loaded)
        for key in keys:
            with self._lock:
                entry = self._loaded.get(key)
            if entry is None:
                continue
            path = Path(entry["record"]["path"])
            if path.is_file() and (entry["record"]["placeholder"]
                                   or path.stat().st_mtime
                                   != entry["record"]["mtime"]):
                fresh = self._load(key)
                with self._lock:
                    if key in self._loaded:
                        self._loaded[key]["record"] = fresh
                        self.reloads += 1
                        changed.append(key)
                if self.events:
                    self.events.emit("asset_reloaded", key=key,
                                     sha256=fresh["sha256"])
        return changed

    def stats(self):
        with self._lock:
            return {"loaded": len(self._loaded),
                    "refs": {k: v["refs"] for k, v in self._loaded.items()},
                    "bytes_loaded": sum(v["record"]["size"]
                                        for v in self._loaded.values()),
                    "loads": self.loads, "unloads": self.unloads,
                    "reloads": self.reloads, "placeholders": self.placeholders,
                    "library_assets": (len(self.library)
                                       if self.library is not None else None)}


# ------------------------------------------------------------------ sandbox
_SANDBOX_RUNNER = r"""
import json, sys
payload = json.load(sys.stdin)
g = {"__builtins__": __builtins__}
g.update(payload.get("inputs") or {})
try:
    exec(compile(payload["code"], "<sandbox>", "exec"), g)
    out = {"ok": True, "result": g.get("result")}
    json.dumps(out)
except Exception as exc:
    out = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)}
sys.stdout.write(json.dumps(out, default=repr))
"""


class Sandbox:
    """Run untrusted-ish Python snippets in an isolated subprocess:
    ``python -I`` (no user site / PYTHONPATH), scrubbed environment (only
    PATH + explicit allowlist -- secrets in the parent env never leak),
    temp cwd, stdin/stdout JSON, wall timeout with kill, and POSIX
    rlimits (CPU seconds, address space, file size, open files, no core).
    Snippet sets ``result``; inputs arrive as globals.  NOT a hostile-code
    security boundary (no seccomp/namespace) -- see module docstring."""

    def __init__(self, timeout=5.0, cpu_seconds=5, memory_mb=256,
                 max_file_mb=8, events=None, logger=None):
        self.timeout, self.cpu_seconds = float(timeout), int(cpu_seconds)
        self.memory_mb, self.max_file_mb = int(memory_mb), int(max_file_mb)
        self.events, self.logger = events, logger
        self.runs = self.timeouts = self.failures = 0

    def run(self, code, inputs=None, timeout=None, env_allow=()):
        timeout = self.timeout if timeout is None else float(timeout)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "PYTHONHASHSEED": "0", "LC_ALL": "C"}
        for key in env_allow:
            if key in os.environ:
                env[key] = os.environ[key]

        def limits():                      # preexec in child (POSIX)
            import resource
            resource.setrlimit(resource.RLIMIT_CPU,
                               (self.cpu_seconds, self.cpu_seconds + 1))
            mem = self.memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            fsize = self.max_file_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        try:
            payload = json.dumps({"code": code, "inputs": inputs or {}})
        except (TypeError, ValueError) as exc:
            self.runs += 1
            self.failures += 1
            out = {"ok": False, "seconds": 0.0,
                   "error": f"inputs not JSON-serialisable: {exc}"}
            self._report(out)
            return out
        self.runs += 1
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ashen-sandbox-") as cwd:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _SANDBOX_RUNNER],
                    input=payload,
                    capture_output=True, text=True, timeout=timeout,
                    env=env, cwd=cwd,
                    preexec_fn=limits if os.name == "posix" else None)
            except subprocess.TimeoutExpired:
                self.timeouts += 1
                self.failures += 1
                out = {"ok": False, "timeout": True,
                       "error": f"timed out after {timeout}s (killed)",
                       "seconds": round(time.perf_counter() - t0, 3)}
                self._report(out)
                return out
        seconds = round(time.perf_counter() - t0, 3)
        try:
            out = json.loads(proc.stdout)
        except ValueError:
            out = {"ok": False,
                   "error": f"child died rc={proc.returncode}: "
                            f"{proc.stderr.strip()[-300:]}"}
        out["seconds"] = seconds
        out["returncode"] = proc.returncode
        if not out.get("ok"):
            self.failures += 1
        self._report(out)
        return out

    def _report(self, out):
        if self.events:
            self.events.emit("sandbox_run", ok=bool(out.get("ok")),
                             seconds=out.get("seconds"))
        if self.logger:
            self.logger.log("info" if out.get("ok") else "warning",
                            "sandbox_run", ok=bool(out.get("ok")),
                            seconds=out.get("seconds"),
                            error=out.get("error"))

    def stats(self):
        return {"runs": self.runs, "timeouts": self.timeouts,
                "failures": self.failures, "timeout": self.timeout,
                "memory_mb": self.memory_mb, "cpu_seconds": self.cpu_seconds}


# ------------------------------------------------------------- deterministic
class DeterministicMode:
    """Pin every source of nondeterminism we control: random + (if present)
    numpy seeds, a VirtualClock, deterministic job ordering, sorted-key
    fingerprints.  Reports what it cannot pin (running interpreter's
    PYTHONHASHSEED) instead of pretending.  Restores prior RNG state."""

    def __init__(self, seed=0, events=None, logger=None):
        self.seed = int(seed)
        self.events, self.logger = events, logger
        self.clock = VirtualClock()
        self._saved = None
        self.active = False

    def __enter__(self):
        self._saved = random.getstate()
        random.seed(self.seed)
        self.numpy_seeded = False
        try:
            import numpy
            numpy.random.seed(self.seed % (2 ** 32))
            self.numpy_seeded = True
        except ImportError:
            pass
        self.active = True
        if self.events:
            self.events.emit("deterministic_entered", seed=self.seed)
        if self.logger:
            self.logger.info("deterministic_entered", seed=self.seed,
                             hashseed=self.hashseed())
        return self

    def __exit__(self, *exc):
        if self._saved is not None:
            random.setstate(self._saved)
        self.active = False
        return False

    @staticmethod
    def hashseed():
        return os.environ.get("PYTHONHASHSEED", "<random: set before start>")

    def rng(self, stream="main"):
        """Independent, reproducible stream per name (order-independent)."""
        return random.Random(deterministic_id(self.seed, stream))

    def sorted_items(self, mapping):
        return [(k, mapping[k]) for k in sorted(mapping, key=str)]

    def verify(self, fn, runs=2):
        """Run fn `runs` times under fresh identical seeds; all fingerprints
        must match.  Returns {ok, fingerprints} -- proof, not a claim."""
        prints = []
        for _ in range(runs):
            with DeterministicMode(self.seed):
                prints.append(fingerprint(fn()))
        return {"ok": len(set(prints)) == 1, "runs": runs,
                "fingerprints": prints}


# ------------------------------------------------------------------- facade
class Infra:
    """All nine pieces, wired: jobs emit plugin events + structured logs
    and hold resource leases; scheduler can dispatch into the job queue;
    assets load through the cache; events bridge into the real phase-6
    PluginManager so loaded plugins hear infra events."""

    def __init__(self, workers=2, pools=None, cache_bytes=64 * 1024 * 1024,
                 cache_dir=None, asset_root=None, plugin_manager=None,
                 log_file=None, deterministic=False, seed=0):
        self.logger = StructuredLogger(file=log_file)
        if plugin_manager is None:
            from . import plugins as _plugins
            plugin_manager = _plugins.manager
        self.events = PluginEventBus(manager=plugin_manager,
                                     logger=self.logger)
        self.resources = ResourceManager(pools, events=self.events,
                                         logger=self.logger)
        self.cache = CacheManager(max_bytes=cache_bytes, disk_dir=cache_dir,
                                  events=self.events, logger=self.logger)
        self.jobs = JobQueue(workers=workers, resources=self.resources,
                             events=self.events, logger=self.logger,
                             deterministic=deterministic)
        self.clock = VirtualClock() if deterministic else None
        self.scheduler = Scheduler(clock=self.clock, jobs=self.jobs,
                                   events=self.events, logger=self.logger)
        self.assets = AssetManager(root=asset_root, cache=self.cache,
                                   events=self.events, logger=self.logger)
        self.sandbox = Sandbox(events=self.events, logger=self.logger)
        self.deterministic_mode = DeterministicMode(
            seed=seed, events=self.events, logger=self.logger)

    def deterministic(self, seed=None):
        if seed is None:
            return self.deterministic_mode
        return DeterministicMode(seed=seed, events=self.events,
                                 logger=self.logger)

    def stats(self):
        return {"jobs": self.jobs.stats(), "scheduler": self.scheduler.stats(),
                "resources": self.resources.stats(),
                "cache": self.cache.stats(), "assets": self.assets.stats(),
                "events": self.events.stats(), "logging": self.logger.stats(),
                "sandbox": self.sandbox.stats()}

    def shutdown(self):
        self.jobs.shutdown()


def self_test():
    """Light end-to-end exercise of all nine pieces; returns metrics."""
    with tempfile.TemporaryDirectory() as tmp:
        asset_file = Path(tmp) / "cube.obj"
        asset_file.write_text("v 0 0 0\n")
        infra = Infra(workers=2, pools={"cpu": 2, "memory_mb": 512},
                      cache_dir=str(Path(tmp) / "cache"),
                      asset_root=tmp, deterministic=True, seed=7)
        seen = []
        infra.events.on("job_finished", lambda e: seen.append(e["name"]))
        order = []
        for name, prio in (("low", 1), ("high", 9), ("mid", 5)):
            infra.jobs.submit(lambda n=name: order.append(n) or n,
                              name=name, priority=prio, needs={"cpu": 1})
        drained = infra.jobs.drain()
        infra.scheduler.add("bake", lambda: "baked", delay=10)
        infra.clock.advance(10)
        fired = infra.scheduler.run_due()
        infra.jobs.drain()
        computes = []
        for _ in range(3):
            infra.cache.get_or_compute(
                "k", lambda: computes.append(1) or {"v": 42}, tags=["t"])
        with infra.assets.acquire("cube.obj") as asset:
            asset_sha = asset["sha256"]
        sandbox = infra.sandbox.run("result = sum(range(n))", {"n": 100})
        det = infra.deterministic(7).verify(
            lambda: [random.random() for _ in range(3)])
        stats = infra.stats()
        infra.shutdown()
        return {"job_order": order, "drained": drained,
                "plugin_events_seen": seen,
                "scheduled": [r["name"] for r in fired],
                "cache_computes": len(computes), "asset_sha256": asset_sha,
                "sandbox": sandbox, "deterministic": det, "stats": stats,
                "ok": (order == ["high", "mid", "low"] and sandbox["ok"]
                       and sandbox["result"] == 4950 and det["ok"]
                       and len(computes) == 1)}
