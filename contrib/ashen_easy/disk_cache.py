"""Disk cache with resume for Ashen bakes (Blender cache, minus the GUI).

A long bake/render that dies at frame 900 of 1000 should restart at 901,
not at 1::

    from disk_cache import BakeCache

    cache = BakeCache("cache/smoke", spec={"seed": 7, "fps": 24,
                                           "fields": ["vortex:8"]})
    stats = cache.resume_bake(total_frames=240,
                              producer=lambda i: simulate_frame(i))
    # first run:  {"computed": 240, "reused": 0, ...}
    # re-run:     {"computed": 0,   "reused": 240, ...}  (instant)
    frames = cache.load_frames()          # [frame0, frame1, ...]

How it stays honest:
- The cache directory is keyed by a SHA-256 of the canonical spec JSON,
  so changing seed/fps/anything in ``spec`` starts a fresh cache instead
  of silently reusing wrong frames (old cache stays on disk).
- Every frame file is written atomically (tmp + rename + fsync) and its
  SHA-256 recorded in manifest.json; a half-written or corrupted frame
  fails its checksum and is recomputed, never trusted.
- manifest.json is rewritten atomically after every frame, so killing
  the process mid-bake loses at most the frame in flight.
- Frames are plain JSON (inspectable, diffable); tuples come back as
  lists, like any JSON round-trip.

``producer(i)`` must return JSON-serialisable data for frame ``i`` and be
deterministic for the resume guarantee to mean anything (all ashen_easy
simulations are, given the same seed in ``spec``).

Honest limits: single-writer (two processes baking the same cache can
race; last manifest wins, frames themselves are still checksum-safe);
JSON only, no binary/EXR payloads; no eviction policy beyond prune().
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

__all__ = ["BakeCache", "spec_key", "resume_bake"]


def _canonical(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=str)


def spec_key(spec):
    """Stable 16-hex-char key for a spec dict (order-independent)."""
    return hashlib.sha256(_canonical(spec).encode()).hexdigest()[:16]


def _atomic_write(path, data_bytes):
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)               # atomic on POSIX + Windows


class BakeCache:
    """Frame cache for one spec under ``root/<spec_key>/``."""

    def __init__(self, root, spec=None, name="bake"):
        self.root = Path(root)
        self.spec = dict(spec or {})
        self.name = str(name)
        self.key = spec_key({"name": self.name, "spec": self.spec})
        self.dir = self.root / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.dir / "manifest.json"
        self._manifest = self._load_manifest()

    # -- manifest ---------------------------------------------------------
    def _load_manifest(self):
        if self._manifest_path.exists():
            try:
                data = json.loads(self._manifest_path.read_text())
                if data.get("key") == self.key:
                    return data
            except (ValueError, OSError):
                pass                    # corrupt manifest -> rebuild below
        manifest = {"name": self.name, "key": self.key, "spec": self.spec,
                    "frames": {}, "total_frames": None, "complete": False,
                    "created": time.time(), "updated": time.time()}
        # Adopt any frame files already on disk (manifest lost/corrupt):
        # checksum them now so resume still works.
        for path in sorted(self.dir.glob("frame_*.json")):
            try:
                index = int(path.stem.split("_")[1])
                raw = path.read_bytes()
                json.loads(raw)         # must at least parse
                manifest["frames"][str(index)] = {
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "bytes": len(raw)}
            except (ValueError, OSError, IndexError):
                continue
        self._manifest = manifest
        self._save_manifest()
        return manifest

    def _save_manifest(self):
        self._manifest["updated"] = time.time()
        _atomic_write(self._manifest_path,
                      json.dumps(self._manifest, indent=1,
                                 sort_keys=True).encode())

    # -- frames -----------------------------------------------------------
    def frame_path(self, index):
        return self.dir / f"frame_{int(index):06d}.json"

    def has_frame(self, index, verify=True):
        """True only if the frame exists AND (verify) matches its checksum."""
        entry = self._manifest["frames"].get(str(int(index)))
        path = self.frame_path(index)
        if entry is None or not path.exists():
            return False
        if not verify:
            return True
        try:
            raw = path.read_bytes()
        except OSError:
            return False
        return hashlib.sha256(raw).hexdigest() == entry["sha256"]

    def write_frame(self, index, data):
        """Atomically store one frame; returns its byte size."""
        raw = json.dumps(data, separators=(",", ":"), default=str).encode()
        _atomic_write(self.frame_path(index), raw)
        self._manifest["frames"][str(int(index))] = {
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        total = self._manifest.get("total_frames")
        if total is not None:
            self._manifest["complete"] = all(
                self.has_frame(i, verify=False) for i in range(total))
        self._save_manifest()
        return len(raw)

    def read_frame(self, index, verify=True):
        if not self.has_frame(index, verify=verify):
            raise KeyError(f"frame {index} not in cache {self.dir} "
                           "(missing or checksum mismatch)")
        return json.loads(self.frame_path(index).read_bytes())

    def cached_indices(self, verify=True):
        return sorted(int(i) for i in self._manifest["frames"]
                      if self.has_frame(int(i), verify=verify))

    def missing(self, total_frames, verify=True):
        return [i for i in range(int(total_frames))
                if not self.has_frame(i, verify=verify)]

    def is_complete(self, total_frames=None):
        total = total_frames or self._manifest.get("total_frames")
        return total is not None and not self.missing(total)

    # -- the point: resume ------------------------------------------------
    def resume_bake(self, total_frames, producer, on_frame=None):
        """Compute only missing/corrupt frames; reuse the rest.

        ``producer(i) -> JSON-able frame data``.  ``on_frame(i, reused)``
        is an optional progress callback.  If producer raises (crash,
        Ctrl-C, kill), every finished frame is already safely on disk --
        call again to continue where it stopped.  Returns stats dict.
        """
        total_frames = int(total_frames)
        if total_frames < 1:
            raise ValueError("total_frames must be >= 1")
        if not callable(producer):
            raise TypeError("producer must be callable: producer(i) -> frame")
        self._manifest["total_frames"] = total_frames
        self._save_manifest()
        computed = reused = 0
        started = time.time()
        for index in range(total_frames):
            if self.has_frame(index, verify=True):
                reused += 1
                if on_frame:
                    on_frame(index, True)
                continue
            data = producer(index)      # may raise: cache stays resumable
            self.write_frame(index, data)
            computed += 1
            if on_frame:
                on_frame(index, False)
        self._manifest["complete"] = True
        self._save_manifest()
        return {"total_frames": total_frames, "computed": computed,
                "reused": reused, "seconds": time.time() - started,
                "dir": str(self.dir), "key": self.key,
                "bytes": self.size_bytes()}

    def load_frames(self, total_frames=None):
        """All frames in order; raises KeyError if any is missing/corrupt."""
        total = total_frames or self._manifest.get("total_frames")
        if total is None:
            indices = self.cached_indices()
            total = (max(indices) + 1) if indices else 0
        return [self.read_frame(i) for i in range(total)]

    def frames_dict(self, total_frames=None):
        """Cached frames as ``{frame_index: frame}`` (missing omitted)."""
        total = total_frames or self._manifest.get("total_frames")
        indices = (range(total) if total is not None
                   else self.cached_indices())
        return {i: self.read_frame(i) for i in indices
                if self.has_frame(i)}

    # -- housekeeping -----------------------------------------------------
    def size_bytes(self):
        return sum(e["bytes"] for e in self._manifest["frames"].values())

    def info(self):
        return {"name": self.name, "key": self.key, "dir": str(self.dir),
                "spec": self.spec,
                "total_frames": self._manifest.get("total_frames"),
                "cached_frames": len(self.cached_indices(verify=False)),
                "complete": self._manifest.get("complete", False),
                "bytes": self.size_bytes()}

    def prune(self, keep_frames=None):
        """Delete frames beyond ``keep_frames`` (or all if None)."""
        removed = 0
        for index in list(self._manifest["frames"]):
            if keep_frames is not None and int(index) < keep_frames:
                continue
            path = self.frame_path(int(index))
            if path.exists():
                path.unlink()
            del self._manifest["frames"][index]
            removed += 1
        self._manifest["complete"] = False
        self._save_manifest()
        return removed

    def clear(self):
        """Remove this spec's whole cache directory."""
        shutil.rmtree(self.dir, ignore_errors=True)
        self._manifest = {"name": self.name, "key": self.key,
                          "spec": self.spec, "frames": {},
                          "total_frames": None, "complete": False,
                          "created": time.time(), "updated": time.time()}
        self.dir.mkdir(parents=True, exist_ok=True)
        self._save_manifest()


def resume_bake(root, spec, total_frames, producer, name="bake"):
    """One-call: open cache for spec, bake what's missing, return
    (frames, stats)."""
    cache = BakeCache(root, spec=spec, name=name)
    stats = cache.resume_bake(total_frames, producer)
    return cache.load_frames(total_frames), stats
