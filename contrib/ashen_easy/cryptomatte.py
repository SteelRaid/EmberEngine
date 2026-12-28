"""ashen_easy.cryptomatte -- Cryptomatte ID mattes (Blender/Psyop-style).

Encode per-object coverage into ranked ID/coverage channel pairs and
extract a matte for any object(s) by name afterwards -- no re-render:

    from ashen_easy.passes import render_passes
    from ashen_easy.cryptomatte import cryptomatte_from_passes

    result = render_passes(make_scene([...]), width=640, height=360)
    crypto = cryptomatte_from_passes(result)      # names from the scene
    matte = crypto.matte("object_2")              # HxW float32 0..1
    matte = crypto.matte(["object_1", "object_2"])  # union
    crypto.save_exr("crypto.exr")                 # + manifest metadata
    crypto.preview()                              # HxWx3 uint8 ID colours

Blender's other two kinds work the same way -- pass ``kind="material"``
or ``kind="asset"`` plus a label per object (by object name, object id,
or a list in scene order); objects sharing a label are unioned into one
matte, which is the whole point of material/asset mattes::

    mat = cryptomatte_from_passes(result, kind="material",
                                  labels={"box": "gold", "ball": "gold",
                                          "ground": "stone"})
    mat.matte("gold")          # box + ball pixels, one matte
    # layers CryptoMaterial00.., manifest cryptomatte/CryptoMaterial/...

Or from explicit fractional coverage (e.g. supersampled / alpha edges),
which is where ranked pairs earn their keep -- two objects can share a
pixel::

    crypto = encode_cryptomatte({"hero": hero_cov, "tree": tree_cov})

Encoding follows the Cryptomatte layout: layers ``CryptoObject00``,
``CryptoObject01``, ... each HxWx4 float32 holding
(id1, coverage1, id2, coverage2) ranked by coverage per pixel, where an
id is the MurmurHash3-32 of the object name mapped to a float in [1, 2)
(mantissa bits kept, exponent fixed), 0 = no object. The manifest maps
name -> hex of the id's float32 bits, as in the spec, and is written
into the EXR header as ``cryptomatte/<layer>/manifest`` (plus
``.../name`` and ``.../conversion``) so other tools can read it.
``levels`` = number of layers (2 ranked ids each; default 3 = 6 ids).
Coverage beyond the ranked slots is dropped, exactly as in renderers.
``cryptomatte_supersampled(source, samples=2)`` renders object_id at
2x and box-downsamples, giving fractional AA edge coverage (objects
share ranked pixels); ``load_cryptomatte_exr(path)`` reads a saved
EXR back (manifest parsed + id-checked) so mattes extract offline.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

__all__ = [
    "CRYPTOMATTE_KINDS", "CryptomatteError", "CryptomatteResult",
    "murmur3_32", "id_float", "id_hex", "encode_cryptomatte",
    "cryptomatte_from_object_id", "cryptomatte_from_passes",
    "cryptomatte_supersampled", "cryptomatte_from_exr_channels",
    "load_cryptomatte_exr", "extract_matte", "describe",
]

# Blender cryptomatte kinds -> default EXR layer prefix.
CRYPTOMATTE_KINDS = {"object": "CryptoObject",
                     "material": "CryptoMaterial",
                     "asset": "CryptoAsset"}


class CryptomatteError(ValueError):
    """A mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# Name -> ID (MurmurHash3 x86 32, seed 0 -- the Cryptomatte hash)
# --------------------------------------------------------------------------

def murmur3_32(data: Union[str, bytes], seed: int = 0) -> int:
    if isinstance(data, str):
        data = data.encode("utf-8")
    length = len(data)
    h = seed & 0xFFFFFFFF
    c1, c2 = 0xCC9E2D51, 0x1B873593
    body = length - length % 4
    for i in range(0, body, 4):
        k = struct.unpack_from("<I", data, i)[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[body:]
    k = 0
    if len(tail) == 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= length
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def id_float(name: str) -> float:
    """Object name -> Cryptomatte ID float in [1, 2), as float32 value."""
    bits = (murmur3_32(name) & 0x007FFFFF) | 0x3F800000
    return float(np.array([bits], dtype=np.uint32).view(np.float32)[0])


def id_hex(name: str) -> str:
    """Manifest value: hex of the ID float32 bits (spec format)."""
    bits = (murmur3_32(name) & 0x007FFFFF) | 0x3F800000
    return f"{bits:08x}"


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------

@dataclass
class CryptomatteResult:
    layers: dict = field(default_factory=dict)   # name -> HxWx4 float32
    manifest: dict = field(default_factory=dict)  # object name -> id hex
    layer_name: str = "CryptoObject"
    width: int = 0
    height: int = 0

    @property
    def names(self) -> list[str]:
        return sorted(self.manifest)

    def matte(self, names: Union[str, Sequence[str]], *,
              invert: bool = False) -> np.ndarray:
        """HxW float32 coverage matte for one name or a union of names.
        ``invert=True`` is the Blender node invert: 1 - matte."""
        matte = extract_matte(self.layers, names,
                              manifest=self.manifest or None,
                              layer_name=self.layer_name)
        return (1.0 - matte).astype(np.float32) if invert else matte

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"layer": self.layer_name,
                               "width": self.width, "height": self.height,
                               "levels": len(self.layers),
                               "objects": {}}
        for name in self.names:
            m = self.matte(name)
            out["objects"][name] = {
                "id_hex": self.manifest[name],
                "coverage_pixels": float(m.sum()),
                "full_pixels": int((m >= 0.999).sum()),
                "partial_pixels": int(((m > 0) & (m < 0.999)).sum()),
                "max_coverage": float(m.max()) if m.size else 0.0,
            }
        return out

    def preview(self) -> np.ndarray:
        """HxWx3 uint8: stable colour per top-ranked object, black = none."""
        top = next(iter(self.layers.values())) if self.layers else None
        if top is None:
            raise CryptomatteError("no cryptomatte layers to preview")
        ids, coverage = top[..., 0], top[..., 1]
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for name in self.names:
            colour = np.array([(murmur3_32(name + s) % 200) + 55
                               for s in ("r", "g", "b")], dtype=np.float64)
            hit = ids == np.float32(id_float(name))
            img[hit] = (colour * coverage[hit][:, None]).astype(np.uint8)
        return img

    def channels(self) -> dict[str, np.ndarray]:
        """EXR channel map: CryptoObject00.R/G/B/A, ..."""
        ch: dict[str, np.ndarray] = {}
        for layer, arr in sorted(self.layers.items()):
            for i, suffix in enumerate("RGBA"):
                ch[f"{layer}.{suffix}"] = arr[..., i]
        return ch

    def metadata(self) -> dict[str, str]:
        return {
            f"cryptomatte/{self.layer_name}/name": self.layer_name,
            f"cryptomatte/{self.layer_name}/manifest":
                json.dumps(self.manifest, sort_keys=True),
            f"cryptomatte/{self.layer_name}/conversion": "uint32_to_float32",
            f"cryptomatte/{self.layer_name}/hash": "MurmurHash3_32",
        }

    def save_exr(self, path: Any, *, compression: str = "none") -> str:
        """Real OpenEXR (float32 channels) + cryptomatte header metadata.
        ``compression``: "none" | "zips" | "zip" (see passes.write_exr)."""
        try:
            from .passes import write_exr
        except ImportError:  # imported as a top-level module
            from passes import write_exr  # type: ignore
        return write_exr(path, self.channels(), metadata=self.metadata(),
                         compression=compression)

    def describe(self) -> dict[str, Any]:
        return {"layer": self.layer_name, "layers": sorted(self.layers),
                "manifest": dict(self.manifest), "width": self.width,
                "height": self.height, "stats": self.stats()}


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------

def _check_levels(levels: Any) -> int:
    if not isinstance(levels, int) or isinstance(levels, bool) \
            or not 1 <= levels <= 8:
        raise CryptomatteError(f"levels must be 1..8 layers (2 ids each), "
                               f"got {levels!r}. Default 3.")
    return levels


def encode_cryptomatte(coverages: Mapping[str, Any], *,
                       layer_name: str = "CryptoObject",
                       levels: int = 3) -> CryptomatteResult:
    """{name: HxW coverage 0..1} -> ranked cryptomatte layers."""
    levels = _check_levels(levels)
    if not coverages:
        raise CryptomatteError("coverages is empty. Example: "
                               "encode_cryptomatte({'hero': hero_mask})")
    if not isinstance(layer_name, str) or not layer_name \
            or any(c in layer_name for c in " ./"):
        raise CryptomatteError(f"layer_name must be a plain word like "
                               f"'CryptoObject', got {layer_name!r}")
    names = list(coverages)
    for name in names:
        if not isinstance(name, str) or not name:
            raise CryptomatteError(f"object names must be non-empty strings, "
                                   f"got {name!r}")
    ids = [id_float(n) for n in names]
    if len(set(ids)) != len(ids):
        raise CryptomatteError("two object names hash to the same "
                               "cryptomatte id; rename one of them")
    arrays, shape = [], None
    for name in names:
        arr = np.asarray(coverages[name], dtype="float64")
        if arr.ndim != 2 or 0 in arr.shape:
            raise CryptomatteError(f"coverage for {name!r} must be HxW, "
                                   f"got shape {arr.shape}")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise CryptomatteError(f"coverage for {name!r} is {arr.shape}, "
                                   f"expected {shape}")
        if not np.isfinite(arr).all() or arr.min() < -1e-6 \
                or arr.max() > 1.0 + 1e-6:
            raise CryptomatteError(f"coverage for {name!r} must be finite "
                                   "0..1 (fraction of pixel covered)")
        arrays.append(np.clip(arr, 0.0, 1.0))
    assert shape is not None
    height, width = shape
    stack = np.stack(arrays)                       # N x H x W
    # Rank by coverage desc; stable so equal coverage keeps input order
    # (deterministic slots -- rank is coverage, never depth/insertion luck).
    order = np.argsort(-stack, axis=0, kind="stable")
    ranked_cov = np.take_along_axis(stack, order, axis=0)
    id_arr = np.array(ids, dtype=np.float32)
    ranked_id = id_arr[order]
    slots = min(2 * levels, len(names))
    layers: dict[str, np.ndarray] = {}
    for level in range(levels):
        layer = np.zeros((height, width, 4), dtype=np.float32)
        for pair in range(2):
            rank = level * 2 + pair
            if rank < slots:
                cov = ranked_cov[rank]
                layer[..., pair * 2] = np.where(cov > 0, ranked_id[rank], 0)
                layer[..., pair * 2 + 1] = cov.astype(np.float32)
        layers[f"{layer_name}{level:02d}"] = layer
    return CryptomatteResult(
        layers=layers, manifest={n: id_hex(n) for n in names},
        layer_name=layer_name, width=width, height=height)


def cryptomatte_from_object_id(object_id: Any,
                               names: Union[Mapping[int, str],
                                            Sequence[Optional[str]]],
                               *, coverage: Any = None,
                               layer_name: str = "CryptoObject",
                               levels: Optional[int] = None
                               ) -> CryptomatteResult:
    """From an object_id pass (0 = background).

    ``names`` maps id -> name, or is a list indexed by id (``names[0]``
    ignored/None for background). Several ids may share one name -- that
    is material/asset cryptomatte (many objects, one material) -- and
    their coverage is summed into a single matte. ``coverage`` is an
    optional HxW alpha (e.g. color alpha) scaling each pixel's
    coverage; default 1. ``levels=None`` (default) sizes the layer
    count to the distinct names actually present -- an object_id pixel
    holds one id, so shared-label unions need only ceil(names/2)
    layers, no empty trailing layers. Pass ``levels`` explicitly for
    a fixed layer count (``cryptomatte_from_passes`` does: default 3,
    the standard EXR layout).
    """
    oid = np.asarray(object_id)
    if oid.ndim != 2 or 0 in oid.shape:
        raise CryptomatteError(f"object_id must be HxW, got shape {oid.shape}")
    if isinstance(names, Mapping):
        name_by_id = {int(k): v for k, v in names.items() if int(k) != 0}
    else:
        name_by_id = {i: n for i, n in enumerate(names) if i != 0 and n}
    present = sorted({int(v) for v in np.unique(oid)} - {0})
    missing = [i for i in present if i not in name_by_id]
    if missing:
        raise CryptomatteError(f"object_id values {missing} have no name. "
                               f"Fix: names={{id: 'name', ...}} covering "
                               f"ids {present}.")
    if coverage is None:
        alpha = np.ones(oid.shape, dtype="float64")
    else:
        alpha = np.asarray(coverage, dtype="float64")
        if alpha.shape != oid.shape:
            raise CryptomatteError(f"coverage must be {oid.shape}, "
                                   f"got {alpha.shape}")
    # Sum per name, never overwrite: ids sharing a material/asset label
    # are disjoint in an object_id pass, so the union stays within alpha.
    coverages: dict[str, np.ndarray] = {}
    for i in present:
        name = name_by_id[i]
        piece = np.where(oid == i, alpha, 0.0)
        coverages[name] = piece if name not in coverages \
            else coverages[name] + piece
    if not coverages:
        raise CryptomatteError("object_id is all background (0); nothing "
                               "to matte. Render with objects in frame.")
    if levels is None:
        levels = min(8, max(1, (len(coverages) + 1) // 2))
    return encode_cryptomatte(coverages, layer_name=layer_name,
                              levels=levels)


def _labels_by_id(result: Any, kind: str, labels: Any) -> dict:
    """{object_id: cryptomatte label} for kind/labels (shared paths)."""
    if kind not in CRYPTOMATTE_KINDS:
        raise CryptomatteError(
            f"kind must be one of {sorted(CRYPTOMATTE_KINDS)}, got "
            f"{kind!r}. Example: cryptomatte_from_passes(result, "
            "kind='material', labels={'box': 'gold'})")
    if getattr(result, "object_id", None) is None:
        raise CryptomatteError("PassResult has no object_id pass. Fix: "
                               "render_passes(..., passes=[..., 'object_id']) "
                               "or passes=None for all.")
    objects = list(result.objects)
    if labels is None:
        names = {}
        for o in objects:
            label = o.get(kind) if kind != "object" else o.get("name")
            if label:
                names[int(o["id"])] = str(label)
        if kind != "object" and len(names) != len(objects):
            raise CryptomatteError(
                f"kind={kind!r} needs a {kind} label per object; the "
                f"PassResult carries none. Fix: labels={{object_name: "
                f"{kind}_name, ...}} for {[o['name'] for o in objects]}, "
                "e.g. labels={'ground': 'stone', 'box': 'gold'}.")
    elif isinstance(labels, Mapping):
        names = {}
        for o in objects:
            label = labels.get(o["name"], labels.get(int(o["id"])))
            if label is None:
                raise CryptomatteError(
                    f"labels has no {kind} for object {o['name']!r} "
                    f"(id {o['id']}). Fix: add {o['name']!r}: '<{kind}>' "
                    f"-- labels keys may be object names or ids; got "
                    f"{sorted(map(str, labels))}.")
            names[int(o["id"])] = str(label)
    elif isinstance(labels, Sequence) and not isinstance(labels, str):
        if len(labels) != len(objects):
            raise CryptomatteError(
                f"labels list has {len(labels)} entries but the scene "
                f"has {len(objects)} objects (ground included). Fix: one "
                f"{kind} label per scene object, in order, or a dict "
                "{object_name: label}.")
        names = {int(o["id"]): str(label)
                 for o, label in zip(objects, labels)}
    else:
        raise CryptomatteError(
            f"labels must be a dict {{object_name_or_id: {kind}_name}} or "
            f"a list in scene order, got {labels!r}.")
    return names


def cryptomatte_from_passes(result: Any, *, kind: str = "object",
                            labels: Any = None,
                            layer_name: Optional[str] = None,
                            levels: int = 3) -> CryptomatteResult:
    """From a passes.PassResult (object_id + object names + color alpha).

    ``kind`` is "object" (default, CryptoObject), "material"
    (CryptoMaterial) or "asset" (CryptoAsset). Material/asset labels
    come from ``labels`` -- a dict keyed by object name or object id, or
    a list in scene-object order -- or from a ``material``/``asset``
    field on ``result.objects`` entries when present. Objects sharing
    a label union into one matte. ``layer_name`` overrides the prefix.
    """
    names = _labels_by_id(result, kind, labels)
    coverage = result.color[..., 3] if getattr(result, "color", None) \
        is not None else None
    return cryptomatte_from_object_id(
        result.object_id, names, coverage=coverage,
        layer_name=layer_name or CRYPTOMATTE_KINDS[kind], levels=levels)


def extract_matte(layers: Mapping[str, Any],
                  names: Union[str, Sequence[str]], *,
                  manifest: Optional[Mapping[str, str]] = None,
                  layer_name: str = "CryptoObject") -> np.ndarray:
    """Matte from encoded layers (or EXR channels) for name(s).

    ``layers`` is {layer: HxWx4} as in CryptomatteResult, or a flat EXR
    channel dict {``CryptoObject00.R``: HxW, ...} from passes.read_exr.
    Unknown names raise (with the manifest's names when supplied).
    """
    wanted = [names] if isinstance(names, str) else list(names)
    if not wanted:
        raise CryptomatteError("matte needs at least one object name")
    for name in wanted:
        if manifest is not None and name not in manifest:
            raise CryptomatteError(f"no object {name!r} in cryptomatte "
                                   f"manifest. Available: {sorted(manifest)}")
    arrays: list[np.ndarray] = []
    if any(isinstance(v, np.ndarray) and v.ndim == 3 for v in layers.values()):
        arrays = [np.asarray(v, dtype=np.float32) for v in layers.values()]
    else:  # flat EXR channels
        prefixes = sorted({k.rpartition(".")[0] for k in layers
                           if k.rpartition(".")[0].startswith(layer_name)})
        for prefix in prefixes:
            if all(f"{prefix}.{s}" in layers for s in "RGBA"):
                arrays.append(np.stack(
                    [np.asarray(layers[f"{prefix}.{s}"], dtype=np.float32)
                     for s in "RGBA"], axis=-1))
    if not arrays:
        raise CryptomatteError(f"no {layer_name}NN layers/channels found; "
                               f"got keys {sorted(layers)[:8]}")
    shape = arrays[0].shape[:2]
    matte = np.zeros(shape, dtype=np.float64)
    for name in wanted:
        target = np.float32(id_float(name))
        for arr in arrays:
            if arr.shape != shape + (4,):
                raise CryptomatteError(f"cryptomatte layer shape {arr.shape} "
                                       f"does not match {shape + (4,)}")
            for pair in range(2):
                hit = arr[..., pair * 2] == target
                matte += np.where(hit, arr[..., pair * 2 + 1], 0.0)
    return np.clip(matte, 0.0, 1.0).astype(np.float32)


def cryptomatte_supersampled(source: Any, *, width: int = 640,
                             height: int = 360, samples: int = 2,
                             kind: str = "object", labels: Any = None,
                             layer_name: Optional[str] = None,
                             levels: int = 3,
                             names: Optional[Sequence[str]] = None,
                             **render_kw: Any) -> CryptomatteResult:
    """Anti-aliased cryptomatte: render object_id at ``samples`` x and
    box-downsample coverage, so edge pixels carry fractional coverage
    and two objects genuinely share pixels in the ranked pairs (the
    Blender/Cycles accurate-matte behaviour a single hard-edged
    object_id pass cannot give). ``samples`` 1..4; the supersampled
    render must fit the passes 1280x720 pixel cap (640x360 at 2x, or
    320x180 at 4x). Extra kwargs go to render_passes (names= here,
    emission/transmission/holdout etc. there; passes= is fixed)."""
    if not isinstance(samples, int) or isinstance(samples, bool) \
            or not 1 <= samples <= 4:
        raise CryptomatteError(f"samples must be 1..4, got {samples!r}. "
                               "2 is a good default (4 subpixels/pixel).")
    for label, v in (("width", width), ("height", height)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise CryptomatteError(f"{label} must be a whole number >= 1, "
                                   f"got {v!r}.")
    if width * samples * height * samples > 1280 * 720:
        raise CryptomatteError(
            f"{width}x{height} at {samples}x supersamples to "
            f"{width * samples}x{height * samples}, over the 1280x720 "
            "passes cap. Fix: smaller width/height or fewer samples "
            "(640x360 samples=2, or 320x180 samples=4).")
    if "passes" in render_kw:
        raise CryptomatteError("passes= is fixed to object_id here; use "
                               "cryptomatte_from_passes() for a PassResult "
                               "you rendered yourself.")
    try:
        from .passes import render_passes
    except ImportError:  # imported as a top-level module
        from passes import render_passes  # type: ignore
    result = render_passes(source, width=width * samples,
                           height=height * samples,
                           passes=["object_id"], names=names, **render_kw)
    by_id = _labels_by_id(result, kind, labels)
    oid = np.asarray(result.object_id)
    coverages: dict[str, np.ndarray] = {}
    for label in sorted(set(by_id.values())):
        ids = [i for i, lab in by_id.items() if lab == label]
        mask = np.isin(oid, ids).astype(np.float64)
        cov = mask.reshape(height, samples, width, samples) \
            .mean(axis=(1, 3))
        if cov.max() > 0:
            coverages[label] = cov
    if not coverages:
        raise CryptomatteError("nothing rendered in frame; no coverage "
                               "to matte. Move objects/camera into view.")
    return encode_cryptomatte(
        coverages, layer_name=layer_name or CRYPTOMATTE_KINDS[kind],
        levels=levels)


def cryptomatte_from_exr_channels(channels: Mapping[str, Any],
                                  metadata: Optional[Mapping[str, Any]] = None,
                                  *, layer_name: Optional[str] = None
                                  ) -> CryptomatteResult:
    """Rebuild a CryptomatteResult from EXR channels + header metadata
    (passes.read_exr / read_exr_header output; ``metadata`` may be the
    whole header dict or its ``metadata`` mapping). The manifest is
    parsed and every id hex is checked against the MurmurHash3 id, so
    a corrupt/foreign manifest fails loudly instead of matting wrong.
    With several cryptomatte kinds in one file, pass ``layer_name``
    (e.g. "CryptoMaterial") to pick one."""
    meta: Mapping[str, Any] = metadata or {}
    if "metadata" in meta and isinstance(meta["metadata"], Mapping):
        meta = meta["metadata"]
    manifests = {}
    for key, value in meta.items():
        parts = str(key).split("/")
        if len(parts) == 3 and parts[0] == "cryptomatte" \
                and parts[2] == "manifest":
            manifests[parts[1]] = value
    if layer_name is None:
        if len(manifests) == 1:
            layer_name = next(iter(manifests))
        elif not manifests:
            # No manifest: infer a single Crypto* prefix from channels.
            prefixes = sorted({k.rpartition(".")[0][:-2] for k in channels
                               if k.rpartition(".")[0][-2:].isdigit()
                               and k.rpartition(".")[0].startswith("Crypto")})
            if len(prefixes) != 1:
                raise CryptomatteError(
                    "no cryptomatte manifest in EXR metadata and "
                    f"{len(prefixes)} Crypto* layer prefixes in channels "
                    f"{prefixes}; pass layer_name= or write the EXR with "
                    "CryptomatteResult.save_exr() so the manifest rides "
                    "in the header.")
            layer_name = prefixes[0]
        else:
            raise CryptomatteError(
                f"EXR holds several cryptomattes {sorted(manifests)}; "
                "pick one with layer_name='CryptoObject' / "
                "'CryptoMaterial' / 'CryptoAsset'.")
    layers: dict[str, np.ndarray] = {}
    level = 0
    while True:
        prefix = f"{layer_name}{level:02d}"
        if not all(f"{prefix}.{s}" in channels for s in "RGBA"):
            break
        layers[prefix] = np.stack(
            [np.asarray(channels[f"{prefix}.{s}"], dtype=np.float32)
             for s in "RGBA"], axis=-1)
        level += 1
    if not layers:
        raise CryptomatteError(f"no {layer_name}00.R/G/B/A channels found; "
                               f"got {sorted(channels)[:8]}.")
    manifest: dict[str, str] = {}
    raw = manifests.get(layer_name)
    if raw is not None:
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (ValueError, TypeError) as exc:
            raise CryptomatteError(
                f"cryptomatte manifest for {layer_name} is not valid "
                f"JSON: {raw!r:.120}") from exc
        for name, hex_id in parsed.items():
            if str(hex_id).lower() != id_hex(str(name)):
                raise CryptomatteError(
                    f"manifest id for {name!r} is {hex_id!r}, expected "
                    f"{id_hex(str(name))!r} (MurmurHash3_32); the EXR "
                    "manifest is corrupt or from another hash.")
            manifest[str(name)] = str(hex_id).lower()
    first = next(iter(layers.values()))
    return CryptomatteResult(layers=layers, manifest=manifest,
                             layer_name=layer_name,
                             width=int(first.shape[1]),
                             height=int(first.shape[0]))


def load_cryptomatte_exr(path: Any, *,
                         layer_name: Optional[str] = None
                         ) -> CryptomatteResult:
    """Load a cryptomatte EXR (none/zips/zip) back into a result whose
    .matte(name) works -- the round trip save_exr() promises."""
    try:
        from .passes import read_exr, read_exr_header
    except ImportError:  # imported as a top-level module
        from passes import read_exr, read_exr_header  # type: ignore
    return cryptomatte_from_exr_channels(read_exr(path),
                                         read_exr_header(path),
                                         layer_name=layer_name)


def describe() -> dict[str, Any]:
    return {
        "encoding": "layers CryptoObject00.. HxWx4 float32 "
                    "(id1, coverage1, id2, coverage2) ranked per pixel; "
                    "id = MurmurHash3-32(name) mapped to float in [1, 2), "
                    "0 = none; manifest name -> id float32 bits hex",
        "kinds": dict(CRYPTOMATTE_KINDS),
        "functions": ["encode_cryptomatte", "cryptomatte_from_object_id",
                      "cryptomatte_from_passes", "cryptomatte_supersampled",
                      "cryptomatte_from_exr_channels",
                      "load_cryptomatte_exr", "extract_matte",
                      "murmur3_32", "id_float", "id_hex"],
        "supersampled": "cryptomatte_supersampled(source, width, height, "
                        "samples=2) renders object_id at samples x and "
                        "box-downsamples coverage: fractional AA edges, "
                        "objects share ranked pixels",
        "exr": "save_exr(path, compression='zip'); load_cryptomatte_exr"
               "(path) parses+validates the manifest and restores "
               ".matte(name)",
        "example": "crypto = cryptomatte_from_passes(result); "
                   "matte = crypto.matte('object_2'); "
                   "crypto.save_exr('crypto.exr'); material/asset: "
                   "cryptomatte_from_passes(result, kind='material', "
                   "labels={'box': 'gold', 'ball': 'gold'}); AA: "
                   "cryptomatte_supersampled(make_scene([...]), "
                   "width=320, height=180, samples=4, names=[...])",
    }


# ---------------------------------------------------------------------------
# Breadth wave: matte algebra, picking, validation, relabel/merge.
# ---------------------------------------------------------------------------

def _matte2d(matte, what="matte"):
    m = np.asarray(matte, dtype=np.float64)
    if m.ndim != 2 or 0 in m.shape:
        raise CryptomatteError(f"{what} must be HxW, got shape {m.shape}")
    return np.clip(np.nan_to_num(m), 0.0, 1.0)


def matte_union(*mattes):
    """Physical coverage union: clipped sum (disjoint sub-pixel areas)."""
    if not mattes:
        raise CryptomatteError("matte_union needs at least one matte")
    ms = [_matte2d(m) for m in mattes]
    if len({m.shape for m in ms}) != 1:
        raise CryptomatteError("matte shapes must match")
    return np.clip(sum(ms), 0.0, 1.0).astype(np.float32)


def matte_intersect(*mattes):
    """Coverage intersection: product of coverages."""
    if not mattes:
        raise CryptomatteError("matte_intersect needs at least one matte")
    ms = [_matte2d(m) for m in mattes]
    if len({m.shape for m in ms}) != 1:
        raise CryptomatteError("matte shapes must match")
    out = np.ones_like(ms[0])
    for m in ms:
        out *= m
    return out.astype(np.float32)


def matte_subtract(a, b):
    """a minus b coverage: a * (1 - b)."""
    x, y = _matte2d(a, "a"), _matte2d(b, "b")
    if x.shape != y.shape:
        raise CryptomatteError("matte shapes must match")
    return (x * (1.0 - y)).astype(np.float32)


def matte_threshold(matte, threshold=0.5, softness=0.0):
    """Hard or smoothstep-soft threshold of a coverage matte."""
    if not 0.0 <= threshold <= 1.0 or softness < 0:
        raise CryptomatteError("threshold 0..1, softness >= 0")
    m = _matte2d(matte)
    if softness == 0:
        return (m >= threshold).astype(np.float32)
    t = np.clip((m - threshold + softness) / (2 * softness), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def _box2d(m, radius):
    p = np.pad(m, radius, mode="edge")
    for axis in (0, 1):
        c = np.cumsum(p, axis=axis)
        pad = list(c.shape); pad[axis] = 1
        c = np.concatenate([np.zeros(pad), c], axis=axis)
        k = 2 * radius + 1
        hi = [slice(None)] * 2; lo = [slice(None)] * 2
        hi[axis] = slice(k, None); lo[axis] = slice(None, -k)
        p = (c[tuple(hi)] - c[tuple(lo)]) / k
    return p


def matte_feather(matte, radius=2, passes=1):
    """Feather (blur) matte edges; radius px, repeated box = gaussian-ish."""
    if radius < 1 or passes < 1:
        raise CryptomatteError("radius/passes must be >= 1")
    m = _matte2d(matte)
    for _ in range(int(passes)):
        m = _box2d(m, int(radius))
    return np.clip(m, 0, 1).astype(np.float32)


def matte_morph(matte, distance=1):
    """Dilate (distance>0) or erode (<0) by |distance| px (3x3 steps)."""
    m = _matte2d(matte)
    steps = abs(int(distance))
    for _ in range(steps):
        p = np.pad(m, 1, mode="edge")
        neigh = [p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
                 for dy in range(3) for dx in range(3)]
        m = np.max(neigh, axis=0) if distance > 0 else np.min(neigh, axis=0)
    return m.astype(np.float32)


def matte_bbox(matte, threshold=0.0):
    """(x0, y0, x1, y1) inclusive-exclusive bbox above threshold, or None."""
    m = _matte2d(matte)
    ys, xs = np.nonzero(m > threshold)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def matte_centroid(matte):
    """Coverage-weighted (x, y) centroid, or None for an empty matte."""
    m = _matte2d(matte)
    total = m.sum()
    if total <= 0:
        return None
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    return float((m * xx).sum() / total), float((m * yy).sum() / total)


def matte_stats(matte):
    """JSON-able coverage stats incl. bbox/centroid/edge fraction."""
    m = _matte2d(matte)
    return {"coverage_pixels": float(m.sum()),
            "full_pixels": int((m >= 0.999).sum()),
            "partial_pixels": int(((m > 0) & (m < 0.999)).sum()),
            "empty_pixels": int((m <= 0).sum()),
            "mean": float(m.mean()), "max": float(m.max()),
            "bbox": matte_bbox(m), "centroid": matte_centroid(m)}


def matte_to_rgba(matte, color=(1.0, 1.0, 1.0)):
    """HxWx4 float32: colour with matte as alpha (premultiplied RGB)."""
    m = _matte2d(matte)
    c = np.asarray(color, dtype=np.float64)
    if c.shape != (3,):
        raise CryptomatteError("color must be an (r, g, b) triple")
    out = np.empty(m.shape + (4,), dtype=np.float32)
    out[..., :3] = (m[..., None] * c).astype(np.float32)
    out[..., 3] = m
    return out


def pick_names(result, x, y):
    """Ranked [(name, coverage), ...] at pixel (x, y) -- eyedropper pick.
    Unknown ids report as ('<unknown:hex>', coverage)."""
    if not (0 <= x < result.width and 0 <= y < result.height):
        raise CryptomatteError(f"pick ({x}, {y}) outside "
                               f"{result.width}x{result.height}")
    by_id = {}
    for name in result.manifest:
        by_id[np.float32(id_float(name)).tobytes()] = name
    picked = []
    for layer in sorted(result.layers):
        px = result.layers[layer][y, x]
        for slot in (0, 2):
            ident, cov = np.float32(px[slot]), float(px[slot + 1])
            if cov > 0 and ident != 0:
                name = by_id.get(ident.tobytes(),
                                 f"<unknown:{ident.tobytes().hex()}>")
                picked.append((name, cov))
    return sorted(picked, key=lambda t: -t[1])


def top_names(result, limit=10):
    """Names ranked by total coverage pixels, biggest first."""
    rows = [(name, float(result.matte(name).sum()))
            for name in result.names]
    return sorted(rows, key=lambda t: -t[1])[:int(limit)]


def validate_cryptomatte(result):
    """Structural audit -> dict(ok, problems, levels, names, coverage).
    Catches: shape mismatch, coverage outside 0..1, per-pixel coverage
    sum > 1+eps, manifest ids never appearing, unranked slots."""
    problems = []
    shapes = {tuple(a.shape) for a in result.layers.values()}
    if len(shapes) > 1:
        problems.append(f"layer shapes differ: {sorted(shapes)}")
    total = None
    seen_ids = set()
    for layer, arr in sorted(result.layers.items()):
        a = np.asarray(arr)
        if a.ndim != 3 or a.shape[2] != 4:
            problems.append(f"{layer}: not HxWx4")
            continue
        for slot in (1, 3):
            cov = a[..., slot]
            if cov.min() < -1e-6 or cov.max() > 1 + 1e-6:
                problems.append(f"{layer}: coverage outside 0..1")
            total = cov.astype(np.float64) if total is None \
                else total + cov
        if np.any(a[..., 1] + 1e-6 < a[..., 3]):
            problems.append(f"{layer}: slots not ranked by coverage")
        for slot in (0, 2):
            ids = a[..., slot][a[..., slot + 1] > 0]
            seen_ids.update(np.float32(v).tobytes() for v in np.unique(ids))
    if total is not None and float(total.max()) > 1.001:
        problems.append(f"per-pixel coverage sums to {total.max():.3f} > 1")
    for name in result.manifest:
        if np.float32(id_float(name)).tobytes() not in seen_ids:
            problems.append(f"manifest name {name!r} never appears")
    return {"ok": not problems, "problems": problems,
            "levels": len(result.layers), "names": result.names,
            "max_pixel_coverage": float(total.max()) if total is not None
            else 0.0}


def relabel_cryptomatte(result, mapping, levels=None):
    """Rename/merge labels: mapping old->new (unmapped keep their name;
    several olds -> one new unions their coverage). Re-encoded ranked."""
    coverages: dict[str, np.ndarray] = {}
    for name in result.names:
        new = mapping.get(name, name)
        m = result.matte(name).astype(np.float64)
        coverages[new] = m if new not in coverages else \
            np.clip(coverages[new] + m, 0.0, 1.0)
    return encode_cryptomatte(
        coverages, layer_name=result.layer_name,
        levels=levels or max(1, len(result.layers)))


def merge_cryptomattes(a, b, levels=None):
    """Merge two results (same size/layer kind); same-name coverage takes
    the max, so merging a result with itself is idempotent."""
    if (a.width, a.height) != (b.width, b.height):
        raise CryptomatteError("merge sizes must match")
    coverages = {n: a.matte(n).astype(np.float64) for n in a.names}
    for name in b.names:
        m = b.matte(name).astype(np.float64)
        coverages[name] = m if name not in coverages else \
            np.maximum(coverages[name], m)
    return encode_cryptomatte(
        coverages, layer_name=a.layer_name,
        levels=levels or max(len(a.layers), len(b.layers), 1))


def coverage_histogram(result, bins=10):
    """Per-name coverage histogram counts over (0, 1] in ``bins`` buckets."""
    if bins < 1:
        raise CryptomatteError("bins must be >= 1")
    out = {}
    for name in result.names:
        m = result.matte(name)
        counts, _ = np.histogram(m[m > 0], bins=bins, range=(0.0, 1.0))
        out[name] = [int(c) for c in counts]
    return out


def breadth_selftest():
    """Deterministic proof on overlapping fractional coverages."""
    hero = np.zeros((24, 32), np.float32); hero[4:16, 4:20] = 1.0
    hero[4:16, 20] = 0.5
    tree = np.zeros((24, 32), np.float32); tree[8:20, 14:28] = 0.4
    hero[8:16, 14:20] = 0.6  # physical overlap: 0.6 + 0.4 = 1
    crypto = encode_cryptomatte({"hero": hero, "tree": tree}, levels=2)
    checks = {}
    checks["validate"] = validate_cryptomatte(crypto)["ok"]
    checks["pick"] = pick_names(crypto, 16, 10)[0][0] == "hero" and \
        abs(dict(pick_names(crypto, 16, 10))["tree"] - 0.4) < 1e-6
    checks["top"] = top_names(crypto)[0][0] == "hero"
    u = matte_union(hero, tree)
    checks["algebra"] = bool(u.max() <= 1.0 and np.allclose(
        matte_subtract(u, tree), u * (1 - tree), atol=1e-6)
        and abs(matte_intersect(hero, tree)[10, 16] - 0.24) < 1e-6)
    checks["threshold"] = bool(matte_threshold(hero, 0.5)[10, 20] == 1
                               and matte_threshold(hero, .5, .25)[10, 20]
                               == 0.5)
    checks["feather_morph"] = bool(
        matte_feather(hero, 2).max() <= 1.0
        and matte_morph(hero, 1).sum() > hero.sum()
        and matte_morph(hero, -1).sum() < hero.sum())
    stats = matte_stats(hero)
    checks["stats"] = bool(stats["bbox"] == (4, 4, 21, 16)
                           and abs(stats["centroid"][0] - 11.25) < 0.2
                           and matte_to_rgba(hero).shape == (24, 32, 4))
    merged = relabel_cryptomatte(crypto, {"hero": "cast", "tree": "cast"})
    checks["relabel_merge"] = bool(
        merged.names == ["cast"]
        and np.allclose(merged.matte("cast"), u, atol=1e-5)
        and validate_cryptomatte(merge_cryptomattes(crypto, crypto))["ok"])
    checks["histogram"] = sum(coverage_histogram(crypto)["tree"]) == \
        int((tree > 0).sum())
    assert all(checks.values()), checks
    return {"module": "cryptomatte", "checks": checks,
            "top": top_names(crypto), "hero_stats": stats}


__all__ += ["matte_union", "matte_intersect", "matte_subtract",
            "matte_threshold", "matte_feather", "matte_morph", "matte_bbox",
            "matte_centroid", "matte_stats", "matte_to_rgba", "pick_names",
            "top_names", "validate_cryptomatte", "relabel_cryptomatte",
            "merge_cryptomattes", "coverage_histogram", "breadth_selftest"]
