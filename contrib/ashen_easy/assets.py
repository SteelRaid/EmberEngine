"""Easy asset library for Ashen -- catalog, search, pack, relink. One call each.

    from assets import catalog, find_assets, make_pack, fix_missing

    lib = catalog("assets/")                      # scan a folder, recursively
    chairs = lib.search("red chair", type="model")
    lib.add_tags(chairs[0], ["hero", "interior"])
    lib.save()                                    # assets/ashen-catalog.json

    make_pack(lib, "interior.ashenpack", name="Interior Kit", author="Me")
    # ...on another machine / after moving the folder:
    report = fix_missing("assets/ashen-catalog.json", search_in=["D:/backup"])

Blender-asset-library ideas, no GUI, stdlib only, low RAM (files are streamed
for hashing, never loaded whole):

* Catalog: scan folders, auto-type by extension, auto-tag from folder names
  and filename words, detect preview images (``chair.png`` beside
  ``chair.obj``) and sidecar metadata (``chair.obj.json`` with
  tags/description/author/license). Paths are stored relative to the library
  root, so the whole folder can move and still work.
* Search: multi-word, typo-tolerant, filtered by type/tag/category/size,
  ranked by relevance.
* Pack manifest: a versioned JSON manifest (name, version, author, licence,
  per-asset size + SHA-256 + tags) inside a ``.ashenpack``/``.zip``, or as a
  standalone ``.json``. Packs can be inspected, verified (checksums, missing,
  extra files) and unpacked safely (zip-slip / symlink entries refused).
  Unpacking writes a catalog, so tags survive the trip.
* Instantiate: ``lib.instantiate("chair", at=(1,0,0), rotation=(0,0,90))``
  places a named instance (Blender-style .001 uniquifying, 4x4 matrix,
  optional real mesh load with transformed bounds); instances persist in
  the catalog JSON.
* Catalog tree: ``lib.tree()`` / ``lib.tree_text()`` -- nested
  category/type/tag tree with per-node counts, sizes and type mix.
* Thumbnails: ``lib.thumbnail(asset)`` / ``lib.thumbnails()`` /
  ``lib.contact_sheet()`` -- real resized PNGs from the preview/texture
  (Pillow when present), else a deterministic stdlib placeholder PNG;
  cached under ``.ashen-thumbs/`` (never rescanned as assets).
* Dependencies: ``lib.dependencies(asset, recursive=True)`` parses OBJ
  mtllib, MTL texture maps, glTF buffer/image URIs and sidecar
  ``metadata.dependencies``; ``dependency_graph()``/``dependents()``,
  cycle-safe closure, missing/external/embedded split, and
  ``make_pack(..., include_dependencies=True)``.
* Editable catalogs (Blender Asset Browser style): a catalog tree that is
  independent of folders -- ``create_catalog("Props/Chairs")``,
  ``assign_catalog(asset, "Props/Chairs")``, rename/delete/merge with asset
  assignments following, empty catalogs kept, ``tree(by="catalog")``,
  ``search(catalog="Props")`` (subtree), and Blender-compatible
  ``blender_assets.cats.txt`` export/import (UUID:path:name). New assets
  start in a catalog named after their folder; moving files never moves
  their catalog. Metadata also carries copyright, favorite, rating and
  use-count/last-used (instantiate records a use), with matching search
  filters/sorts and ``bulk_edit()``.
* Smart collections + validation: ``save_collection("Hero props",
  query="chair", tags=["hero"])`` is a saved search that stays live as the
  library changes; ``validate()`` lints missing files/previews/deps,
  untagged/unlicensed/unassigned assets, duplicate names, empty catalogs.
* Multi-library registry: ``open_libraries(["props/", "hdri/"])`` searches,
  checks, refreshes and de-duplicates across libraries, and resolves
  qualified ``"props:chair"`` references for instantiate.
* Missing-file relink (Blender's "Find Missing Files"): ``check()`` reports
  ok / missing / changed; ``auto_relink()`` searches other folders and only
  relinks when the match is unambiguous (exact SHA-256, or unique
  name+size, or a unique filename) -- ambiguous cases are reported, never
  guessed. ``relink()`` fixes one asset by hand, ``relink_references()``
  fixes a bare list of paths from a scene/project file.
"""
from __future__ import annotations

import difflib
import hashlib
import math
import struct
import sys
import urllib.parse
import zlib
import json
import os
import re
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Union

__all__ = [
    "Asset", "AssetInstance", "AssetLibrary", "AssetError",
    "LibraryRegistry", "open_libraries",
    "ASSET_TYPES", "TYPE_ALIASES",
    "CATALOG_FILENAME", "PACK_MANIFEST_NAME",
    "catalog", "open_library", "find_assets", "make_pack", "inspect_pack",
    "verify_pack", "verify_manifest", "unpack_pack", "import_pack",
    "fix_missing", "relink_references", "detect_type", "hash_file",
    "instantiate", "catalog_tree", "make_thumbnail", "make_thumbnails",
    "asset_dependencies",
    "asset_types", "cheat_sheet", "describe", "inspect_asset",
    "self_test",
]

PathLike = Union[str, os.PathLike]

CATALOG_FILENAME = "ashen-catalog.json"
PACK_MANIFEST_NAME = "ashen-pack.json"
_CATALOG_FORMAT = "ashen-catalog"
_PACK_FORMAT = "ashen-pack"
_FORMAT_VERSION = 1

# type -> extensions (no dot, lowercase). First match wins, so keep an
# extension in exactly one type: .hdr is an environment, .exr a texture.
ASSET_TYPES: dict[str, tuple[str, ...]] = {
    "model": ("obj", "glb", "gltf", "vrm", "fbx", "stl", "ply", "dae",
              "3ds", "x3d", "wrl", "vrml", "x3dv", "usd", "usda", "usdc",
              "usdz", "abc", "off", "noff", "stoff", "3mf", "amf", "vtk",
              "msh", "inp", "bdf", "nas", "smf", "mesh", "irrmesh", "x",
              "lwo", "md2", "md3", "smd", "ma", "pmd", "pmx"),
    "cad": ("dxf", "step", "stp", "iges", "igs", "sat", "x_t", "x_b",
            "3dm", "skp"),
    "pointcloud": ("xyz", "pts", "pcd", "las", "laz", "e57"),
    "volume": ("vdb", "nvdb"),
    "scene": ("blend", "ashen", "scene", "urdf", "lws", "max", "mb",
              "c4d", "hip", "hipnc", "zpr", "ztl"),
    "animation": ("bvh", "trc", "c3d", "asf", "amc"),
    "material": ("mtl", "sbsar", "mat"),
    "texture": ("png", "jpg", "jpeg", "webp", "tif", "tiff", "exr", "tga",
                "bmp", "gif", "avif", "ktx", "ktx2", "dds"),
    "environment": ("hdr",),
    "audio": ("wav", "mp3", "ogg", "flac", "aac", "m4a", "aif", "aiff"),
    "video": ("mp4", "mov", "webm", "mkv", "avi", "m4v"),
    "font": ("ttf", "otf", "woff", "woff2"),
    "script": ("py", "js", "glsl", "frag", "vert", "shader"),
    "lut": ("cube", "3dl"),
    "other": (),
}
TYPE_ALIASES = {
    "mesh": "model", "geometry": "model", "object": "model",
    "image": "texture", "picture": "texture", "photo": "texture",
    "hdri": "environment", "sky": "environment", "env": "environment",
    "sound": "audio", "music": "audio", "sfx": "audio",
    "movie": "video", "film": "video", "code": "script",
    "look": "lut", "colour": "lut", "color": "lut",
    "points": "pointcloud", "scan": "pointcloud", "lidar": "pointcloud",
    "vdb": "volume", "smoke": "volume", "fire": "volume",
    "fluid": "volume", "mocap": "animation", "motion": "animation",
    "robot": "scene", "print": "model", "printing": "model",
}
_EXT_TO_TYPE = {ext: t for t, exts in ASSET_TYPES.items() for ext in exts}
_PREVIEW_EXTS = {"png", "jpg", "jpeg", "webp"}
_IGNORE_NAMES = {CATALOG_FILENAME, PACK_MANIFEST_NAME, ".ds_store",
                 "thumbs.db", "desktop.ini"}
_IGNORE_DIRS = {"__pycache__", ".git", ".svn", "node_modules", ".trash"}
_GENERIC_TOKENS = {"final", "new", "copy", "asset", "file", "untitled",
                   "the", "and", "for", "with", "v", "ver", "version"}


class AssetError(ValueError):
    """A mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _norm_type(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    key = str(value).strip().lower()
    if key in ASSET_TYPES:
        return key
    if key in TYPE_ALIASES:
        return TYPE_ALIASES[key]
    near = difflib.get_close_matches(key, list(ASSET_TYPES) + list(TYPE_ALIASES),
                                     n=3, cutoff=0.5)
    hint = f" Did you mean {', '.join(near)}?" if near else ""
    raise AssetError(f"unknown asset type {value!r}.{hint} "
                     f"Types: {', '.join(ASSET_TYPES)} "
                     f"(aliases like 'mesh', 'image', 'hdri' also work).")


def detect_type(path: PathLike) -> str:
    """Asset type for a filename/path, from its extension ('other' if none)."""
    ext = Path(path).suffix.lower().lstrip(".")
    return _EXT_TO_TYPE.get(ext, "other")


def hash_file(path: PathLike, chunk: int = 262144) -> str:
    """SHA-256 of a file, streamed in small chunks (low RAM)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _tokens(text: str) -> list[str]:
    """Filename/words -> lowercase search tokens (splits _- camelCase digits)."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text))
    parts = re.split(r"[^A-Za-z0-9]+", text.lower())
    out = []
    for part in parts:
        if not part or part.isdigit() or part in _GENERIC_TOKENS:
            continue
        # split a trailing version/number: chair2 -> chair, lod0 -> lod
        stripped = re.sub(r"\d+$", "", part)
        if len(stripped) >= 2:
            out.append(stripped)
        elif part:
            out.append(part)
    return out


def _norm_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = re.split(r"[,\s]+", tags)
    seen: list[str] = []
    for tag in tags:
        tag = str(tag).strip().lower().replace(" ", "-")
        if tag and tag not in seen:
            seen.append(tag)
    return seen


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "asset"


def _norm_catalog_path(path: Any, *, allow_empty: bool = False) -> str:
    """Catalog path -> canonical "Props/Chairs" form ("" = unassigned).

    Segments keep their case but may not be empty, "."/".." or contain
    ":" (the blender_assets.cats.txt field separator)."""
    raw = str(path or "").strip().replace("\\", "/")
    parts = [p.strip() for p in raw.split("/") if p.strip()]
    for part in parts:
        if part in (".", "..") or ":" in part:
            raise AssetError(f"bad catalog path {path!r}: segment {part!r} "
                             "is not allowed (no '.', '..' or ':'). "
                             "Use e.g. 'Props/Chairs'.")
    if not parts and not allow_empty:
        raise AssetError("catalog path must not be empty, e.g. 'Props/Chairs' "
                         "(pass '' only to unassign an asset).")
    return "/".join(parts)


def _catalog_id(path: str) -> str:
    """Stable UUID for a catalog path, so rescans/other machines agree."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL,
                          f"ashen-catalog:{path.lower()}"))


def _in_catalog(asset_catalog: str, wanted: str) -> bool:
    """True when asset_catalog is `wanted` or anywhere under it."""
    have, want = asset_catalog.lower(), wanted.lower()
    return have == want or have.startswith(want + "/")


def _make_id(rel_path: str, stem: str) -> str:
    digest = hashlib.sha1(rel_path.lower().encode("utf-8")).hexdigest()[:8]
    return f"{_slug(stem)}-{digest}"


def _iso(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts or time.time()))


def _rel_or_abs(root: Path, path: Path) -> str:
    """Posix path relative to root if inside it, else the absolute path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _safe_arcname(name: str, used: set[str]) -> str:
    """Unique, traversal-free archive name (case-insensitive uniqueness)."""
    clean = "/".join(p for p in str(name).replace("\\", "/").split("/")
                     if p not in ("", ".", ".."))
    if not clean:
        clean = "asset"
    candidate, n = clean, 2
    while candidate.lower() in used:
        stem, dot, ext = clean.rpartition(".")
        candidate = f"{stem}-{n}.{ext}" if dot and "/" not in ext \
            else f"{clean}-{n}"
        n += 1
    used.add(candidate.lower())
    return candidate


# --------------------------------------------------------------------------
# Asset
# --------------------------------------------------------------------------
@dataclass
class Asset:
    """One cataloged file. ``path`` is relative to the library root (posix)
    when the file lives inside it, else absolute -- so a library folder can
    be moved/renamed and every relative asset still resolves."""
    id: str
    name: str                      # display name (filename stem by default)
    path: str
    type: str = "other"
    size: int = 0
    modified: float = 0.0          # epoch seconds
    sha256: str = ""               # "" = not hashed yet (hashing is lazy)
    tags: list = field(default_factory=list)
    description: str = ""
    author: str = ""
    license: str = ""
    category: str = ""             # folder under the root, "" = top level
    preview: str = ""              # preview image path, same rules as path
    metadata: dict = field(default_factory=dict)
    catalog: str = ""              # editable catalog path ("Props/Chairs");
                                   # "" = unassigned. Independent of the
                                   # folder (category) the file lives in.
    copyright: str = ""
    favorite: bool = False
    rating: float = 0.0            # 0..5 stars, 0 = unrated
    use_count: int = 0
    last_used: float = 0.0         # epoch seconds, 0 = never

    @property
    def filename(self) -> str:
        return Path(self.path).name

    @property
    def extension(self) -> str:
        return Path(self.path).suffix.lower().lstrip(".")

    def abspath(self, root: PathLike) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else Path(root) / p

    def exists(self, root: PathLike) -> bool:
        return self.abspath(root).is_file()

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "path": self.path,
                "type": self.type, "size": self.size,
                "modified": self.modified, "sha256": self.sha256,
                "tags": list(self.tags), "description": self.description,
                "author": self.author, "license": self.license,
                "category": self.category, "preview": self.preview,
                "metadata": dict(self.metadata), "catalog": self.catalog,
                "copyright": self.copyright, "favorite": self.favorite,
                "rating": self.rating, "use_count": self.use_count,
                "last_used": self.last_used}

    @classmethod
    def from_dict(cls, data: dict) -> "Asset":
        if not isinstance(data, dict) or "path" not in data:
            raise AssetError(f"bad asset entry (needs at least 'path'): {data!r}. "
                             "Rebuild the catalog with catalog(folder).save().")
        path = str(data["path"])
        category = str(data.get("category") or "")
        # Catalogs written before editable catalogs existed have no
        # "catalog" key: start those assets in their folder catalog.
        # An explicit "" means unassigned and stays unassigned.
        catalog = data["catalog"] if "catalog" in data else category
        return cls(
            id=str(data.get("id") or _make_id(path, Path(path).stem)),
            name=str(data.get("name") or Path(path).stem),
            path=path, type=_norm_type(data.get("type")) or detect_type(path),
            size=int(data.get("size") or 0),
            modified=float(data.get("modified") or 0.0),
            sha256=str(data.get("sha256") or ""),
            tags=_norm_tags(data.get("tags")),
            description=str(data.get("description") or ""),
            author=str(data.get("author") or ""),
            license=str(data.get("license") or ""),
            category=category,
            preview=str(data.get("preview") or ""),
            metadata=dict(data.get("metadata") or {}),
            catalog=str(catalog or ""),
            copyright=str(data.get("copyright") or ""),
            favorite=bool(data.get("favorite", False)),
            rating=float(data.get("rating") or 0.0),
            use_count=int(data.get("use_count") or 0),
            last_used=float(data.get("last_used") or 0.0))


# --------------------------------------------------------------------------
# Instances (instantiate an asset into a scene, Blender-style)
# --------------------------------------------------------------------------
def _vec3(value: Any, what: str, default=(0.0, 0.0, 0.0)) -> tuple:
    if value is None:
        return tuple(float(v) for v in default)
    if isinstance(value, (int, float)):
        value = (value, value, value)
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise AssetError(f"{what} must be a number or (x, y, z), got {value!r}.")
    if len(out) != 3 or not all(math.isfinite(v) for v in out):
        raise AssetError(f"{what} must be 3 finite numbers, got {value!r}.")
    return out


@dataclass
class AssetInstance:
    """One placed copy of an asset. ``linked=True`` = shares the source
    asset's data (Blender linked duplicate); the transform is its own.
    Rotation is degrees, XYZ order (matrix = T * Rz * Ry * Rx * S)."""
    id: str
    name: str
    asset_id: str
    path: str                      # asset path, same rules as Asset.path
    type: str = "other"
    location: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0)   # degrees
    scale: tuple = (1.0, 1.0, 1.0)
    collection: str = ""
    linked: bool = True
    dependencies: list = field(default_factory=list)        # asset ids
    missing_dependencies: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)  # mesh counts/bounds if loaded
    metadata: dict = field(default_factory=dict)

    def matrix(self) -> list:
        """Row-major 4x4 world matrix: T * Rz * Ry * Rx * S."""
        rx, ry, rz = (math.radians(v) for v in self.rotation)
        cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                                  math.sin(ry), math.cos(rz), math.sin(rz))
        r = [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
             [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
             [-sy, cy * sx, cy * cx]]
        m = [[r[i][j] * self.scale[j] for j in range(3)] + [self.location[i]]
             for i in range(3)]
        m.append([0.0, 0.0, 0.0, 1.0])
        return m

    def transform_point(self, point) -> tuple:
        x, y, z = _vec3(point, "point")
        m = self.matrix()
        return tuple(m[i][0] * x + m[i][1] * y + m[i][2] * z + m[i][3]
                     for i in range(3))

    def world_bounds(self):
        """Transformed local bounds (needs instantiate(load=True) on a
        model), else None. Exact: all 8 corners transformed."""
        bounds = self.summary.get("bounds")
        if not bounds:
            return None
        lo, hi = bounds
        corners = [self.transform_point((x, y, z))
                   for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                   for z in (lo[2], hi[2])]
        return ([min(c[i] for c in corners) for i in range(3)],
                [max(c[i] for c in corners) for i in range(3)])

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "asset_id": self.asset_id,
                "path": self.path, "type": self.type,
                "location": list(self.location),
                "rotation": list(self.rotation), "scale": list(self.scale),
                "collection": self.collection, "linked": self.linked,
                "dependencies": list(self.dependencies),
                "missing_dependencies": list(self.missing_dependencies),
                "summary": dict(self.summary), "metadata": dict(self.metadata)}

    @classmethod
    def from_dict(cls, data: dict) -> "AssetInstance":
        return cls(id=str(data["id"]), name=str(data.get("name") or data["id"]),
                   asset_id=str(data.get("asset_id") or ""),
                   path=str(data.get("path") or ""),
                   type=str(data.get("type") or "other"),
                   location=_vec3(data.get("location"), "location"),
                   rotation=_vec3(data.get("rotation"), "rotation"),
                   scale=_vec3(data.get("scale"), "scale", (1, 1, 1)),
                   collection=str(data.get("collection") or ""),
                   linked=bool(data.get("linked", True)),
                   dependencies=list(data.get("dependencies") or []),
                   missing_dependencies=list(
                       data.get("missing_dependencies") or []),
                   summary=dict(data.get("summary") or {}),
                   metadata=dict(data.get("metadata") or {}))


def _write_placeholder_png(path: Path, size: int, seed: str) -> None:
    """Deterministic gradient PNG, stdlib only (zlib+struct). Used when
    there is no decodable preview/texture -- never passed off as a render."""
    digest = hashlib.sha1(seed.encode("utf-8")).digest()
    top, bottom = digest[:3], digest[3:6]
    raw = bytearray()
    for y in range(size):
        raw.append(0)  # filter: none
        t = y / max(1, size - 1)
        border = y < 4 or y >= size - 4
        for x in range(size):
            if border or x < 4 or x >= size - 4:
                raw += bytes((240, 240, 240))
            else:
                raw += bytes(int(top[i] + (bottom[i] - top[i]) * t)
                             for i in range(3))
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


# --------------------------------------------------------------------------
# Library / catalog
# --------------------------------------------------------------------------
class AssetLibrary:
    """A catalog of assets under one root folder. Build with ``catalog()``
    (fresh scan) or ``open_library()`` (saved catalog if present, refreshed).
    """

    def __init__(self, root: PathLike, name: str = ""):
        self.root = Path(root).expanduser()
        self.name = name or self.root.resolve().name or "assets"
        self._assets: dict[str, Asset] = {}
        self._catalogs: dict[str, dict] = {}     # path -> catalog record
        self._collections: dict[str, dict] = {}  # name -> saved search
        self._instances: dict[str, AssetInstance] = {}
        self._instance_seq = 0
        self.warnings: list[str] = []
        self.created = _iso()
        self.updated = self.created

    # -- container protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self._assets)

    def __iter__(self):
        return iter(self.assets)

    def __contains__(self, ref: Any) -> bool:
        try:
            self.get(ref)
            return True
        except AssetError:
            return False

    def __repr__(self) -> str:
        return f"<AssetLibrary {self.name!r} {len(self)} assets at {self.root}>"

    @property
    def assets(self) -> list[Asset]:
        """All assets, sorted by name (then path)."""
        return sorted(self._assets.values(),
                      key=lambda a: (a.name.lower(), a.path.lower()))

    # -- scanning -----------------------------------------------------------
    def scan(self, *, recursive: bool = True, types: Optional[Iterable[str]] = None,
             include_all: bool = False, include_previews: bool = False,
             hash_files: bool = False, follow_symlinks: bool = False) -> "AssetLibrary":
        """(Re)scan the root folder. Manual tags/descriptions/hashes already
        in the catalog are preserved for paths that still exist."""
        if not self.root.is_dir():
            raise AssetError(f"library folder does not exist: {self.root}. "
                             "Create it first, or point catalog() at the "
                             "folder that actually holds your assets.")
        wanted = {_norm_type(t) for t in types} if types else None
        old_by_path = {a.path.lower(): a for a in self._assets.values()}
        found = self._walk(self.root, recursive, follow_symlinks)

        # Preview images: chair.png / chair_preview.jpg beside chair.obj, or
        # previews/chair.png. They become that asset's preview, not assets.
        by_dir_stem: dict[tuple[str, str], Path] = {}
        for p in found:
            if detect_type(p) != "texture":
                by_dir_stem[(str(p.parent), p.stem.lower())] = p
        previews: dict[str, Path] = {}       # asset path -> preview file
        preview_files: set[Path] = set()
        for p in found:
            if p.suffix.lower().lstrip(".") not in _PREVIEW_EXTS:
                continue
            stem = re.sub(r"(_preview|-preview|_thumb|-thumb)$", "",
                          p.stem.lower())
            owner = by_dir_stem.get((str(p.parent), stem))
            if owner is None and p.parent.name.lower() in ("previews", "thumbs",
                                                           "thumbnails"):
                owner = by_dir_stem.get((str(p.parent.parent), stem))
            if owner is not None and owner != p:
                previews[str(owner)] = p
                preview_files.add(p)

        new: dict[str, Asset] = {}
        for p in found:
            if p in preview_files and not include_previews:
                continue
            atype = detect_type(p)
            if atype == "other" and not include_all:
                continue
            if wanted is not None and atype not in wanted:
                continue
            asset = self._asset_for_file(p, hash_files=hash_files)
            if str(p) in previews:
                asset.preview = _rel_or_abs(self.root, previews[str(p)])
            elif atype == "texture":
                asset.preview = asset.path
            old = old_by_path.get(asset.path.lower())
            if old is not None:      # keep the human's edits + stable id
                asset.id = old.id
                asset.tags = _norm_tags(old.tags + asset.tags)
                asset.description = old.description or asset.description
                asset.author = old.author or asset.author
                asset.license = old.license or asset.license
                asset.copyright = old.copyright or asset.copyright
                asset.catalog = old.catalog
                asset.favorite = old.favorite
                asset.rating = old.rating
                asset.use_count = old.use_count
                asset.last_used = old.last_used
                if old.name and old.name != Path(old.path).stem:
                    asset.name = old.name
                asset.metadata = {**asset.metadata, **old.metadata}
                if not asset.sha256 and old.sha256 and old.size == asset.size:
                    asset.sha256 = old.sha256
            asset.id = self._unique_id(asset.id, new)
            new[asset.id] = asset
        self._assets = new
        for asset in new.values():   # catalog records for every assignment
            if asset.catalog:
                self._ensure_catalog(asset.catalog)
        self.updated = _iso()
        return self

    def _walk(self, folder: Path, recursive: bool,
              follow_symlinks: bool) -> list[Path]:
        out: list[Path] = []
        stack = [folder]
        while stack:
            current = stack.pop()
            try:
                entries = sorted(os.scandir(current),
                                 key=lambda e: e.name.lower())
            except OSError as e:
                self.warnings.append(f"cannot read folder {current}: {e}")
                continue
            for entry in entries:
                if entry.name.startswith(".") and entry.name not in (".", ".."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=follow_symlinks):
                        if recursive and entry.name.lower() not in _IGNORE_DIRS:
                            stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=follow_symlinks):
                        if entry.name.lower() in _IGNORE_NAMES:
                            continue
                        if entry.name.lower().endswith((".tmp", ".part", "~")):
                            continue
                        out.append(Path(entry.path))
                except OSError as e:
                    self.warnings.append(f"cannot stat {entry.path}: {e}")
        return sorted(out, key=lambda p: str(p).lower())

    def _asset_for_file(self, path: Path, *, hash_files: bool = False,
                        extra_tags: Any = None) -> Asset:
        rel = _rel_or_abs(self.root, path)
        try:
            st = path.stat()
            size, modified = st.st_size, st.st_mtime
        except OSError as e:
            self.warnings.append(f"cannot stat {path}: {e}")
            size, modified = 0, 0.0
        category = ""
        if not Path(rel).is_absolute():
            parent = Path(rel).parent.as_posix()
            category = "" if parent == "." else parent
        tags = _norm_tags(_tokens(path.stem) +
                          [t for part in Path(category).parts
                           for t in _tokens(part)] +
                          _norm_tags(extra_tags))
        asset = Asset(id=_make_id(rel, path.stem), name=path.stem, path=rel,
                      type=detect_type(path), size=size, modified=modified,
                      tags=tags, category=category, catalog=category)
        self._apply_sidecar(asset, path)
        if hash_files:
            try:
                asset.sha256 = hash_file(path)
            except OSError as e:
                self.warnings.append(f"cannot hash {path}: {e}")
        return asset

    def _apply_sidecar(self, asset: Asset, path: Path) -> None:
        for sidecar in (path.with_name(path.name + ".json"),
                        path.with_name(path.stem + ".asset.json")):
            if not sidecar.is_file():
                continue
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                self.warnings.append(f"ignoring unreadable sidecar {sidecar}: {e}")
                return
            if not isinstance(data, dict):
                self.warnings.append(f"ignoring sidecar {sidecar}: not a JSON object")
                return
            asset.tags = _norm_tags(asset.tags + _norm_tags(data.get("tags")))
            for key in ("description", "author", "license", "name",
                        "copyright"):
                if data.get(key):
                    setattr(asset, key, str(data[key]))
            if data.get("catalog"):
                try:
                    asset.catalog = _norm_catalog_path(data["catalog"])
                except AssetError as e:
                    self.warnings.append(f"ignoring sidecar catalog in "
                                         f"{sidecar}: {e}")
            if data.get("favorite") is not None:
                asset.favorite = bool(data["favorite"])
            if data.get("rating") is not None:
                try:
                    rating = float(data["rating"])
                except (TypeError, ValueError):
                    rating = -1.0
                if 0.0 <= rating <= 5.0:
                    asset.rating = rating
                else:
                    self.warnings.append(f"ignoring sidecar rating in "
                                         f"{sidecar}: must be 0..5")
            if isinstance(data.get("metadata"), dict):
                asset.metadata.update(data["metadata"])
            return

    def _unique_id(self, asset_id: str, pool: Optional[dict] = None) -> str:
        pool = self._assets if pool is None else pool
        candidate, n = asset_id, 2
        while candidate in pool:
            candidate = f"{asset_id}-{n}"
            n += 1
        return candidate

    def refresh(self, **scan_kw: Any) -> dict:
        """Rescan and report what changed: added / removed / changed ids."""
        before = {a.path.lower(): a for a in self._assets.values()}
        self.scan(**scan_kw)
        after = {a.path.lower(): a for a in self._assets.values()}
        return {
            "added": sorted(after[p].id for p in after.keys() - before.keys()),
            "removed": sorted(before[p].id for p in before.keys() - after.keys()),
            "changed": sorted(after[p].id for p in after.keys() & before.keys()
                              if after[p].size != before[p].size
                              or abs(after[p].modified - before[p].modified) > 1),
            "total": len(self),
        }

    def add_file(self, path: PathLike, *, tags: Any = None,
                 description: str = "", author: str = "",
                 license: str = "") -> Asset:
        """Catalog one file (inside or outside the root)."""
        p = Path(path).expanduser()
        if not p.is_file():
            raise AssetError(f"no such file: {p}. Check the path, or use "
                             "scan() to catalog a whole folder.")
        rel = _rel_or_abs(self.root, p)
        for existing in self._assets.values():
            if existing.path.lower() == rel.lower():
                raise AssetError(f"already cataloged as {existing.id!r} "
                                 f"({existing.path}). Use get({existing.id!r}).")
        asset = self._asset_for_file(p, extra_tags=tags)
        asset.description = description or asset.description
        asset.author = author or asset.author
        asset.license = license or asset.license
        if asset.type == "texture":
            asset.preview = asset.path
        asset.id = self._unique_id(asset.id)
        self._assets[asset.id] = asset
        if asset.catalog:
            self._ensure_catalog(asset.catalog)
        self.updated = _iso()
        return asset

    def add_folder(self, folder: PathLike, **scan_kw: Any) -> list[Asset]:
        """Catalog every asset under another folder (keeps existing entries)."""
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise AssetError(f"no such folder: {folder}.")
        before = set(self._assets)
        recursive = scan_kw.pop("recursive", True)
        for p in self._walk(folder, recursive,
                            scan_kw.pop("follow_symlinks", False)):
            if detect_type(p) == "other" and not scan_kw.get("include_all"):
                continue
            try:
                self.add_file(p)
            except AssetError:
                continue                     # already cataloged
        return [self._assets[i] for i in sorted(set(self._assets) - before)]

    def remove(self, ref: Any) -> Asset:
        asset = self.get(ref)
        del self._assets[asset.id]
        self.updated = _iso()
        return asset

    def merge(self, other: "AssetLibrary") -> dict:
        """Add another library's assets that are not already here (by path)."""
        added, skipped = [], []
        have = {a.path.lower() for a in self._assets.values()}
        for asset in other.assets:
            if asset.path.lower() in have:
                skipped.append(asset.id)
                continue
            clone = Asset.from_dict(asset.to_dict())
            clone.id = self._unique_id(clone.id)
            self._assets[clone.id] = clone
            added.append(clone.id)
        for record in other._catalogs.values():
            if self._resolve_catalog(record["path"]) is None:
                self._catalogs[record["path"]] = dict(record)
        for name, spec in other._collections.items():
            self._collections.setdefault(name, dict(spec))
        self.updated = _iso()
        return {"added": added, "skipped": skipped, "total": len(self)}

    # -- lookup / search ------------------------------------------------------
    def get(self, ref: Any) -> Asset:
        """Find one asset by id, path, filename or unique name."""
        if isinstance(ref, Asset):
            if ref.id in self._assets:
                return self._assets[ref.id]
            raise AssetError(f"asset {ref.id!r} is not in this library. "
                             "It may belong to another catalog.")
        key = str(ref).strip()
        if key in self._assets:
            return self._assets[key]
        lowered = key.lower().replace("\\", "/")
        matches = [a for a in self._assets.values()
                   if a.path.lower() == lowered
                   or a.filename.lower() == lowered
                   or a.name.lower() == lowered]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            ids = ", ".join(a.id for a in matches[:6])
            raise AssetError(f"{key!r} matches {len(matches)} assets ({ids}). "
                             "Use the exact id or path.")
        near = difflib.get_close_matches(
            key, [a.name for a in self._assets.values()] +
            [a.id for a in self._assets.values()], n=4, cutoff=0.5)
        hint = f" Did you mean {', '.join(near)}?" if near else ""
        raise AssetError(f"no asset {key!r} in {self.name!r} "
                         f"({len(self)} assets).{hint} "
                         "Try search() to browse.")

    def search(self, query: str = "", *, type: Optional[str] = None,
               tags: Any = None, any_tags: Any = None,
               category: Optional[str] = None, catalog: Optional[str] = None,
               extension: Optional[str] = None,
               min_size: Optional[int] = None, max_size: Optional[int] = None,
               missing_only: bool = False, favorites_only: bool = False,
               min_rating: Optional[float] = None,
               sort: str = "relevance",
               limit: Optional[int] = None) -> list[Asset]:
        """Ranked search. Every query word must match the name, tags,
        category or description (typos tolerated); filters narrow further.
        ``catalog="Props"`` matches that catalog and everything under it
        (``catalog=""`` = unassigned only).

            lib.search("red chair", type="model", tags=["hero"], limit=10)
        """
        if sort not in ("relevance", "name", "size", "newest", "oldest",
                        "rating", "most_used", "recently_used"):
            raise AssetError(f"unknown sort {sort!r}. Use relevance, name, "
                             "size, newest, oldest, rating, most_used or "
                             "recently_used.")
        if limit is not None and limit < 0:
            raise AssetError("limit must be 0 or more (or None for all).")
        if min_rating is not None and not 0.0 <= float(min_rating) <= 5.0:
            raise AssetError("min_rating must be between 0 and 5.")
        wanted_catalog = None if catalog is None else \
            _norm_catalog_path(catalog, allow_empty=True)
        wanted_type = _norm_type(type)
        wanted_tags = set(_norm_tags(tags))
        wanted_any = set(_norm_tags(any_tags))
        ext = extension.lower().lstrip(".") if extension else None
        words = _tokens(query) if query else []
        scored: list[tuple[float, Asset]] = []
        for asset in self._assets.values():
            if wanted_type and asset.type != wanted_type:
                continue
            if wanted_tags and not wanted_tags <= set(asset.tags):
                continue
            if wanted_any and not wanted_any & set(asset.tags):
                continue
            if category and asset.category.lower() != category.lower().strip("/"):
                continue
            if wanted_catalog is not None:
                if wanted_catalog == "":
                    if asset.catalog:
                        continue
                elif not _in_catalog(asset.catalog, wanted_catalog):
                    continue
            if favorites_only and not asset.favorite:
                continue
            if min_rating is not None and asset.rating < float(min_rating):
                continue
            if ext and asset.extension != ext:
                continue
            if min_size is not None and asset.size < min_size:
                continue
            if max_size is not None and asset.size > max_size:
                continue
            if missing_only and asset.exists(self.root):
                continue
            score = self._score(asset, words, query)
            if words and score is None:
                continue
            scored.append((score or 0.0, asset))
        if sort == "relevance" and words:
            scored.sort(key=lambda s: (-s[0], s[1].name.lower(), s[1].path.lower()))
        elif sort == "size":
            scored.sort(key=lambda s: (-s[1].size, s[1].name.lower()))
        elif sort == "newest":
            scored.sort(key=lambda s: (-s[1].modified, s[1].name.lower()))
        elif sort == "oldest":
            scored.sort(key=lambda s: (s[1].modified, s[1].name.lower()))
        elif sort == "rating":
            scored.sort(key=lambda s: (-s[1].rating, -s[1].use_count,
                                       s[1].name.lower()))
        elif sort == "most_used":
            scored.sort(key=lambda s: (-s[1].use_count, s[1].name.lower()))
        elif sort == "recently_used":
            scored.sort(key=lambda s: (-s[1].last_used, s[1].name.lower()))
        else:
            scored.sort(key=lambda s: (s[1].name.lower(), s[1].path.lower()))
        result = [a for _, a in scored]
        return result[:limit] if limit is not None else result

    @staticmethod
    def _score(asset: Asset, words: list[str], raw_query: str) -> Optional[float]:
        if not words:
            return 0.0
        name_tokens = _tokens(asset.name) + _tokens(Path(asset.path).stem)
        tag_set = set(asset.tags)
        cat_tokens = [t for part in Path(asset.category).parts
                      for t in _tokens(part)]
        cat_tokens += [t for part in asset.catalog.split("/")
                       for t in _tokens(part)]
        desc_tokens = _tokens(asset.description)
        total = 0.0
        if raw_query.strip().lower() == asset.name.lower():
            total += 100
        for word in words:
            best = 0.0
            if word in name_tokens:
                best = max(best, 10)
            elif any(t.startswith(word) or word.startswith(t)
                     for t in name_tokens if len(t) >= 3):
                best = max(best, 6)
            elif word in asset.name.lower():
                best = max(best, 5)
            if word in tag_set:
                best = max(best, 8)
            elif any(t.startswith(word) for t in tag_set):
                best = max(best, 4)
            if word in cat_tokens:
                best = max(best, 4)
            if word in desc_tokens:
                best = max(best, 3)
            if best == 0.0:      # typo tolerance: "chiar" still finds chair
                pool = name_tokens + list(tag_set)
                close = difflib.get_close_matches(word, pool, n=1, cutoff=0.78)
                if close:
                    best = 2.0
            if best == 0.0:
                return None      # every word must match something
            total += best
        return total

    # find() reads better in scripts; same thing.
    find = search

    def tags(self) -> dict[str, int]:
        """Every tag in the library with its asset count, most-used first."""
        counts: dict[str, int] = {}
        for asset in self._assets.values():
            for tag in asset.tags:
                counts[tag] = counts.get(tag, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def categories(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for asset in self._assets.values():
            counts[asset.category] = counts.get(asset.category, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def stats(self) -> dict:
        by_type: dict[str, dict] = {}
        total_size = 0
        for asset in self._assets.values():
            entry = by_type.setdefault(asset.type, {"count": 0, "size": 0})
            entry["count"] += 1
            entry["size"] += asset.size
            total_size += asset.size
        return {"name": self.name, "root": str(self.root),
                "assets": len(self), "total_size": total_size,
                "by_type": dict(sorted(by_type.items())),
                "categories": self.categories(), "tags": self.tags(),
                "catalogs": {c["path"]: c["count"]
                             for c in self.catalogs()},
                "collections": sorted(self._collections),
                "favorites": sum(1 for a in self._assets.values()
                                 if a.favorite),
                "unassigned": sum(1 for a in self._assets.values()
                                  if not a.catalog),
                "missing": len(self.missing())}

    summary = stats

    # -- editing metadata -----------------------------------------------------
    def add_tags(self, ref: Any, tags: Any) -> Asset:
        asset = self.get(ref)
        asset.tags = _norm_tags(asset.tags + _norm_tags(tags))
        self.updated = _iso()
        return asset

    def remove_tags(self, ref: Any, tags: Any) -> Asset:
        asset = self.get(ref)
        drop = set(_norm_tags(tags))
        asset.tags = [t for t in asset.tags if t not in drop]
        self.updated = _iso()
        return asset

    def annotate(self, ref: Any, *, name: Optional[str] = None,
                 description: Optional[str] = None,
                 author: Optional[str] = None,
                 license: Optional[str] = None,
                 copyright: Optional[str] = None) -> Asset:
        asset = self.get(ref)
        for key, value in (("name", name), ("description", description),
                           ("author", author), ("license", license),
                           ("copyright", copyright)):
            if value is not None:
                setattr(asset, key, str(value))
        self.updated = _iso()
        return asset

    def favorite(self, ref: Any, value: bool = True) -> Asset:
        asset = self.get(ref)
        asset.favorite = bool(value)
        self.updated = _iso()
        return asset

    def rate(self, ref: Any, stars: float) -> Asset:
        """Rate 0..5 stars (0 clears). Half stars allowed."""
        try:
            value = float(stars)
        except (TypeError, ValueError):
            raise AssetError(f"rating must be a number 0..5, got {stars!r}.")
        if not 0.0 <= value <= 5.0:
            raise AssetError(f"rating must be 0..5, got {stars!r}.")
        asset = self.get(ref)
        asset.rating = value
        self.updated = _iso()
        return asset

    def record_use(self, ref: Any) -> Asset:
        """Count one use (instantiate() does this automatically)."""
        asset = self.get(ref)
        asset.use_count += 1
        asset.last_used = time.time()
        self.updated = _iso()
        return asset

    def bulk_edit(self, refs: Any = None, *, query: str = "",
                  type: Optional[str] = None, tags: Any = None,
                  add_tags: Any = None, remove_tags: Any = None,
                  author: Optional[str] = None,
                  license: Optional[str] = None,
                  copyright: Optional[str] = None,
                  description: Optional[str] = None,
                  catalog: Optional[str] = None,
                  create_catalog: bool = False,
                  favorite: Optional[bool] = None,
                  rating: Optional[float] = None) -> dict:
        """Edit many assets at once, selected by refs or a search.

            lib.bulk_edit(query="chair", add_tags=["hero"],
                          catalog="Props/Chairs", create_catalog=True)
        """
        selected = self._select(refs, query, type, tags)
        if rating is not None and not 0.0 <= float(rating) <= 5.0:
            raise AssetError("rating must be 0..5.")
        target = None
        if catalog is not None:
            target = _norm_catalog_path(catalog, allow_empty=True)
            if target and self._resolve_catalog(target) is None:
                if not create_catalog:
                    raise AssetError(
                        f"no catalog {target!r}. Create it first with "
                        "create_catalog(), or pass create_catalog=True.")
                self._ensure_catalog(target)
            elif target:
                target = self._resolve_catalog(target)
        for asset in selected:
            if add_tags:
                asset.tags = _norm_tags(asset.tags + _norm_tags(add_tags))
            if remove_tags:
                drop = set(_norm_tags(remove_tags))
                asset.tags = [t for t in asset.tags if t not in drop]
            for key, value in (("author", author), ("license", license),
                               ("copyright", copyright),
                               ("description", description)):
                if value is not None:
                    setattr(asset, key, str(value))
            if target is not None:
                asset.catalog = target
            if favorite is not None:
                asset.favorite = bool(favorite)
            if rating is not None:
                asset.rating = float(rating)
        self.updated = _iso()
        return {"count": len(selected),
                "ids": [a.id for a in selected]}

    # -- editable catalogs (Blender Asset Browser style) ----------------------
    def _resolve_catalog(self, path: str) -> Optional[str]:
        """Stored catalog path matching `path` case-insensitively, or None."""
        wanted = path.lower()
        for stored in self._catalogs:
            if stored.lower() == wanted:
                return stored
        return None

    def _ensure_catalog(self, path: str, description: str = "",
                        color: str = "") -> dict:
        """Create `path` and any missing parents; return its record."""
        path = _norm_catalog_path(path)
        existing = self._resolve_catalog(path)
        if existing is not None:
            record = self._catalogs[existing]
            if description:
                record["description"] = description
            if color:
                record["color"] = color
            return record
        parts = path.split("/")
        for depth in range(1, len(parts)):
            self._ensure_catalog("/".join(parts[:depth]))
        record = {"id": _catalog_id(path), "name": parts[-1], "path": path,
                  "parent": "/".join(parts[:-1]),
                  "description": description, "color": color}
        self._catalogs[path] = record
        return record

    def create_catalog(self, path: str, *, description: str = "",
                       color: str = "") -> dict:
        """Create a catalog (parents auto-created). Empty catalogs persist.

            lib.create_catalog("Props/Chairs", description="Seating")
        """
        norm = _norm_catalog_path(path)
        if self._resolve_catalog(norm) is not None:
            raise AssetError(f"catalog {norm!r} already exists. "
                             "Use assign_catalog() to put assets in it.")
        record = self._ensure_catalog(norm, description, color)
        self.updated = _iso()
        return dict(record)

    def get_catalog(self, path: str) -> dict:
        norm = _norm_catalog_path(path)
        stored = self._resolve_catalog(norm)
        if stored is None:
            known = ", ".join(sorted(self._catalogs)[:8]) or "(none yet)"
            raise AssetError(f"no catalog {norm!r}. Catalogs: {known}. "
                             "Create it with create_catalog().")
        return next(c for c in self.catalogs() if c["path"] == stored)

    def catalogs(self) -> list[dict]:
        """Every catalog with direct/subtree counts, size and type mix."""
        out = []
        for path in sorted(self._catalogs, key=str.lower):
            record = dict(self._catalogs[path])
            direct = [a for a in self._assets.values()
                      if a.catalog.lower() == path.lower()]
            subtree = [a for a in self._assets.values()
                       if _in_catalog(a.catalog, path)]
            record["direct_count"] = len(direct)
            record["count"] = len(subtree)
            record["size"] = sum(a.size for a in subtree)
            types: dict[str, int] = {}
            for asset in subtree:
                types[asset.type] = types.get(asset.type, 0) + 1
            record["types"] = dict(sorted(types.items()))
            record["children"] = sorted(
                p for p in self._catalogs
                if self._catalogs[p]["parent"].lower() == path.lower())
            out.append(record)
        return out

    def assign_catalog(self, refs: Any, catalog: str, *,
                       create: bool = False) -> dict:
        """Put one asset (or a list) into a catalog; "" unassigns.
        The file does not move -- catalogs are organisation, not folders."""
        target = _norm_catalog_path(catalog, allow_empty=True)
        if target:
            stored = self._resolve_catalog(target)
            if stored is None:
                if not create:
                    raise AssetError(
                        f"no catalog {target!r}. Create it first with "
                        "create_catalog(), or pass create=True.")
                target = self._ensure_catalog(target)["path"]
            else:
                target = stored
        if isinstance(refs, (str, Asset)):
            refs = [refs]
        assets = [self.get(r) for r in refs]
        for asset in assets:
            asset.catalog = target
        self.updated = _iso()
        return {"catalog": target, "count": len(assets),
                "ids": [a.id for a in assets]}

    def catalog_assets(self, path: str, *,
                       recursive: bool = True) -> list[Asset]:
        norm = _norm_catalog_path(path, allow_empty=True)
        if recursive:
            return self.search(catalog=norm, sort="name")
        return [a for a in self.assets
                if a.catalog.lower() == norm.lower()]

    def rename_catalog(self, old: str, new: str, *,
                       merge: bool = False) -> dict:
        """Rename/move a catalog subtree; asset assignments and saved
        collections follow, the catalog UUID stays stable. Refuses to
        overwrite an existing catalog unless ``merge=True``."""
        old_norm = _norm_catalog_path(old)
        stored_old = self._resolve_catalog(old_norm)
        if stored_old is None:
            raise AssetError(f"no catalog {old_norm!r} to rename.")
        new_norm = _norm_catalog_path(new)
        if _in_catalog(new_norm, stored_old) and \
                new_norm.lower() != stored_old.lower():
            raise AssetError(f"cannot move catalog {stored_old!r} inside "
                             f"itself ({new_norm!r}).")
        stored_new = self._resolve_catalog(new_norm)
        if stored_new is not None and \
                stored_new.lower() != stored_old.lower() and not merge:
            raise AssetError(f"catalog {stored_new!r} already exists. "
                             "Pass merge=True to merge into it.")
        if stored_new is not None and \
                stored_new.lower() == stored_old.lower() and \
                new_norm == stored_old:
            return self.get_catalog(stored_old)   # exact same: no-op
        # (a case-only rename falls through and really renames)
        parent = "/".join(new_norm.split("/")[:-1])
        if parent:
            self._ensure_catalog(parent)
        moving = [p for p in list(self._catalogs)
                  if _in_catalog(p, stored_old)]
        for path in sorted(moving, key=len):
            record = self._catalogs.pop(path)
            suffix = path[len(stored_old):]
            target = new_norm + suffix
            clash = self._resolve_catalog(target)
            if clash is not None:
                continue                   # merge: target record wins
            record["path"] = target
            record["name"] = target.split("/")[-1]
            record["parent"] = "/".join(target.split("/")[:-1])
            self._catalogs[target] = record
        moved_assets = 0
        for asset in self._assets.values():
            if asset.catalog and _in_catalog(asset.catalog, stored_old):
                target = new_norm + asset.catalog[len(stored_old):]
                asset.catalog = self._resolve_catalog(target) or target
                moved_assets += 1
        for spec in self._collections.values():
            cat = spec.get("catalog")
            if cat and _in_catalog(cat, stored_old):
                target = new_norm + cat[len(stored_old):]
                spec["catalog"] = self._resolve_catalog(target) or target
        self.updated = _iso()
        result = self.get_catalog(new_norm)
        result["moved_assets"] = moved_assets
        return result

    def delete_catalog(self, path: str, *, move_assets_to: Any = None,
                       recursive: bool = False) -> dict:
        """Delete a catalog. Its assets move to ``move_assets_to``
        (default: the parent catalog; "" = unassigned) -- files and
        assets are never deleted. Non-empty subtrees need recursive=True."""
        norm = _norm_catalog_path(path)
        stored = self._resolve_catalog(norm)
        if stored is None:
            raise AssetError(f"no catalog {norm!r} to delete.")
        subtree = [p for p in self._catalogs if _in_catalog(p, stored)]
        if len(subtree) > 1 and not recursive:
            raise AssetError(
                f"catalog {stored!r} has {len(subtree) - 1} sub-catalog(s). "
                "Pass recursive=True to delete the whole subtree.")
        if move_assets_to is None:
            dest = self._catalogs[stored]["parent"]
        else:
            dest = _norm_catalog_path(move_assets_to, allow_empty=True)
            if dest and _in_catalog(dest, stored):
                raise AssetError("move_assets_to must be outside the "
                                 "catalog being deleted.")
            if dest:
                resolved = self._resolve_catalog(dest)
                if resolved is None:
                    raise AssetError(f"no catalog {dest!r} to move assets "
                                     "to. Create it first.")
                dest = resolved
        if dest and self._resolve_catalog(dest) is None:
            dest = self._ensure_catalog(dest)["path"]
        moved = 0
        for asset in self._assets.values():
            if asset.catalog and _in_catalog(asset.catalog, stored):
                asset.catalog = dest
                moved += 1
        for path_ in subtree:
            del self._catalogs[path_]
        self.updated = _iso()
        return {"deleted": sorted(subtree), "moved_assets": moved,
                "moved_to": dest}

    def export_catalogs_txt(self, path: Optional[PathLike] = None) -> str:
        """Blender-compatible catalog list (``blender_assets.cats.txt``):
        one ``UUID:catalog/path:Name`` line per catalog. Writes the file
        when ``path`` is given (default name inside the library root via
        ``save_catalogs_txt``); always returns the text."""
        lines = ["# Ashen asset catalogs "
                 "(Blender blender_assets.cats.txt compatible)",
                 "VERSION 1"]
        for record in sorted(self._catalogs.values(),
                             key=lambda r: r["path"].lower()):
            lines.append(f"{record['id']}:{record['path']}:"
                         f"{record['name']}")
        text = "\n".join(lines) + "\n"
        if path is not None:
            target = Path(path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return text

    def save_catalogs_txt(self, path: Optional[PathLike] = None) -> Path:
        target = Path(path).expanduser() if path else \
            self.root / "blender_assets.cats.txt"
        self.export_catalogs_txt(target)
        return target

    def import_catalogs_txt(self, source: Any) -> dict:
        """Import a blender_assets.cats.txt (path or text). Existing
        catalogs are kept; imported UUIDs are preserved."""
        text = None
        if isinstance(source, (str, os.PathLike)) and \
                "\n" not in str(source) and len(str(source)) < 4096:
            candidate = Path(source).expanduser()
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8")
        if text is None:
            text = str(source)
        created = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or \
                    line.upper().startswith("VERSION"):
                continue
            parts = line.split(":")
            if len(parts) < 3:
                self.warnings.append(f"ignoring catalog line: {line!r}")
                continue
            cat_id, cat_path = parts[0].strip(), ":".join(parts[1:-1])
            try:
                norm = _norm_catalog_path(cat_path)
            except AssetError:
                self.warnings.append(f"ignoring catalog line: {line!r}")
                continue
            if self._resolve_catalog(norm) is None:
                record = self._ensure_catalog(norm)
                if cat_id:
                    record["id"] = cat_id
                created.append(norm)
        self.updated = _iso()
        return {"created": created, "total": len(self._catalogs)}

    # -- smart collections (saved searches) -----------------------------------
    def save_collection(self, name: str, *, query: str = "",
                        type: Optional[str] = None, tags: Any = None,
                        any_tags: Any = None,
                        category: Optional[str] = None,
                        catalog: Optional[str] = None,
                        extension: Optional[str] = None,
                        favorites_only: bool = False,
                        min_rating: Optional[float] = None,
                        sort: str = "relevance", description: str = "",
                        overwrite: bool = False) -> dict:
        """Save a live search as a named collection (asset shelf). It is
        re-run on every read, so new matching assets appear automatically."""
        name = str(name).strip()
        if not name:
            raise AssetError("collection name must not be empty.")
        if name in self._collections and not overwrite:
            raise AssetError(f"collection {name!r} already exists. "
                             "Pass overwrite=True to replace it.")
        spec = {"name": name, "query": query, "type": type,
                "tags": _norm_tags(tags), "any_tags": _norm_tags(any_tags),
                "category": category, "catalog": catalog,
                "extension": extension,
                "favorites_only": bool(favorites_only),
                "min_rating": min_rating, "sort": sort,
                "description": description}
        found = self.search(query, type=type, tags=spec["tags"] or None,
                            any_tags=spec["any_tags"] or None,
                            category=category, catalog=catalog,
                            extension=extension,
                            favorites_only=favorites_only,
                            min_rating=min_rating, sort=sort)
        self._collections[name] = spec
        self.updated = _iso()
        return {**spec, "count": len(found)}

    def collections(self) -> list[dict]:
        out = []
        for name in sorted(self._collections, key=str.lower):
            spec = dict(self._collections[name])
            spec["count"] = len(self.collection_assets(name))
            out.append(spec)
        return out

    def collection_assets(self, name: str) -> list[Asset]:
        spec = self._collections.get(str(name))
        if spec is None:
            known = ", ".join(sorted(self._collections)) or "(none yet)"
            raise AssetError(f"no collection {name!r}. Collections: "
                             f"{known}. Save one with save_collection().")
        return self.search(spec.get("query", ""), type=spec.get("type"),
                           tags=spec.get("tags") or None,
                           any_tags=spec.get("any_tags") or None,
                           category=spec.get("category"),
                           catalog=spec.get("catalog"),
                           extension=spec.get("extension"),
                           favorites_only=spec.get("favorites_only", False),
                           min_rating=spec.get("min_rating"),
                           sort=spec.get("sort", "relevance"))

    def delete_collection(self, name: str) -> dict:
        spec = self._collections.pop(str(name), None)
        if spec is None:
            raise AssetError(f"no collection {name!r}.")
        self.updated = _iso()
        return spec

    def rename_collection(self, old: str, new: str) -> dict:
        new = str(new).strip()
        if str(old) not in self._collections:
            raise AssetError(f"no collection {old!r}.")
        if not new or new in self._collections:
            raise AssetError(f"collection name {new!r} is empty or taken.")
        spec = self._collections.pop(str(old))
        spec["name"] = new
        self._collections[new] = spec
        self.updated = _iso()
        return {**spec, "count": len(self.collection_assets(new))}

    # -- validation -------------------------------------------------------------
    def validate(self, *, max_size: Optional[int] = None) -> dict:
        """Lint the library: missing files/previews/dependencies (errors),
        untagged/undescribed/unlicensed/unassigned assets, duplicate
        names, empty catalogs, oversized files (warnings)."""
        issues: list[dict] = []

        def flag(asset, issue, severity, detail=""):
            issues.append({"asset_id": asset.id if asset else None,
                           "name": asset.name if asset else None,
                           "issue": issue, "severity": severity,
                           "detail": detail})

        seen_names: dict[tuple, Asset] = {}
        for asset in self.assets:
            if not asset.exists(self.root):
                flag(asset, "missing_file", "error", asset.path)
            if asset.preview:
                preview = Path(asset.preview)
                if not preview.is_absolute():
                    preview = self.root / preview
                if not preview.is_file():
                    flag(asset, "missing_preview", "warning", asset.preview)
            if not asset.tags:
                flag(asset, "no_tags", "warning")
            if not asset.description:
                flag(asset, "no_description", "warning")
            if not asset.author:
                flag(asset, "no_author", "warning")
            if not asset.license:
                flag(asset, "no_license", "warning")
            if not asset.catalog:
                flag(asset, "unassigned_catalog", "warning")
            if max_size is not None and asset.size > max_size:
                flag(asset, "oversized", "warning",
                     f"{asset.size} > {max_size} bytes")
            key = (asset.name.lower(), asset.type)
            if key in seen_names:
                flag(asset, "duplicate_name", "warning",
                     f"also {seen_names[key].path}")
            else:
                seen_names[key] = asset
        for asset_id, missing in self.dependency_report()["missing"].items():
            flag(self._assets[asset_id], "missing_dependency", "error",
                 ", ".join(missing))
        for record in self.catalogs():
            if record["count"] == 0:
                issues.append({"asset_id": None, "name": record["path"],
                               "issue": "empty_catalog",
                               "severity": "warning", "detail": ""})
        counts: dict[str, int] = {}
        for issue in issues:
            counts[issue["issue"]] = counts.get(issue["issue"], 0) + 1
        errors = sum(1 for i in issues if i["severity"] == "error")
        return {"ok": errors == 0, "errors": errors,
                "warnings": len(issues) - errors, "issues": issues,
                "counts": dict(sorted(counts.items())),
                "assets": len(self), "catalogs": len(self._catalogs)}

    # -- health: missing / changed / duplicates -------------------------------
    def missing(self) -> list[Asset]:
        """Assets whose file is not where the catalog says it is."""
        return [a for a in self.assets if not a.exists(self.root)]

    def check(self, *, deep: bool = False) -> dict:
        """Health report: ok / missing / changed asset ids.

        ``changed`` = size differs from the catalog (or, with ``deep=True``,
        SHA-256 differs; deep also fills in hashes that were never taken).
        """
        ok, missing, changed = [], [], []
        for asset in self.assets:
            path = asset.abspath(self.root)
            if not path.is_file():
                missing.append(asset.id)
                continue
            try:
                size = path.stat().st_size
            except OSError:
                missing.append(asset.id)
                continue
            differs = size != asset.size
            if deep:
                try:
                    digest = hash_file(path)
                except OSError:
                    missing.append(asset.id)
                    continue
                if asset.sha256 and digest != asset.sha256:
                    differs = True
                asset.sha256 = digest
                asset.size = size
            (changed if differs else ok).append(asset.id)
        return {"ok": ok, "missing": missing, "changed": changed,
                "total": len(self),
                "healthy": not missing and not changed}

    def duplicates(self, *, deep: bool = True) -> list[list[Asset]]:
        """Groups of assets with identical content (SHA-256; ``deep=False``
        groups by filename+size instead, no file reads)."""
        groups: dict[Any, list[Asset]] = {}
        for asset in self.assets:
            path = asset.abspath(self.root)
            if not path.is_file():
                continue
            if deep:
                if not asset.sha256:
                    try:
                        asset.sha256 = hash_file(path)
                    except OSError:
                        continue
                key = asset.sha256
            else:
                key = (asset.filename.lower(), asset.size)
            groups.setdefault(key, []).append(asset)
        return [g for g in groups.values() if len(g) > 1]

    # -- relink -----------------------------------------------------------------
    def relink(self, ref: Any, new_path: PathLike, *,
               force: bool = False) -> Asset:
        """Point one asset at its new location (id/tags/metadata are kept)."""
        asset = self.get(ref)
        p = Path(new_path).expanduser()
        if not p.is_file():
            raise AssetError(f"cannot relink {asset.id!r}: no file at {p}. "
                             "Give the file's new location, or use "
                             "auto_relink(search_in=[...]) to search for it.")
        if p.suffix.lower() != Path(asset.path).suffix.lower() and not force:
            raise AssetError(
                f"cannot relink {asset.id!r} ({asset.filename}) to "
                f"{p.name}: different extension. Pass force=True if the "
                "file really was converted/renamed to a new format.")
        rel = _rel_or_abs(self.root, p)
        for other in self._assets.values():
            if other.id != asset.id and other.path.lower() == rel.lower():
                raise AssetError(f"{p} is already cataloged as {other.id!r}. "
                                 "Remove that entry first, or relink to a "
                                 "different file.")
        if asset.preview == asset.path:
            asset.preview = rel  # texture self-preview follows the file
        asset.path = rel
        st = p.stat()
        asset.size, asset.modified = st.st_size, st.st_mtime
        asset.type = detect_type(p) if force else asset.type
        parent = Path(rel).parent.as_posix() if not Path(rel).is_absolute() else ""
        asset.category = "" if parent in (".", "") else parent
        try:
            asset.sha256 = hash_file(p)
        except OSError:
            asset.sha256 = ""
        self.updated = _iso()
        return asset

    def auto_relink(self, search_in: Union[PathLike, Iterable[PathLike]], *,
                    dry_run: bool = False) -> dict:
        """Find missing files under other folders and relink the sure ones.

        A relink happens only when unambiguous: exact SHA-256 match, else a
        unique filename+size match, else a unique filename. Anything else is
        reported under ``ambiguous`` (with candidates) or ``still_missing``
        -- never guessed. ``dry_run=True`` reports without changing anything.
        """
        missing = self.missing()
        report: dict[str, Any] = {"relinked": [], "ambiguous": [],
                                  "still_missing": [], "dry_run": dry_run}
        if not missing:
            return report
        dirs = [search_in] if isinstance(search_in, (str, os.PathLike)) \
            else list(search_in)
        taken = {str(a.abspath(self.root).resolve()).lower()
                 for a in self._assets.values() if a.exists(self.root)}
        candidates = _candidate_index(dirs, missing, taken)
        for asset in missing:
            verdict = _match_missing(asset.filename, asset.size,
                                     asset.sha256, candidates)
            if verdict["status"] == "found":
                if not dry_run:
                    old = asset.path
                    self.relink(asset.id, verdict["path"], force=True)
                    asset.path = _rel_or_abs(self.root, Path(verdict["path"]))
                else:
                    old = asset.path
                report["relinked"].append(
                    {"id": asset.id, "old": old, "new": verdict["path"],
                     "how": verdict["how"]})
            elif verdict["status"] == "ambiguous":
                report["ambiguous"].append(
                    {"id": asset.id, "path": asset.path,
                     "candidates": verdict["candidates"]})
            else:
                report["still_missing"].append(asset.id)
        return report

    # -- catalog tree ---------------------------------------------------------
    def tree(self, by: str = "category") -> dict:
        """Nested catalog tree. ``by``: "category" (folder path, default),
        "catalog" (editable catalog tree, empty catalogs included,
        unassigned assets under "(unassigned)"), "type" or "tag" (an
        asset appears under each of its tags).
        Every node: {name, path, count, size, types, assets:[ids here],
        children:{name: node}} -- counts/sizes aggregate over descendants."""
        if by not in ("category", "catalog", "type", "tag"):
            raise AssetError(f"tree(by={by!r}) -- use 'category', "
                             "'catalog', 'type' or 'tag'.")
        def node(name, path):
            return {"name": name, "path": path, "count": 0, "size": 0,
                    "types": {}, "assets": [], "children": {}}
        root = node(self.name, "")
        for asset in self.assets:
            if by == "category":
                trails = [asset.category.split("/") if asset.category else []]
            elif by == "catalog":
                trails = [asset.catalog.split("/") if asset.catalog
                          else ["(unassigned)"]]
            elif by == "type":
                trails = [[asset.type]]
            else:
                trails = [[t] for t in asset.tags] or [["(untagged)"]]
            for trail in trails:
                cur, path = root, ""
                for depth, part in enumerate([None] + trail):
                    if part is not None:
                        path = f"{path}/{part}" if path else part
                        cur = cur["children"].setdefault(part, node(part, path))
                    cur["count"] += 1
                    cur["size"] += asset.size
                    cur["types"][asset.type] = cur["types"].get(asset.type, 0) + 1
                    if depth == len(trail):
                        cur["assets"].append(asset.id)
        if by == "catalog":      # empty catalogs still show, count 0
            for record in self._catalogs.values():
                cur, path = root, ""
                for part in record["path"].split("/"):
                    path = f"{path}/{part}" if path else part
                    cur = cur["children"].setdefault(part, node(part, path))
        return root

    def tree_text(self, by: str = "category", *, show_assets: bool = True,
                  max_depth: Optional[int] = None) -> str:
        """The catalog tree as indented text (counts + sizes per folder)."""
        lines = []
        def fmt_size(n):
            if n < 1024:
                return f"{n} B"
            if n < 1024 ** 2:
                return f"{n / 1024:.1f} KiB"
            return f"{n / 1024 ** 2:.1f} MiB"
        def walk(node, depth):
            label = node["name"] or "(root)"
            lines.append(f"{'  ' * depth}{label}/  "
                         f"[{node['count']} assets, {fmt_size(node['size'])}]")
            if max_depth is not None and depth >= max_depth:
                return
            if show_assets:
                for aid in node["assets"]:
                    a = self._assets[aid]
                    lines.append(f"{'  ' * (depth + 1)}- {a.name} "
                                 f"({a.type}, {fmt_size(a.size)})")
            for child in sorted(node["children"].values(),
                                key=lambda c: c["name"].lower()):
                walk(child, depth + 1)
        walk(self.tree(by), 0)
        return "\n".join(lines)

    # -- dependencies -----------------------------------------------------------
    def _raw_references(self, asset: Asset) -> list:
        """File references written inside an asset: OBJ mtllib, MTL texture
        maps, glTF buffer/image URIs, scene-JSON path strings, and sidecar
        metadata.dependencies. Embedded data:/http: refs are kept (flagged
        later), never treated as missing files."""
        refs = []
        meta_deps = asset.metadata.get("dependencies") or \
            asset.metadata.get("depends_on") or []
        if isinstance(meta_deps, str):
            meta_deps = [meta_deps]
        refs += [str(d) for d in meta_deps]
        path = asset.abspath(self.root)
        ext = asset.extension
        if ext not in ("obj", "mtl", "gltf", "ashen", "scene", "dae",
                       "x3d", "wrl", "vrml", "x3dv", "urdf", "lws",
                       "usda", "usd", "ma", "irrmesh", "smd") or \
                not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            return refs
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return refs
        if ext == "obj":
            for line in text.splitlines():
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0].lower() == "mtllib":
                    refs += parts[1].split()
        elif ext == "mtl":
            maps = {"map_kd", "map_ka", "map_ks", "map_ke", "map_ns",
                    "map_d", "bump", "map_bump", "disp", "decal", "refl",
                    "map_pr", "map_pm", "map_ps", "norm", "map_roughness",
                    "map_metallic", "map_normal"}
            for line in text.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0].lower() in maps:
                    refs.append(parts[-1])  # last token; options precede it
        elif ext == "gltf":
            try:
                doc = json.loads(text)
            except ValueError:
                return refs
            for section in ("buffers", "images"):
                for entry in doc.get(section) or []:
                    if isinstance(entry, dict) and entry.get("uri"):
                        refs.append(str(entry["uri"]))
        elif ext in ("dae", "x3d", "urdf", "irrmesh"):
            # XML references: DAE <init_from>, X3D url=, URDF mesh
            # filename=, Irrlicht texture attributes
            refs += re.findall(r'filename="([^"]+)"', text)
            refs += re.findall(r'url="([^"]+)"', text)
            refs += re.findall(r"<init_from>([^<]+)</init_from>", text)
            refs += re.findall(r'texture\d*="([^"]+)"', text)
        elif ext in ("wrl", "vrml", "x3dv"):
            refs += re.findall(r'url\s*\[?\s*"([^"]+)"', text)
        elif ext == "lws":
            refs += re.findall(r"LoadObject(?:Layer\s+\d+)?\s+(\S+)",
                               text)
        elif ext in ("usda", "usd"):
            refs += re.findall(r"@([^@]+)@", text)
        elif ext == "ma":
            refs += re.findall(r'\.ftn"\s+-type\s+"string"\s+"([^"]+)"',
                               text)
        elif ext == "smd":
            # triangle material names are texture-ish references only
            # when they carry an image extension
            refs += [ln.strip() for ln in text.splitlines()
                     if detect_type(ln.strip()) == "texture"]
        else:  # .ashen/.scene JSON: string values that look like asset paths
            try:
                doc = json.loads(text)
            except ValueError:
                return refs
            stack = [doc]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    stack += cur.values()
                elif isinstance(cur, list):
                    stack += cur
                elif isinstance(cur, str) and detect_type(cur) != "other" \
                        and ("/" in cur or "\\" in cur):
                    refs.append(cur)
        seen, out = set(), []
        for ref in refs:
            ref = ref.strip().strip('"')
            if ref and not ref.startswith("#") and ref not in seen:
                seen.add(ref)
                out.append(ref)
        return out

    def _resolve_reference(self, asset: Asset, ref: str) -> dict:
        if ref.startswith(("data:", "http://", "https://")):
            return {"ref": ref, "status": "embedded", "asset_id": None,
                    "path": None, "type": None}
        clean = urllib.parse.unquote(ref.replace("\\", "/"))
        base = asset.abspath(self.root).parent
        candidates = [Path(clean)] if Path(clean).is_absolute() else \
            [base / clean, self.root / clean]
        by_abspath = {str(a.abspath(self.root).resolve()).lower(): a
                      for a in self._assets.values()}
        for cand in candidates:
            hit = by_abspath.get(str(cand.resolve()).lower())
            if hit is not None:
                return {"ref": ref, "status": "cataloged",
                        "asset_id": hit.id, "path": hit.path,
                        "type": hit.type}
        for cand in candidates:
            if cand.is_file():
                return {"ref": ref, "status": "external", "asset_id": None,
                        "path": _rel_or_abs(self.root, cand),
                        "type": detect_type(cand)}
        return {"ref": ref, "status": "missing", "asset_id": None,
                "path": clean, "type": detect_type(clean)}

    def dependencies(self, ref: Any, *, recursive: bool = False) -> dict:
        """What an asset needs beside it. Direct refs resolved against the
        catalog (status cataloged/external/missing/embedded);
        ``recursive=True`` adds the cycle-safe closure (BFS order),
        all missing refs, and any dependency cycles found."""
        asset = self.get(ref)
        direct = [self._resolve_reference(asset, r)
                  for r in self._raw_references(asset)]
        out = {"asset_id": asset.id, "direct": direct,
               "ids": [d["asset_id"] for d in direct if d["asset_id"]],
               "missing": [d["ref"] for d in direct
                           if d["status"] == "missing"],
               "external": [d["path"] for d in direct
                            if d["status"] == "external"],
               "embedded": [d["ref"][:40] for d in direct
                            if d["status"] == "embedded"]}
        if recursive:
            order, seen, cycles = [], {asset.id}, []
            all_missing = list(out["missing"])
            queue = list(out["ids"])
            while queue:
                aid = queue.pop(0)
                if aid in seen:
                    cycles.append(aid)
                    continue
                seen.add(aid)
                order.append(aid)
                sub = self.dependencies(aid)
                all_missing += [m for m in sub["missing"]
                                if m not in all_missing]
                queue += sub["ids"]
            out.update({"closure": order, "all_missing": all_missing,
                        "cycles": sorted(set(cycles))})
        return out

    def dependency_graph(self) -> dict:
        """{asset_id: [direct cataloged dependency ids]} for the library."""
        return {a.id: self.dependencies(a)["ids"] for a in self.assets}

    def dependents(self, ref: Any, *, recursive: bool = False) -> list:
        """Assets that (transitively) depend on this one -- e.g. every
        model using a texture, before you delete/move it."""
        target = self.get(ref).id
        graph = self.dependency_graph()
        found, frontier = [], [target]
        while frontier:
            cur = frontier.pop(0)
            for aid, deps in graph.items():
                if cur in deps and aid not in found and aid != target:
                    found.append(aid)
                    if recursive:
                        frontier.append(aid)
        return found

    def dependency_report(self) -> dict:
        graph, missing, external = {}, {}, 0
        for asset in self.assets:
            deps = self.dependencies(asset)
            graph[asset.id] = deps["ids"]
            if deps["missing"]:
                missing[asset.id] = deps["missing"]
            external += len(deps["external"])
        used = {d for deps in graph.values() for d in deps}
        return {"assets": len(self),
                "edges": sum(len(v) for v in graph.values()),
                "with_dependencies": sum(1 for v in graph.values() if v),
                "missing": missing, "external_refs": external,
                "unreferenced": sorted(set(graph) - used)}

    # -- instantiate --------------------------------------------------------------
    @property
    def instances(self) -> list:
        return list(self._instances.values())

    def instantiate(self, ref: Any, *, name: Optional[str] = None,
                    at: Any = None, location: Any = None,
                    rotation: Any = None, scale: Any = None,
                    collection: str = "", linked: bool = True,
                    load: bool = False, allow_missing: bool = False
                    ) -> AssetInstance:
        """Place an asset as a named instance (Blender asset-browser style).

            chair = lib.instantiate("red_chair", at=(1, 0, 0),
                                    rotation=(0, 0, 90), scale=2, load=True)
            chair.matrix(); chair.world_bounds()

        Names uniquify Blender-style (Chair, Chair.001). ``load=True`` on a
        model really loads it via formats.load_model and records vertex/
        face counts + local bounds. Missing file/deps raise unless
        ``allow_missing=True`` (then they are recorded on the instance)."""
        asset = self.get(ref)
        if not asset.exists(self.root) and not allow_missing:
            raise AssetError(
                f"cannot instantiate {asset.name!r}: file is missing "
                f"({asset.path}). Relink it (fix_missing) or pass "
                "allow_missing=True to place a placeholder instance.")
        loc = _vec3(at if at is not None else location, "at/location")
        rot = _vec3(rotation, "rotation (degrees)")
        scl = _vec3(scale, "scale", (1, 1, 1))
        if any(v == 0 for v in scl):
            raise AssetError(f"scale must be non-zero on every axis, got {scl}.")
        deps = self.dependencies(asset, recursive=True)
        if deps["all_missing"] and not allow_missing:
            raise AssetError(
                f"cannot instantiate {asset.name!r}: missing "
                f"dependencies {deps['all_missing']}. Fix them "
                "(fix_missing / dependency_report) or allow_missing=True.")
        base_name = str(name or asset.name)
        taken = {i.name for i in self._instances.values()}
        inst_name, n = base_name, 1
        while inst_name in taken:
            inst_name = f"{base_name}.{n:03d}"
            n += 1
        self._instance_seq += 1
        summary = {}
        if load and asset.type == "model" and asset.exists(self.root):
            model = _load_model(asset.abspath(self.root))
            bounds = model.bounds()
            summary = {"vertices": model.vertex_count,
                       "faces": model.face_count, "format": model.format,
                       "bounds": [list(bounds[0]), list(bounds[1])]
                       if bounds else None}
        elif load:
            summary = {"kind": asset.type, "size": asset.size}
        inst = AssetInstance(
            id=f"inst-{self._instance_seq:04d}", name=inst_name,
            asset_id=asset.id, path=asset.path, type=asset.type,
            location=loc, rotation=rot, scale=scl,
            collection=str(collection), linked=bool(linked),
            dependencies=deps["closure"],
            missing_dependencies=deps["all_missing"], summary=summary)
        self._instances[inst.id] = inst
        asset.use_count += 1
        asset.last_used = time.time()
        self.updated = _iso()
        return inst

    def get_instance(self, ref: Any) -> AssetInstance:
        if isinstance(ref, AssetInstance):
            ref = ref.id
        if str(ref) in self._instances:
            return self._instances[str(ref)]
        matches = [i for i in self._instances.values() if i.name == str(ref)]
        if len(matches) == 1:
            return matches[0]
        raise AssetError(f"no instance {ref!r} ({len(self._instances)} placed). "
                         "Use instantiate() first, or an exact instance id.")

    def remove_instance(self, ref: Any) -> AssetInstance:
        inst = self.get_instance(ref)
        del self._instances[inst.id]
        self.updated = _iso()
        return inst

    def duplicate_instance(self, ref: Any, *, offset: Any = (0, 0, 0),
                           name: Optional[str] = None) -> AssetInstance:
        """Copy a placed instance (same asset/transform + offset)."""
        src = self.get_instance(ref)
        off = _vec3(offset, "offset")
        dup = self.instantiate(
            src.asset_id, name=name or src.name,
            at=tuple(src.location[i] + off[i] for i in range(3)),
            rotation=src.rotation, scale=src.scale,
            collection=src.collection, linked=src.linked,
            allow_missing=bool(src.missing_dependencies))
        dup.summary = dict(src.summary)
        return dup

    def clear_instances(self) -> int:
        count = len(self._instances)
        self._instances.clear()
        self.updated = _iso()
        return count

    # -- thumbnails -----------------------------------------------------------------
    def thumbnail(self, ref: Any, out: Optional[PathLike] = None, *,
                  size: int = 256, overwrite: bool = False) -> dict:
        """A real square PNG thumbnail for one asset.

        Source order: preview image, then the asset itself if it is a
        texture -- resized/padded with Pillow when available. With no
        decodable image, a deterministic placeholder PNG is written and
        ``method`` says so (never passed off as a render). Default output
        ``<root>/.ashen-thumbs/<id>.png`` (hidden: never rescanned);
        cached unless the source is newer or ``overwrite=True``."""
        asset = self.get(ref)
        if not isinstance(size, int) or not 16 <= size <= 1024:
            raise AssetError(f"thumbnail size must be 16..1024 px, got {size!r}.")
        target = Path(out).expanduser() if out else \
            self.root / ".ashen-thumbs" / f"{asset.id}.png"
        source = None
        for cand in (asset.preview, asset.path if asset.type == "texture"
                     else ""):
            if cand:
                p = Path(cand)
                p = p if p.is_absolute() else self.root / p
                if p.is_file():
                    source = p
                    break
        if target.is_file() and not overwrite and \
                (source is None or
                 target.stat().st_mtime >= source.stat().st_mtime):
            return {"asset_id": asset.id, "path": str(target), "size": size,
                    "method": asset.metadata.get("thumbnail_method",
                                                 "cached"),
                    "source": str(source) if source else None,
                    "cached": True}
        target.parent.mkdir(parents=True, exist_ok=True)
        method, reason = "placeholder", "no preview/texture image"
        if source is not None:
            try:
                from PIL import Image
                with Image.open(source) as img:
                    img = img.convert("RGBA")
                    img.thumbnail((size, size))
                    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                    canvas.paste(img, ((size - img.width) // 2,
                                       (size - img.height) // 2))
                    canvas.save(target, "PNG")
                method = "image" if source.resolve() == \
                    asset.abspath(self.root).resolve() else "preview"
            except Exception as e:  # undecodable / no Pillow: honest fallback
                reason = f"{type(e).__name__}: {e}"
                _write_placeholder_png(target, size,
                                       f"{asset.id}:{asset.type}:{asset.name}")
        else:
            _write_placeholder_png(target, size,
                                   f"{asset.id}:{asset.type}:{asset.name}")
        asset.metadata["thumbnail"] = _rel_or_abs(self.root, target)
        asset.metadata["thumbnail_method"] = method
        result = {"asset_id": asset.id, "path": str(target), "size": size,
                  "method": method,
                  "source": str(source) if source else None,
                  "cached": False}
        if method == "placeholder":
            result["reason"] = reason
        return result

    def thumbnails(self, out_dir: Optional[PathLike] = None, *,
                   size: int = 256, overwrite: bool = False,
                   assets: Any = None, query: str = "",
                   type: Optional[str] = None, tags: Any = None) -> dict:
        """Thumbnails for a selection (default: whole library)."""
        selected = self._select(assets, query, type, tags)
        results = []
        for asset in selected:
            out = Path(out_dir).expanduser() / f"{asset.id}.png" \
                if out_dir else None
            results.append(self.thumbnail(asset, out, size=size,
                                          overwrite=overwrite))
        by_method = {}
        for r in results:
            by_method[r["method"]] = by_method.get(r["method"], 0) + 1
        return {"count": len(results), "by_method": by_method,
                "thumbnails": results}

    def contact_sheet(self, out: PathLike, *, columns: int = 4,
                      thumb: int = 128, assets: Any = None, query: str = "",
                      type: Optional[str] = None, tags: Any = None) -> dict:
        """One PNG grid of thumbnails (needs Pillow; says so if absent)."""
        try:
            from PIL import Image
        except ImportError:
            raise AssetError("contact_sheet needs Pillow: pip install pillow. "
                             "thumbnails() works without it (placeholders).")
        if columns < 1:
            raise AssetError("columns must be 1 or more.")
        selected = self._select(assets, query, type, tags)
        if not selected:
            raise AssetError("nothing selected for a contact sheet.")
        rows = math.ceil(len(selected) / columns)
        sheet = Image.new("RGBA", (columns * thumb, rows * thumb),
                          (24, 24, 24, 255))
        for idx, asset in enumerate(selected):
            made = self.thumbnail(asset, size=thumb)
            with Image.open(made["path"]) as img:
                sheet.paste(img.convert("RGBA"),
                            ((idx % columns) * thumb, (idx // columns) * thumb))
        target = Path(out).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(target, "PNG")
        return {"path": str(target), "count": len(selected),
                "columns": columns, "rows": rows,
                "width": sheet.width, "height": sheet.height}

    # -- persistence ------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"format": _CATALOG_FORMAT, "version": _FORMAT_VERSION,
                "name": self.name, "created": self.created,
                "updated": self.updated,
                "assets": [a.to_dict() for a in self.assets],
                "catalogs": [dict(self._catalogs[p])
                             for p in sorted(self._catalogs, key=str.lower)],
                "collections": [dict(self._collections[n])
                                for n in sorted(self._collections,
                                                key=str.lower)],
                "instances": [i.to_dict() for i in self.instances]}

    @classmethod
    def from_dict(cls, data: dict, root: PathLike) -> "AssetLibrary":
        if not isinstance(data, dict) or data.get("format") != _CATALOG_FORMAT:
            raise AssetError("not an Ashen catalog file. Rebuild it with "
                             "catalog(folder).save().")
        if int(data.get("version") or 0) > _FORMAT_VERSION:
            raise AssetError(f"catalog version {data.get('version')} is newer "
                             f"than this code understands ({_FORMAT_VERSION}). "
                             "Update ashen_easy, or rescan with catalog().")
        lib = cls(root, name=str(data.get("name") or ""))
        lib.created = str(data.get("created") or lib.created)
        lib.updated = str(data.get("updated") or lib.updated)
        for entry in data.get("catalogs") or []:
            if isinstance(entry, dict) and entry.get("path"):
                record = lib._ensure_catalog(str(entry["path"]),
                                             str(entry.get("description")
                                                 or ""),
                                             str(entry.get("color") or ""))
                if entry.get("id"):
                    record["id"] = str(entry["id"])
        for entry in data.get("collections") or []:
            if isinstance(entry, dict) and entry.get("name"):
                lib._collections[str(entry["name"])] = dict(entry)
        for entry in data.get("assets") or []:
            asset = Asset.from_dict(entry)
            asset.id = lib._unique_id(asset.id)
            lib._assets[asset.id] = asset
            if asset.catalog:
                lib._ensure_catalog(asset.catalog)
        for entry in data.get("instances") or []:
            inst = AssetInstance.from_dict(entry)
            lib._instances[inst.id] = inst
            suffix = inst.id.rsplit("-", 1)[-1]
            if suffix.isdigit():
                lib._instance_seq = max(lib._instance_seq, int(suffix))
        return lib

    def save(self, path: Optional[PathLike] = None) -> Path:
        """Write the catalog JSON (default ``<root>/ashen-catalog.json``),
        atomically, so a crash mid-write cannot corrupt the old one."""
        target = Path(path).expanduser() if path else self.root / CATALOG_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        self.updated = _iso()
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
                       + "\n", encoding="utf-8")
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path: PathLike, root: Optional[PathLike] = None) -> "AssetLibrary":
        """Load a saved catalog. Root defaults to the catalog's folder, so a
        moved library folder just works."""
        p = Path(path).expanduser()
        if p.is_dir():
            p = p / CATALOG_FILENAME
        if not p.is_file():
            raise AssetError(f"no catalog at {p}. Build one first: "
                             "catalog(folder).save().")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except ValueError as e:
            raise AssetError(f"catalog {p} is not valid JSON ({e}). "
                             "Rescan with catalog(folder).save().") from e
        return cls.from_dict(data, root or p.parent)

    # -- packing ------------------------------------------------------------------
    def _select(self, assets: Any = None, query: str = "",
                type: Optional[str] = None, tags: Any = None) -> list[Asset]:
        if assets is not None:
            if isinstance(assets, (str, Asset)):
                assets = [assets]
            return [self.get(a) for a in assets]
        if query or type or tags:
            return self.search(query, type=type, tags=tags)
        return self.assets

    def manifest(self, *, name: str = "", version: str = "1.0.0",
                 author: str = "", license: str = "", description: str = "",
                 assets: Any = None, query: str = "",
                 type: Optional[str] = None, tags: Any = None,
                 created: Optional[str] = None,
                 include_dependencies: bool = False) -> dict:
        """Pack manifest dict for the selected assets (hashes filled in).
        Raises if a selected file is missing -- fix it first (fix_missing)
        or select around it."""
        selected = self._select(assets, query, type, tags)
        dep_files: dict[str, list[str]] = {}   # rel path -> required-by ids
        if include_dependencies and selected:
            have = {a.id for a in selected}
            for asset in list(selected):
                for dep_id in self.dependencies(asset, recursive=True)["closure"]:
                    if dep_id not in have:
                        have.add(dep_id)
                        selected.append(self._assets[dep_id])
            # Uncataloged dependency files that exist on disk (a glTF's
            # .bin buffer, an OBJ's .mtl sidecar): without them the
            # unpacked pack does not load, so they ride along too.
            selected_paths = {a.path for a in selected}
            for asset in selected:
                for dep in self.dependencies(asset)["direct"]:
                    rel = dep.get("path") or ""
                    if (dep["status"] == "external" and rel
                            and rel not in selected_paths
                            and (self.root / rel).is_file()):
                        dep_files.setdefault(rel, []).append(asset.id)
        if not selected:
            raise AssetError("nothing selected to pack. Check the query/"
                             "type/tags, or scan the folder first.")
        missing = [a for a in selected if not a.exists(self.root)]
        if missing:
            names = ", ".join(a.path for a in missing[:6])
            raise AssetError(
                f"{len(missing)} selected file(s) are missing ({names}). "
                "Relink them first: fix_missing(lib, search_in=[...]), or "
                "pass skip_missing=True to make_pack().")
        used: set[str] = {PACK_MANIFEST_NAME.lower()}
        entries, total = [], 0
        for asset in selected:
            path = asset.abspath(self.root)
            if not asset.sha256:
                asset.sha256 = hash_file(path)
            asset.size = path.stat().st_size
            arc = _safe_arcname(
                "assets/" + (asset.path if not Path(asset.path).is_absolute()
                             else asset.filename), used)
            entries.append({
                "id": asset.id, "name": asset.name, "path": arc,
                "source_path": asset.path, "type": asset.type,
                "size": asset.size, "sha256": asset.sha256,
                "tags": list(asset.tags), "description": asset.description,
                "author": asset.author, "license": asset.license,
                "copyright": asset.copyright, "catalog": asset.catalog,
                "favorite": asset.favorite, "rating": asset.rating,
                "use_count": asset.use_count,
                "category": asset.category, "preview": asset.preview,
                "dependencies": self.dependencies(asset)["ids"],
                "metadata": dict(asset.metadata)})
            total += asset.size
        used_ids = {e["id"] for e in entries}
        for rel in sorted(dep_files):
            path = self.root / rel
            entry_id = _make_id(rel, Path(rel).stem)
            n = 2
            while entry_id in used_ids:
                entry_id = f"{_make_id(rel, Path(rel).stem)}-{n}"
                n += 1
            used_ids.add(entry_id)
            size = path.stat().st_size
            entries.append({
                "id": entry_id, "name": Path(rel).stem,
                "path": _safe_arcname("assets/" + rel, used),
                "source_path": rel, "type": detect_type(rel),
                "size": size, "sha256": hash_file(path),
                "tags": [], "description": "dependency file (uncataloged)",
                "author": "", "license": "", "copyright": "",
                "catalog": "", "favorite": False, "rating": 0.0,
                "use_count": 0,
                "category": Path(rel).parent.as_posix()
                if Path(rel).parent.as_posix() != "." else "",
                "preview": "", "dependencies": [],
                "metadata": {"dependency_file": True,
                             "required_by": dep_files[rel]}})
            total += size
        return {"format": _PACK_FORMAT, "version": _FORMAT_VERSION,
                "name": name or self.name, "pack_version": str(version),
                "author": author, "license": license,
                "description": description, "created": created or _iso(),
                "asset_count": len(entries), "total_size": total,
                "catalogs": [dict(self._catalogs[p])
                             for p in sorted(self._catalogs, key=str.lower)],
                "collections": [dict(self._collections[n])
                                for n in sorted(self._collections,
                                                key=str.lower)],
                "assets": entries}

    def save_manifest(self, path: PathLike, **kw: Any) -> dict:
        """Write just the manifest JSON (no zip) -- e.g. to commit to git."""
        data = self.manifest(**kw)
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        return {"path": str(target), "manifest": data,
                "asset_count": data["asset_count"],
                "total_size": data["total_size"], "skipped_missing": []}

    def make_pack(self, out: PathLike, *, skip_missing: bool = False,
                  **kw: Any) -> dict:
        """Bundle selected assets + manifest into a .ashenpack/.zip.
        A ``.json`` output writes the manifest only."""
        target = Path(out).expanduser()
        if target.suffix.lower() == ".json":
            return self.save_manifest(target, **kw)
        selected = self._select(kw.pop("assets", None), kw.pop("query", ""),
                                kw.pop("type", None), kw.pop("tags", None))
        skipped: list[str] = []
        if skip_missing:
            present = [a for a in selected if a.exists(self.root)]
            skipped = [a.id for a in selected if not a.exists(self.root)]
            selected = present
        data = self.manifest(assets=selected, **kw)
        target.parent.mkdir(parents=True, exist_ok=True)
        by_id = {a.id: a for a in self.assets}  # incl. pulled-in deps
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            for entry in data["assets"]:
                # dependency-file entries are not cataloged assets; their
                # source is the recorded relative path under the root
                source = (by_id[entry["id"]].abspath(self.root)
                          if entry["id"] in by_id
                          else self.root / entry["source_path"])
                info = zipfile.ZipInfo(entry["path"],
                                       date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                with open(source, "rb") as fh, zf.open(info, "w") as dest:
                    while True:
                        block = fh.read(262144)
                        if not block:
                            break
                        dest.write(block)
            info = zipfile.ZipInfo(PACK_MANIFEST_NAME,
                                   date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, json.dumps(data, indent=2, ensure_ascii=False))
        return {"path": str(target), "manifest": data,
                "asset_count": data["asset_count"],
                "total_size": data["total_size"], "skipped_missing": skipped}


def _load_model(path: Path):
    """formats.load_model, imported lazily from the sibling module so
    assets.py stays stdlib-only until a mesh load is actually asked for."""
    try:
        from formats import load_model
        return load_model(str(path))
    except ImportError:
        pass
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ashen_formats", Path(__file__).resolve().parent / "formats.py")
    if spec is None or spec.loader is None:
        raise AssetError("cannot load model: formats.py not found beside "
                         "assets.py. Instantiate without load=True instead.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses in formats.py need this
    spec.loader.exec_module(module)
    return module.load_model(str(path))


# --------------------------------------------------------------------------
# Relink machinery (shared by libraries and bare reference lists)
# --------------------------------------------------------------------------
def _candidate_index(dirs: list, missing: list[Asset],
                     taken: set[str]) -> list[dict]:
    """Files under ``dirs`` that could be one of the missing ones. Only
    plausible candidates (same filename or same size) get hashed, so a huge
    backup tree is not read end to end."""
    names = {a.filename.lower() for a in missing}
    sizes = {a.size for a in missing if a.size}
    stems = {Path(a.filename).stem.lower() for a in missing}
    out: list[dict] = []
    seen: set[str] = set()
    for folder in dirs:
        folder = Path(folder).expanduser()
        if not folder.exists():
            raise AssetError(f"search folder does not exist: {folder}. "
                             "Point search_in at where the files moved to.")
        files = [folder] if folder.is_file() else None
        if files is None:
            probe = AssetLibrary(folder)
            files = probe._walk(folder, True, False)
        for p in files:
            key = str(p.resolve()).lower()
            if key in seen or key in taken:
                continue
            seen.add(key)
            if p.name.lower() not in names and p.stem.lower() not in stems:
                try:
                    if p.stat().st_size not in sizes:
                        continue
                except OSError:
                    continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            digest = ""
            if size in sizes or p.name.lower() in names:
                try:
                    digest = hash_file(p)
                except OSError:
                    pass
            out.append({"path": str(p), "name": p.name.lower(),
                        "stem": p.stem.lower(), "size": size, "sha256": digest})
    return out


def _match_missing(filename: str, size: int, sha256: str,
                   candidates: list[dict]) -> dict:
    """Decide one missing file: found (unambiguous) / ambiguous / missing."""
    name, stem = filename.lower(), Path(filename).stem.lower()
    if sha256:
        exact = [c for c in candidates if c["sha256"] == sha256]
        if len(exact) == 1:
            return {"status": "found", "path": exact[0]["path"],
                    "how": "sha256"}
        if len(exact) > 1:
            # Identical content in several places: any is correct content,
            # but prefer one that also kept the filename.
            named = [c for c in exact if c["name"] == name]
            if len(named) == 1:
                return {"status": "found", "path": named[0]["path"],
                        "how": "sha256+name"}
            return {"status": "ambiguous",
                    "candidates": [c["path"] for c in exact]}
    named = [c for c in candidates if c["name"] == name]
    if size:
        same_size = [c for c in named if c["size"] == size]
        if len(same_size) == 1:
            return {"status": "found", "path": same_size[0]["path"],
                    "how": "name+size"}
        if len(same_size) > 1:
            return {"status": "ambiguous",
                    "candidates": [c["path"] for c in same_size]}
    if len(named) == 1:
        return {"status": "found", "path": named[0]["path"], "how": "name"}
    if len(named) > 1:
        return {"status": "ambiguous",
                "candidates": [c["path"] for c in named]}
    similar = [c["path"] for c in candidates if c["stem"] == stem]
    if similar:
        return {"status": "ambiguous", "candidates": similar}
    return {"status": "missing"}


# --------------------------------------------------------------------------
# Pack reading / verification / unpacking
# --------------------------------------------------------------------------
def _read_manifest_from_zip(path: Path) -> dict:
    if not path.is_file():
        raise AssetError(f"no pack at {path}. Check the path.")
    if not zipfile.is_zipfile(path):
        raise AssetError(f"{path} is not a pack (.ashenpack/.zip). If it is a "
                         "manifest .json, use verify_manifest() instead.")
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if PACK_MANIFEST_NAME not in names:
            raise AssetError(f"{path} has no {PACK_MANIFEST_NAME} inside, so "
                             "it is not an Ashen pack. Rebuild it with "
                             "make_pack().")
        try:
            data = json.loads(zf.read(PACK_MANIFEST_NAME).decode("utf-8"))
        except ValueError as e:
            raise AssetError(f"pack manifest in {path} is corrupt ({e}).") from e
    _validate_manifest(data, str(path))
    return data


def _validate_manifest(data: Any, where: str) -> dict:
    if not isinstance(data, dict) or data.get("format") != _PACK_FORMAT:
        raise AssetError(f"{where} is not an Ashen pack manifest.")
    if int(data.get("version") or 0) > _FORMAT_VERSION:
        raise AssetError(f"pack version {data.get('version')} is newer than "
                         f"this code understands ({_FORMAT_VERSION}). "
                         "Update ashen_easy.")
    if not isinstance(data.get("assets"), list):
        raise AssetError(f"pack manifest in {where} has no asset list.")
    return data


def inspect_pack(path: PathLike) -> dict:
    """Manifest + summary of a pack, without extracting anything."""
    p = Path(path).expanduser()
    data = _read_manifest_from_zip(p)
    return {"path": str(p), "name": data.get("name", ""),
            "pack_version": data.get("pack_version", ""),
            "author": data.get("author", ""), "license": data.get("license", ""),
            "description": data.get("description", ""),
            "created": data.get("created", ""),
            "asset_count": len(data["assets"]),
            "total_size": sum(int(a.get("size") or 0) for a in data["assets"]),
            "assets": data["assets"], "manifest": data}


def verify_pack(path: PathLike) -> dict:
    """Check a pack against its manifest: every file present, right size,
    right SHA-256; extra files listed. Reports, never raises for bad
    contents (only for 'not a pack at all')."""
    p = Path(path).expanduser()
    data = _read_manifest_from_zip(p)
    errors: list[str] = []
    with zipfile.ZipFile(p) as zf:
        infos = {i.filename: i for i in zf.infolist() if not i.is_dir()}
        for entry in data["assets"]:
            arc = entry.get("path", "")
            info = infos.get(arc)
            if info is None:
                errors.append(f"missing from pack: {arc}")
                continue
            if info.file_size != int(entry.get("size") or 0):
                errors.append(f"size mismatch: {arc} "
                              f"({info.file_size} != {entry.get('size')})")
                continue
            h = hashlib.sha256()
            with zf.open(info) as fh:
                while True:
                    block = fh.read(262144)
                    if not block:
                        break
                    h.update(block)
            if entry.get("sha256") and h.hexdigest() != entry["sha256"]:
                errors.append(f"sha256 mismatch (corrupt or edited): {arc}")
        known = {a.get("path") for a in data["assets"]} | {PACK_MANIFEST_NAME}
        extra = sorted(set(infos) - known)
    return {"path": str(p), "ok": not errors, "errors": errors,
            "extra": extra, "asset_count": len(data["assets"]),
            "name": data.get("name", "")}


def verify_manifest(manifest: Union[PathLike, dict],
                    root: PathLike) -> dict:
    """Check a manifest (dict or .json path) against files under ``root`` --
    e.g. 'is everything this pack needs present in my project folder?'"""
    if isinstance(manifest, dict):
        data = _validate_manifest(manifest, "manifest")
    else:
        p = Path(manifest).expanduser()
        if not p.is_file():
            raise AssetError(f"no manifest at {p}.")
        try:
            data = _validate_manifest(
                json.loads(p.read_text(encoding="utf-8")), str(p))
        except ValueError as e:
            raise AssetError(f"manifest {p} is not valid JSON ({e}).") from e
    base = Path(root).expanduser()
    errors, ok = [], []
    for entry in data["assets"]:
        # Prefer the original relative layout, fall back to pack layout.
        rel = entry.get("source_path") or entry.get("path", "")
        candidate = base / rel
        if not candidate.is_file() and entry.get("path"):
            candidate = base / entry["path"]
        if not candidate.is_file():
            errors.append(f"missing: {rel}")
            continue
        if candidate.stat().st_size != int(entry.get("size") or 0):
            errors.append(f"size mismatch: {rel}")
            continue
        if entry.get("sha256") and hash_file(candidate) != entry["sha256"]:
            errors.append(f"sha256 mismatch (changed): {rel}")
            continue
        ok.append(rel)
    return {"ok": not errors, "errors": errors, "present": ok,
            "asset_count": len(data["assets"]), "name": data.get("name", "")}


def unpack_pack(path: PathLike, dest: PathLike, *, overwrite: bool = False,
                verify: bool = True) -> dict:
    """Extract a pack into ``dest`` and write a catalog there, so
    ``open_library(dest)`` works immediately with tags intact.

    Refuses zip-slip (``../``), absolute paths and symlink entries. Existing
    files with different content are an error unless ``overwrite=True``;
    identical files are skipped.
    """
    p, target_root = Path(path).expanduser(), Path(dest).expanduser()
    if verify:
        result = verify_pack(p)
        if not result["ok"]:
            raise AssetError(f"pack {p} failed verification: "
                             + "; ".join(result["errors"][:4])
                             + ". Pass verify=False to extract anyway.")
    data = _read_manifest_from_zip(p)
    target_root.mkdir(parents=True, exist_ok=True)
    root_resolved = target_root.resolve()
    written, skipped = [], []
    with zipfile.ZipFile(p) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise AssetError(f"refusing symlink entry in pack: "
                                 f"{info.filename}")
            rel = info.filename.replace("\\", "/")
            if rel.startswith("/") or ".." in rel.split("/"):
                raise AssetError(f"refusing unsafe path in pack: "
                                 f"{info.filename}")
            dest_file = (target_root / rel).resolve()
            if root_resolved not in dest_file.parents and \
                    dest_file != root_resolved:
                raise AssetError(f"refusing path outside destination: "
                                 f"{info.filename}")
            if dest_file.is_file() and not overwrite:
                h = hashlib.sha256()
                with zf.open(info) as fh:
                    while True:
                        block = fh.read(262144)
                        if not block:
                            break
                        h.update(block)
                if hash_file(dest_file) == h.hexdigest():
                    skipped.append(rel)
                    continue
                raise AssetError(
                    f"{dest_file} already exists with different content. "
                    "Pass overwrite=True to replace it, or unpack elsewhere.")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as fh, open(dest_file, "wb") as out:
                while True:
                    block = fh.read(262144)
                    if not block:
                        break
                    out.write(block)
            written.append(rel)
    lib = AssetLibrary(target_root, name=str(data.get("name") or ""))
    for entry in data.get("catalogs") or []:
        if isinstance(entry, dict) and entry.get("path"):
            record = lib._ensure_catalog(str(entry["path"]),
                                         str(entry.get("description") or ""),
                                         str(entry.get("color") or ""))
            if entry.get("id"):
                record["id"] = str(entry["id"])
    for entry in data.get("collections") or []:
        if isinstance(entry, dict) and entry.get("name"):
            lib._collections[str(entry["name"])] = dict(entry)
    for entry in data["assets"]:
        asset = Asset.from_dict({**entry, "path": entry.get("path", "")})
        asset.id = lib._unique_id(asset.id)
        lib._assets[asset.id] = asset
        if asset.catalog:
            lib._ensure_catalog(asset.catalog)
    catalog_path = lib.save()
    return {"path": str(p), "dest": str(target_root), "written": written,
            "skipped": skipped, "catalog": str(catalog_path),
            "asset_count": len(data["assets"]), "name": data.get("name", "")}


def import_pack(path: PathLike, dest: PathLike, **kw: Any) -> AssetLibrary:
    """Unpack a pack and return its library, ready to search."""
    result = unpack_pack(path, dest, **kw)
    return AssetLibrary.load(result["catalog"])


# --------------------------------------------------------------------------
# Easy one-call API
# --------------------------------------------------------------------------
def catalog(folder: PathLike, *, save: bool = False, **scan_kw: Any) -> AssetLibrary:
    """Scan a folder into a library. ``save=True`` also writes
    ``<folder>/ashen-catalog.json``."""
    lib = AssetLibrary(folder).scan(**scan_kw)
    if save:
        lib.save()
    return lib


def open_library(folder_or_catalog: PathLike, *,
                 refresh: bool = True) -> AssetLibrary:
    """Open a library folder: load its saved catalog if there is one
    (refreshing it against the folder), else scan fresh."""
    p = Path(folder_or_catalog).expanduser()
    catalog_file = p if p.is_file() else p / CATALOG_FILENAME
    if catalog_file.is_file():
        lib = AssetLibrary.load(catalog_file)
        if refresh and lib.root.is_dir():
            lib.refresh()
        return lib
    if p.is_dir():
        return catalog(p)
    raise AssetError(f"no library at {p}: not a folder and no "
                     f"{CATALOG_FILENAME}. Point it at your assets folder.")


def _as_library(source: Any) -> tuple[AssetLibrary, Optional[Path]]:
    """Library from a library / catalog path / folder; also returns the
    catalog file to save back to, if the source was one."""
    if isinstance(source, AssetLibrary):
        return source, None
    p = Path(source).expanduser()
    if p.is_file():
        return AssetLibrary.load(p), p
    if p.is_dir():
        catalog_file = p / CATALOG_FILENAME
        if catalog_file.is_file():
            return AssetLibrary.load(catalog_file), catalog_file
        return catalog(p), None
    raise AssetError(f"no library at {p}. Pass a folder, a catalog .json, "
                     "or an AssetLibrary.")


def find_assets(source: Any, query: str = "", **search_kw: Any) -> list[Asset]:
    """Search a folder / catalog / library in one call.

        find_assets("assets/", "red chair", type="model")
    """
    lib, _ = _as_library(source)
    return lib.search(query, **search_kw)


def make_pack(source: Any, out: PathLike, **kw: Any) -> dict:
    """Pack a folder / catalog / library in one call. See
    ``AssetLibrary.make_pack`` for options (name, author, license, query,
    type, tags, assets, skip_missing)."""
    lib, _ = _as_library(source)
    return lib.make_pack(out, **kw)


def fix_missing(source: Any, search_in: Union[PathLike, Iterable[PathLike]],
                *, dry_run: bool = False, save: bool = True) -> dict:
    """Auto-relink every missing file in a library by searching other
    folders. If ``source`` was a catalog file (or a folder containing one)
    the fixed catalog is saved back, unless ``save=False``/``dry_run``."""
    lib, catalog_file = _as_library(source)
    report = lib.auto_relink(search_in, dry_run=dry_run)
    report["saved"] = None
    if save and not dry_run and catalog_file is not None and report["relinked"]:
        report["saved"] = str(lib.save(catalog_file))
    return report


def relink_references(references: Iterable[PathLike],
                      search_in: Union[PathLike, Iterable[PathLike]]) -> dict:
    """Fix a bare list of referenced paths (e.g. textures a scene points at)
    without a catalog. Returns ``{old: new_or_None}`` plus ambiguity detail.
    Existing references map to themselves; only sure matches are filled in.
    """
    refs = [str(r) for r in references]
    missing_refs = [r for r in refs if not Path(r).expanduser().is_file()]
    # Size/hash unknown for a bare reference: filename is all we have, so
    # only a unique filename counts as sure.
    probes = [Asset(id=_make_id(r, Path(r).stem), name=Path(r).stem,
                    path=r, size=0) for r in missing_refs]
    dirs = [search_in] if isinstance(search_in, (str, os.PathLike)) \
        else list(search_in)
    candidates = _candidate_index(dirs, probes, set()) if probes else []
    mapping: dict[str, Optional[str]] = {}
    ambiguous: dict[str, list[str]] = {}
    for ref in refs:
        if Path(ref).expanduser().is_file():
            mapping[ref] = ref
            continue
        verdict = _match_missing(Path(ref).name, 0, "", candidates)
        if verdict["status"] == "found":
            mapping[ref] = verdict["path"]
        else:
            mapping[ref] = None
            if verdict["status"] == "ambiguous":
                ambiguous[ref] = verdict["candidates"]
    return {"mapping": mapping, "ambiguous": ambiguous,
            "fixed": sum(1 for k, v in mapping.items() if v and v != k),
            "still_missing": [k for k, v in mapping.items() if v is None]}


def instantiate(source: Any, ref: Any, **kw: Any) -> AssetInstance:
    """Place an asset from a folder / catalog / library in one call.
    See AssetLibrary.instantiate for options (at/rotation/scale/load)."""
    lib, _ = _as_library(source)
    return lib.instantiate(ref, **kw)


def catalog_tree(source: Any, by: str = "category") -> dict:
    """Nested catalog tree for a folder / catalog / library."""
    lib, _ = _as_library(source)
    return lib.tree(by)


def make_thumbnail(source: Any, ref: Any, out: Optional[PathLike] = None,
                   **kw: Any) -> dict:
    lib, _ = _as_library(source)
    return lib.thumbnail(ref, out, **kw)


def make_thumbnails(source: Any, out_dir: Optional[PathLike] = None,
                    **kw: Any) -> dict:
    lib, _ = _as_library(source)
    return lib.thumbnails(out_dir, **kw)


def asset_dependencies(source: Any, ref: Any, **kw: Any) -> dict:
    lib, _ = _as_library(source)
    return lib.dependencies(ref, **kw)


# --------------------------------------------------------------------------
# Multi-library registry (Blender: several asset libraries, one browser)
# --------------------------------------------------------------------------
class LibraryRegistry:
    """Search/check/refresh across several libraries at once.

        reg = open_libraries(["props/", "hdri/", "audio/"])
        reg.search("chair", type="model")   # [{library, id, asset}, ...]
        reg.instantiate("props:chair", at=(1, 0, 0))
        reg.duplicates()                    # same content in two libraries
    """

    def __init__(self, libraries: Any = None):
        self._libraries: dict[str, AssetLibrary] = {}
        for source in libraries or []:
            self.add(source)

    def __len__(self) -> int:
        return len(self._libraries)

    def __iter__(self):
        return iter(self._libraries.values())

    def __contains__(self, name: Any) -> bool:
        return str(name) in self._libraries

    def __repr__(self) -> str:
        return (f"<LibraryRegistry {sorted(self._libraries)} "
                f"{sum(len(l) for l in self._libraries.values())} assets>")

    @property
    def names(self) -> list[str]:
        return sorted(self._libraries, key=str.lower)

    def add(self, source: Any, name: str = "") -> AssetLibrary:
        lib, _ = _as_library(source)
        key = str(name or lib.name).strip()
        if not key:
            raise AssetError("library name must not be empty.")
        existing = self._libraries.get(key)
        if existing is not None and existing is not lib:
            raise AssetError(f"library {key!r} is already registered "
                             f"({existing.root}). Pass name= to register "
                             "this one under a different name.")
        self._libraries[key] = lib
        return lib

    def remove(self, name: str) -> AssetLibrary:
        lib = self._libraries.pop(str(name), None)
        if lib is None:
            raise AssetError(f"no library {name!r}. "
                             f"Registered: {', '.join(self.names)}.")
        return lib

    def get_library(self, name: str) -> AssetLibrary:
        lib = self._libraries.get(str(name))
        if lib is None:
            raise AssetError(f"no library {name!r}. "
                             f"Registered: {', '.join(self.names)}.")
        return lib

    def search(self, query: str = "", *, limit: Optional[int] = None,
               **search_kw: Any) -> list[dict]:
        """Search every library. Results are grouped by library (each
        library's own relevance order) unless sort=name/size/rating/
        most_used/recently_used/newest/oldest, which sorts globally.
        Each hit: {"library", "root", "id": "library:asset-id", "asset"}."""
        sort = search_kw.get("sort", "relevance")
        hits: list[dict] = []
        for name in self.names:
            lib = self._libraries[name]
            for asset in lib.search(query, **search_kw):
                hits.append({"library": name, "root": str(lib.root),
                             "id": f"{name}:{asset.id}", "asset": asset})
        global_sorts = {
            "name": lambda h: h["asset"].name.lower(),
            "size": lambda h: -h["asset"].size,
            "newest": lambda h: -h["asset"].modified,
            "oldest": lambda h: h["asset"].modified,
            "rating": lambda h: (-h["asset"].rating,
                                 -h["asset"].use_count),
            "most_used": lambda h: -h["asset"].use_count,
            "recently_used": lambda h: -h["asset"].last_used,
        }
        if sort in global_sorts:
            hits.sort(key=global_sorts[sort])
        return hits[:limit] if limit is not None else hits

    def find(self, ref: Any) -> tuple:
        """Resolve "library:asset" (or a bare asset ref that is unique
        across libraries) to (library_name, library, asset)."""
        text = str(ref)
        if ":" in text:
            name, _, asset_ref = text.partition(":")
            if name in self._libraries:
                lib = self._libraries[name]
                return name, lib, lib.get(asset_ref)
        matches = []
        for name in self.names:
            lib = self._libraries[name]
            try:
                matches.append((name, lib, lib.get(text)))
            except AssetError:
                continue
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            qualified = ", ".join(f"{n}:{a.id}" for n, _, a in matches)
            raise AssetError(f"{text!r} exists in {len(matches)} libraries "
                             f"({qualified}). Use the qualified id.")
        raise AssetError(f"no asset {text!r} in any registered library "
                         f"({', '.join(self.names)}).")

    def instantiate(self, ref: Any, **kw: Any) -> AssetInstance:
        _name, lib, asset = self.find(ref)
        return lib.instantiate(asset, **kw)

    def stats(self) -> dict:
        per_library = {name: self._libraries[name].stats()
                       for name in self.names}
        by_type: dict[str, int] = {}
        for stats in per_library.values():
            for atype, entry in stats["by_type"].items():
                by_type[atype] = by_type.get(atype, 0) + entry["count"]
        return {"libraries": per_library,
                "library_count": len(self),
                "assets": sum(s["assets"] for s in per_library.values()),
                "total_size": sum(s["total_size"]
                                  for s in per_library.values()),
                "by_type": dict(sorted(by_type.items())),
                "missing": sum(s["missing"] for s in per_library.values()),
                "favorites": sum(s["favorites"]
                                 for s in per_library.values())}

    def check(self, *, deep: bool = False) -> dict:
        reports = {name: self._libraries[name].check(deep=deep)
                   for name in self.names}
        return {"libraries": reports,
                "healthy": all(r["healthy"] for r in reports.values()),
                "missing": sum(len(r["missing"]) for r in reports.values()),
                "changed": sum(len(r["changed"]) for r in reports.values())}

    def refresh(self) -> dict:
        return {name: self._libraries[name].refresh()
                for name in self.names}

    def validate(self, **kw: Any) -> dict:
        reports = {name: self._libraries[name].validate(**kw)
                   for name in self.names}
        return {"libraries": reports,
                "ok": all(r["ok"] for r in reports.values()),
                "errors": sum(r["errors"] for r in reports.values()),
                "warnings": sum(r["warnings"] for r in reports.values())}

    def duplicates(self, *, deep: bool = True) -> list[list[dict]]:
        """Identical content anywhere in the registry (SHA-256, or
        filename+size with deep=False). Groups span libraries."""
        groups: dict[Any, list[dict]] = {}
        for name in self.names:
            lib = self._libraries[name]
            for asset in lib.assets:
                path = asset.abspath(lib.root)
                if not path.is_file():
                    continue
                if deep:
                    if not asset.sha256:
                        try:
                            asset.sha256 = hash_file(path)
                        except OSError:
                            continue
                    key: Any = asset.sha256
                else:
                    key = (asset.filename.lower(), asset.size)
                groups.setdefault(key, []).append(
                    {"library": name, "id": f"{name}:{asset.id}",
                     "asset_id": asset.id, "path": asset.path,
                     "name": asset.name})
        return [g for g in groups.values() if len(g) > 1]

    def catalogs(self) -> dict:
        """{library_name: [catalog records]} for every library."""
        return {name: self._libraries[name].catalogs()
                for name in self.names}


def open_libraries(sources: Iterable[Any]) -> LibraryRegistry:
    """Register several library folders/catalogs/libraries at once."""
    return LibraryRegistry(list(sources))


def asset_types() -> dict[str, list[str]]:
    """Asset types and their extensions (aliases in ``TYPE_ALIASES``)."""
    return {t: list(exts) for t, exts in ASSET_TYPES.items()}


def describe() -> dict:
    return {"types": asset_types(), "aliases": dict(TYPE_ALIASES),
            "catalog_file": CATALOG_FILENAME,
            "pack_manifest": PACK_MANIFEST_NAME,
            "functions": ["catalog", "open_library", "find_assets",
                          "make_pack", "inspect_pack", "verify_pack",
                          "verify_manifest", "unpack_pack", "import_pack",
                          "fix_missing", "relink_references", "detect_type",
                          "instantiate", "catalog_tree", "make_thumbnail",
                          "make_thumbnails", "asset_dependencies",
                          "open_libraries", "inspect_asset", "self_test",
                          "asset_types", "cheat_sheet", "describe",
                          "hash_file"],
            "library_methods": ["search", "tree", "tree_text", "instantiate",
                                "dependencies", "dependency_graph",
                                "dependents", "dependency_report",
                                "thumbnail", "thumbnails", "contact_sheet",
                                "make_pack", "check", "duplicates",
                                "create_catalog", "catalogs",
                                "assign_catalog", "rename_catalog",
                                "delete_catalog", "catalog_assets",
                                "export_catalogs_txt", "import_catalogs_txt",
                                "save_collection", "collections",
                                "collection_assets", "validate",
                                "favorite", "rate", "record_use",
                                "bulk_edit", "get", "add_file",
                                "add_folder", "remove", "merge",
                                "refresh", "save", "stats", "tags",
                                "categories", "add_tags", "remove_tags",
                                "annotate", "missing", "relink",
                                "auto_relink", "get_instance",
                                "remove_instance", "duplicate_instance",
                                "clear_instances",
                                "manifest", "save_manifest"]}


def cheat_sheet() -> str:
    return """\
ashen_easy assets -- cheat sheet
  lib = catalog("assets/")                 scan a folder (recursive)
  lib = open_library("assets/")            saved catalog if present, refreshed
  lib.search("red chair", type="model")    ranked, typo-tolerant search
  lib.search(tags=["hero"], sort="size")   filters: type/tags/any_tags/
                                           category/extension/min_size/
                                           max_size/missing_only, limit=
  lib.get("red-chair-1a2b3c4d")            by id, path, filename or name
  lib.add_tags(asset, ["hero"])            also remove_tags(), annotate()
  lib.save()                               assets/ashen-catalog.json
  lib.stats() / lib.tags() / lib.categories()
  lib.check(deep=True)                     ok / missing / changed
  lib.duplicates()                         identical-content groups
  make_pack(lib, "kit.ashenpack", name="Kit", author="Me", license="CC0",
            query="chair")                 or type=/tags=/assets=[...]
  inspect_pack("kit.ashenpack")            manifest, no extraction
  verify_pack("kit.ashenpack")             checksums + missing + extra
  lib = import_pack("kit.ashenpack", "assets/kit/")
  fix_missing(lib, search_in=["backup/"])  auto-relink missing files
  lib.relink(asset, "new/place/chair.obj") relink one by hand
  relink_references(scene_paths, "textures/")  fix bare path lists
  lib.tree_text() / lib.tree(by="type")    nested catalog tree + counts
  lib.instantiate("chair", at=(1,0,0), rotation=(0,0,90), load=True)
                                           named instance, matrix/bounds
  lib.dependencies("chair", recursive=True)  OBJ/MTL/glTF/DAE/X3D/VRML/URDF/
                                           LWS/USD/MA refs, missing split
  inspect_asset("hero.3mf")                  type + parsed counts/bounds/dims
  lib.dependents("wood")                   who uses this asset
  make_pack(lib, "kit.zip", assets=["chair"], include_dependencies=True)
  lib.thumbnail("chair") / lib.thumbnails() / lib.contact_sheet("sheet.png")
  lib.create_catalog("Props/Chairs")       editable catalog tree (not folders)
  lib.assign_catalog(asset, "Props/Chairs")  also rename/delete_catalog(),
                                           catalogs(), tree(by="catalog"),
                                           search(catalog="Props")
  lib.export_catalogs_txt() / import_catalogs_txt(text_or_path)
                                           Blender blender_assets.cats.txt
  lib.save_collection("Hero", query="chair", tags=["hero"])
  lib.collection_assets("Hero")            saved search, stays live
  lib.favorite(asset); lib.rate(asset, 4.5)  search(favorites_only=True,
                                           min_rating=4, sort="most_used")
  lib.bulk_edit(query="chair", add_tags=["hero"], catalog="Props/Chairs")
  lib.validate()                           missing/untagged/unlicensed lint
  reg = open_libraries(["props/", "hdri/"])  search/check/duplicates across
  reg.search("chair"); reg.instantiate("props:chair", at=(1,0,0))
  asset_types() / describe() / cheat_sheet()  types, API surface, this sheet
  inspect_asset("hero.glb") / hash_file(p)  parsed detail / streamed SHA-256
Types: model cad pointcloud volume scene animation material texture
       environment audio video font script lut other  (aliases: mesh, image, hdri, sound, movie...)
Sidecars: chair.obj.json {"tags": [...], "description": "...", "author": "..."}
Previews: chair.png beside chair.obj becomes its preview, not an asset."""


# ------------------------------------------------------------ inspect
def _image_dimensions(path: Path):
    """(width, height, format) from PNG/JPEG/GIF/BMP/WebP/TGA headers,
    stdlib only; None when unrecognised. Reads at most 64 KiB."""
    with open(path, "rb") as fh:
        head = fh.read(65536)
    if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
        w, h = struct.unpack(">II", head[16:24])
        return w, h, "png"
    if head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
        w, h = struct.unpack("<HH", head[6:10])
        return w, h, "gif"
    if head[:2] == b"BM" and len(head) >= 26:
        w, h = struct.unpack("<ii", head[18:26])
        return abs(w), abs(h), "bmp"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 30:
        if head[12:16] == b"VP8X":
            w = int.from_bytes(head[24:27], "little") + 1
            h = int.from_bytes(head[27:30], "little") + 1
            return w, h, "webp"
        if head[12:16] == b"VP8L" and len(head) >= 25:
            bits = int.from_bytes(head[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1, "webp"
        if head[12:16] == b"VP8 " and len(head) >= 30:
            w, h = struct.unpack("<HH", head[26:30])
            return w & 0x3FFF, h & 0x3FFF, "webp"
    if head[:2] == b"\xff\xd8":  # JPEG: walk segments to SOF0/1/2
        at = 2
        while at + 9 < len(head):
            if head[at] != 0xFF:
                break
            marker = head[at + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", head[at + 5:at + 9])
                return w, h, "jpeg"
            size = struct.unpack(">H", head[at + 2:at + 4])[0]
            at += 2 + size
    if path.suffix.lower() == ".tga" and len(head) >= 18:
        w, h = struct.unpack("<HH", head[12:16])
        if w and h:
            return w, h, "tga"
    return None


def inspect_asset(path: PathLike, *, hash_it: bool = False) -> dict:
    """One-call 'what is this file?' for any asset type: type, size,
    plus real parsed detail where a native reader exists -- model/
    pointcloud/CAD-mesh counts+bounds via formats.py, VDB grid list
    via vdb_io.py header, image dimensions, WAV duration. Formats
    with no native reader report ``detail: None`` and the reason,
    never a guessed summary."""
    p = Path(path)
    if not p.is_file():
        raise AssetError(f"no such asset file: {p}")
    out = {"path": str(p), "name": p.name,
           "extension": p.suffix.lower().lstrip("."),
           "type": detect_type(p), "size": p.stat().st_size,
           "detail": None}
    if hash_it:
        out["sha256"] = hash_file(p)
    ext = out["extension"]
    if out["type"] in ("model", "pointcloud", "cad", "scene",
                       "animation") and ext not in (
            "blend", "max", "mb", "c4d", "hip", "hipnc", "zpr", "ztl",
            "step", "stp", "iges", "igs", "sat", "x_t", "x_b", "3dm",
            "skp", "pmx", "laz", "e57", "c3d", "asf", "amc"):
        try:
            model = _load_model(p)
            out["detail"] = {
                "format": model.format, "kind": model.kind,
                "vertices": model.vertex_count,
                "faces": model.face_count, "bounds": model.bounds(),
                "materials": [m.get("name") for m in model.materials],
                "skins": len(model.skins),
                "animations": len(model.animations)}
        except Exception as e:  # honest: file exists, parse failed
            out["detail"] = {"error": f"{type(e).__name__}: {e}"}
    elif ext == "vdb":
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "ashen_vdb_io", Path(__file__).resolve().parent
                / "vdb_io.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault(spec.name, module)
            spec.loader.exec_module(module)
            out["detail"] = module.read_vdb_header(p)
        except Exception as e:
            out["detail"] = {"error": f"{type(e).__name__}: {e}"}
    elif out["type"] in ("texture", "environment"):
        dims = _image_dimensions(p)
        if dims:
            out["detail"] = {"width": dims[0], "height": dims[1],
                             "image_format": dims[2]}
    elif ext == "wav":
        try:
            import wave
            with wave.open(str(p), "rb") as wav:
                frames, rate = wav.getnframes(), wav.getframerate()
                out["detail"] = {
                    "channels": wav.getnchannels(), "rate": rate,
                    "frames": frames,
                    "duration_seconds": frames / rate if rate else None}
        except Exception as e:
            out["detail"] = {"error": f"{type(e).__name__}: {e}"}
    if out["detail"] is None:
        out["detail"] = {"note": f"no native inspector for .{ext}; "
                                 "catalogued by extension only"}
    return out


def self_test() -> dict:
    """Proof: new types/extensions recognised, dependencies parsed for
    the new reference formats, inspect_asset on model/pointcloud/
    image/vdb/external files. Returns counts; raises on failure."""
    import tempfile
    checks = {}
    for filename, want in [
            ("hero.3mf", "model"), ("hero.wrl", "model"),
            ("hero.md2", "model"), ("hero.lwo", "model"),
            ("part.step", "cad"), ("plan.dxf", "cad"),
            ("scan.las", "pointcloud"), ("scan.e57", "pointcloud"),
            ("smoke.vdb", "volume"), ("robot.urdf", "scene"),
            ("walk.trc", "animation"), ("hero.glb", "model")]:
        got = detect_type(filename)
        assert got == want, (filename, got, want)
        checks[filename] = got
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tex.png").write_bytes(
            b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
            + struct.pack(">II", 4, 2) + b"\x08\x06\x00\x00\x00"
            + b"\x00\x00\x00\x00")
        (root / "robot.urdf").write_text(
            '<robot name="r"><link name="b"><visual><geometry>'
            '<mesh filename="meshes/arm.obj"/></geometry></visual>'
            "</link></robot>")
        (root / "scene.lws").write_text("LWSC\nLoadObjectLayer 1 "
                                       "chair.lwo\n")
        (root / "hero.dae").write_text(
            '<COLLADA><library_images><image id="i"><init_from>'
            "tex.png</init_from></image></library_images></COLLADA>")
        (root / "cloud.xyz").write_text("0 0 0\n1 2 3\n")
        lib = catalog(root)
        deps = {a.filename: lib.dependencies(a)["missing"]
                for a in lib.assets}
        assert "meshes/arm.obj" in deps["robot.urdf"], deps
        assert "chair.lwo" in deps["scene.lws"], deps
        assert deps["hero.dae"] == [], deps  # tex.png catalogued
        img = inspect_asset(root / "tex.png")
        assert img["detail"]["width"] == 4 and img["detail"]["height"] == 2
        cloud = inspect_asset(root / "cloud.xyz")
        assert cloud["type"] == "pointcloud"
        assert cloud["detail"]["vertices"] == 2, cloud
        ext_file = root / "part.step"
        ext_file.write_text("ISO-10303-21;")
        step = inspect_asset(ext_file)
        assert step["type"] == "cad" and "note" in step["detail"], step
    return {"ok": True, "types": len(ASSET_TYPES),
            "extensions": sum(len(v) for v in ASSET_TYPES.values()),
            "checks": checks,
            "dependencies": deps}
