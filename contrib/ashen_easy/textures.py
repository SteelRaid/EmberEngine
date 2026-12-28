"""Easy image + procedural textures for Ashen -- light, stdlib-first.

    from textures import load_texture, checker, noise, brick, gradient

    albedo = load_texture("wall.png", role="albedo", tiling=(4, 4),
                          wrap="repeat", filter="linear")
    floor  = checker(size=256, squares=8, color1="#222222", color2="#eeeeee")
    stone  = noise(size=256, scale=6, seed=7, tileable=True)
    wall   = brick(size=(512, 256), rows=8, cols=4, mortar="#cccccc")
    sky    = gradient(size=256, color1="#87ceeb", color2="#ffffff",
                      direction="bottom_to_top")

    albedo.sample(0.5, 0.5)        # floats 0..1, UV transform+wrap+filter applied
    albedo.sample_linear(0.5, 0.5) # same, converted to linear if sRGB
    albedo.material_color()        # "#rrggbb" average -- Ashen Material fallback
    floor.save("floor.png")        # PNG or PPM, by extension

Conventions: pixels are 8-bit, row-major, row 0 is the TOP of the image.
UVs follow OpenGL: u=0 left, v=0 bottom (so v=1 samples the top row).
``flip_y=True`` on load flips rows for pipelines that want the opposite.

Wiring: ``pathtrace.Material(texture=..., roughness_texture=...,
bump_texture=..., normal_texture=...)`` samples these in the render path
(sphere/plane UVs), ``Scene(environment=load_environment("sky.hdr"))``
lights + backgrounds from an equirect HDRI with importance sampling, and
the GL core renderer samples the albedo slot: ``make_material(texture=tex)``
/ ``tex.to_core()`` -> ``ashen_core.Material(texture=...)`` with mesh UVs.  PNG (8/16-bit, non-interlaced), PPM/PGM, BMP and
TGA decode in pure Python; JPEG/WebP/interlaced PNG use Pillow *if*
installed and otherwise raise :class:`TextureError` with the fix.  numpy
is used only when present (faster noise, ``to_numpy``); nothing needs it.
No modelling, GUI or 2D drawing here -- textures only.
"""
from __future__ import annotations

import bisect
import math
import struct
import sys
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

__all__ = [
    "Texture", "TextureError", "Sampler", "UVTransform", "core_texture",
    "load_texture", "load_texture_bytes", "texture",
    "checker", "gradient", "noise", "brick", "solid", "procedural",
    "voronoi", "wave", "musgrave", "magic", "height_to_normal",
    "checker_texture", "gradient_texture", "noise_texture", "brick_texture",
    "musgrave_texture", "magic_texture",
    "EnvironmentTexture", "load_environment", "procedural_environment",
    "srgb_to_linear", "linear_to_srgb", "color_space_for_role",
    "parse_color", "COLOR_SPACES", "WRAP_MODES", "FILTERS", "ROLES",
]

COLOR_SPACES = ("srgb", "linear", "non-color")
WRAP_MODES = ("repeat", "mirrored", "clamp")
FILTERS = ("nearest", "linear")
# role -> default colour space. Colour maps are authored in sRGB; data maps
# (roughness/normal/...) must NOT be gamma-decoded or lighting goes wrong.
ROLES = {
    "albedo": "srgb", "base_color": "srgb", "diffuse": "srgb",
    "emissive": "srgb", "color": "srgb",
    "roughness": "non-color", "metallic": "non-color", "metalness": "non-color",
    "normal": "non-color", "ao": "non-color", "occlusion": "non-color",
    "height": "non-color", "displacement": "non-color", "mask": "non-color",
    "alpha": "non-color", "data": "non-color", "linear": "linear",
}
_ROLE_ALIASES = {"basecolor": "base_color", "base-colour": "base_color",
                 "colour": "color", "ambient_occlusion": "ao"}
_SPACE_ALIASES = {"srgb": "srgb", "s-rgb": "srgb", "linear": "linear",
                  "non-color": "non-color", "non_color": "non-color",
                  "noncolor": "non-color", "raw": "non-color",
                  "data": "non-color", "none": "non-color"}
_WRAP_ALIASES = {"repeat": "repeat", "tile": "repeat", "wrap": "repeat",
                 "mirrored": "mirrored", "mirror": "mirrored",
                 "mirrored_repeat": "mirrored", "clamp": "clamp",
                 "clamp_to_edge": "clamp", "edge": "clamp"}
_FILTER_ALIASES = {"nearest": "nearest", "point": "nearest",
                   "linear": "linear", "bilinear": "linear", "smooth": "linear"}
_NAMED = {"black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0),
          "green": (0, 180, 0), "blue": (0, 0, 255), "gray": (128, 128, 128),
          "grey": (128, 128, 128), "yellow": (255, 220, 0),
          "orange": (255, 140, 0), "brown": (140, 80, 50),
          "terracotta": (180, 90, 60), "sage": (150, 170, 140),
          "sky": (135, 206, 235), "sand": (220, 200, 160)}
_MAX_DIM, _MAX_PIXELS = 8192, 64 * 1024 * 1024


class TextureError(ValueError):
    """A texture problem with the fix written into the message."""


def _core_texture_class():
    """ashen_core.Texture from the SAME module scene_easy loaded (so
    isinstance checks in core Material pass on either import path)."""
    import sys
    try:
        from . import scene_easy
        module = sys.modules.get(scene_easy.Material.__module__)
        if module is not None and hasattr(module, "Texture"):
            return module.Texture
    except Exception:
        pass
    try:
        from ashen_core import Texture
        return Texture
    except Exception as exc:
        raise TextureError(
            "could not import ashen_core.Texture; install Ashen Core or "
            "keep contrib/ inside the repo, or pass texture_cls=") from exc


def core_texture(texture, texture_cls=None):
    """Easy Texture (or already-core Texture) -> ashen_core.Texture."""
    if isinstance(texture, Texture):
        return texture.to_core(texture_cls)
    cls = texture_cls or _core_texture_class()
    if isinstance(texture, cls):
        return texture
    raise TextureError(
        f"texture must be an ashen_easy Texture (load_texture/checker/...) "
        f"or ashen_core.Texture, got {type(texture).__name__}")


# ------------------------------------------------------------------ helpers
def _choice(value, aliases, what):
    key = str(value).strip().lower().replace(" ", "_")
    if key not in aliases:
        raise TextureError(f"{what} must be one of {sorted(set(aliases.values()))}, "
                           f"got {value!r}")
    return aliases[key]


def color_space_for_role(role):
    """Default colour space for a map role, e.g. 'albedo'->'srgb'."""
    key = str(role).strip().lower().replace(" ", "_")
    key = _ROLE_ALIASES.get(key, key)
    if key not in ROLES:
        raise TextureError(f"role must be one of {sorted(ROLES)}, got {role!r}")
    return ROLES[key]


def _resolve_space(color_space, role):
    if color_space is None or str(color_space).lower() == "auto":
        return color_space_for_role(role) if role else "srgb"
    return _choice(color_space, _SPACE_ALIASES, "color_space")


def parse_color(color, channels=3):
    """'#rgb'/'#rrggbb[aa]', a name, 0..1 floats, 0..255 ints -> byte tuple."""
    if isinstance(color, str):
        s = color.strip().lower()
        if s in _NAMED:
            rgb = _NAMED[s]
        elif s.startswith("#") and len(s) in (4, 7, 9):
            try:
                vals = [int(s[i:i + (1 if len(s) == 4 else 2)], 16)
                        for i in range(1, len(s), 1 if len(s) == 4 else 2)]
            except ValueError:
                raise TextureError(f"bad hex colour {color!r}, use '#rrggbb'") from None
            rgb = tuple(v * 17 if len(s) == 4 else v for v in vals)
        else:
            raise TextureError(f"unknown colour {color!r}; use '#rrggbb', "
                               f"(r, g, b) or one of {sorted(_NAMED)}")
    elif isinstance(color, (int, float)):
        rgb = (_byte(color),) * 3
    else:
        try:
            rgb = tuple(_byte(v) for v in color)
        except TypeError:
            raise TextureError(f"bad colour {color!r}") from None
        if len(rgb) == 1:
            rgb = rgb * 3
        elif len(rgb) not in (3, 4):
            raise TextureError(f"colour needs 1, 3 or 4 values, got {color!r}")
    if channels == 1:
        return (round(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]),)
    if channels == 3:
        return rgb[:3]
    return rgb[:3] + (rgb[3] if len(rgb) == 4 else 255,)


def _byte(v):
    # ints are 0..255, floats are 0..1 -- so (1, 1, 1) is near-black
    # while (1.0, 1.0, 1.0) is white, with no guessing between them.
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TextureError(f"colour values must be numbers, got {v!r}")
    if not math.isfinite(v):
        raise TextureError("colour values must be finite")
    return max(0, min(255, v if isinstance(v, int) else round(v * 255)))


def _size(size, width=None, height=None):
    if width is not None or height is not None:
        w = width if width is not None else height
        h = height if height is not None else width
    elif isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise TextureError(f"size must be an int or (width, height), got {size!r}")
        w, h = size
    else:
        w = h = size
    w, h = int(w), int(h)
    if not (1 <= w <= _MAX_DIM and 1 <= h <= _MAX_DIM) or w * h > _MAX_PIXELS:
        raise TextureError(f"texture size {w}x{h} out of range "
                           f"(1..{_MAX_DIM} per side, <= {_MAX_PIXELS} pixels)")
    return w, h


def _channels(channels):
    if channels not in (1, 3, 4):
        raise TextureError(f"channels must be 1 (gray), 3 (RGB) or 4 (RGBA), "
                           f"got {channels!r}")
    return channels


def srgb_to_linear(v):
    """sRGB 0..1 -> linear 0..1 (scalar or tuple)."""
    if isinstance(v, (tuple, list)):
        return tuple(srgb_to_linear(x) for x in v)
    v = float(v)
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def linear_to_srgb(v):
    """Linear 0..1 -> sRGB 0..1 (scalar or tuple)."""
    if isinstance(v, (tuple, list)):
        return tuple(linear_to_srgb(x) for x in v)
    v = max(0.0, float(v))
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


# ------------------------------------------------------------------ params
@dataclass(frozen=True)
class Sampler:
    """How a renderer should sample: wrap per axis, filter, anisotropy."""
    wrap_u: str = "repeat"
    wrap_v: str = "repeat"
    filter: str = "linear"
    anisotropy: float = 1.0
    mipmaps: bool = True

    def __post_init__(self):
        object.__setattr__(self, "wrap_u", _choice(self.wrap_u, _WRAP_ALIASES, "wrap_u"))
        object.__setattr__(self, "wrap_v", _choice(self.wrap_v, _WRAP_ALIASES, "wrap_v"))
        object.__setattr__(self, "filter", _choice(self.filter, _FILTER_ALIASES, "filter"))
        a = float(self.anisotropy)
        if not math.isfinite(a) or not 1.0 <= a <= 16.0:
            raise TextureError(f"anisotropy must be 1..16, got {self.anisotropy!r}")
        object.__setattr__(self, "anisotropy", a)

    @classmethod
    def make(cls, wrap="repeat", wrap_u=None, wrap_v=None, filter="linear",
             anisotropy=1.0, mipmaps=True):
        return cls(wrap_u or wrap, wrap_v or wrap, filter, anisotropy, mipmaps)


@dataclass(frozen=True)
class UVTransform:
    """UV tiling/offset/rotation about a pivot (default centre).

    apply:  uv' = R(rotation) . ((uv - center) * scale) + center + offset
    ``scale`` is tiling: (4, 4) repeats the texture 4x4 across the surface.
    """
    scale: tuple = (1.0, 1.0)
    offset: tuple = (0.0, 0.0)
    rotation: float = 0.0          # degrees, counter-clockwise
    center: tuple = (0.5, 0.5)

    def __post_init__(self):
        for name in ("scale", "offset", "center"):
            v = getattr(self, name)
            if isinstance(v, (int, float)):
                v = (float(v), float(v))
            try:
                v = (float(v[0]), float(v[1]))
            except (TypeError, IndexError, ValueError):
                raise TextureError(f"uv {name} must be a number or (u, v), "
                                   f"got {v!r}") from None
            if not all(math.isfinite(x) for x in v):
                raise TextureError(f"uv {name} must be finite, got {v!r}")
            object.__setattr__(self, name, v)
        if self.scale[0] == 0 or self.scale[1] == 0:
            raise TextureError("uv scale/tiling must be nonzero")
        if not math.isfinite(float(self.rotation)):
            raise TextureError("uv rotation must be finite degrees")
        object.__setattr__(self, "rotation", float(self.rotation))

    def apply(self, u, v):
        x = (float(u) - self.center[0]) * self.scale[0]
        y = (float(v) - self.center[1]) * self.scale[1]
        if self.rotation:
            r = math.radians(self.rotation)
            c, s = math.cos(r), math.sin(r)
            x, y = x * c - y * s, x * s + y * c
        return (x + self.center[0] + self.offset[0],
                y + self.center[1] + self.offset[1])

    def matrix(self):
        """3x3 row-major homogeneous matrix equivalent to apply()."""
        r = math.radians(self.rotation)
        c, s = math.cos(r), math.sin(r)
        a, b = c * self.scale[0], -s * self.scale[1]
        d, e = s * self.scale[0], c * self.scale[1]
        cx, cy = self.center
        return ((a, b, cx + self.offset[0] - a * cx - b * cy),
                (d, e, cy + self.offset[1] - d * cx - e * cy),
                (0.0, 0.0, 1.0))


def _uv_transform(uv_transform=None, tiling=None, scale=None, offset=None,
                  rotation=0.0, center=(0.5, 0.5)):
    if uv_transform is not None:
        if not isinstance(uv_transform, UVTransform):
            raise TextureError("uv_transform must be a UVTransform")
        if tiling is not None or scale is not None or offset is not None or rotation:
            raise TextureError("pass uv_transform OR tiling/offset/rotation, not both")
        return uv_transform
    return UVTransform(scale=tiling if tiling is not None else
                       (scale if scale is not None else (1.0, 1.0)),
                       offset=offset or (0.0, 0.0), rotation=rotation,
                       center=center)


# ------------------------------------------------------------------ texture
@dataclass
class Texture:
    """8-bit texture data + the parameters a renderer needs to sample it."""
    width: int
    height: int
    data: bytes                       # row-major, row 0 = top, len w*h*channels
    channels: int = 3
    color_space: str = "srgb"
    role: str = "albedo"
    sampler: Sampler = field(default_factory=Sampler)
    uv_transform: UVTransform = field(default_factory=UVTransform)
    name: str = ""
    source: str = ""                  # path, or "procedural:checker" etc.
    format: str = ""                  # "png" / "ppm" / "procedural" ...

    def __post_init__(self):
        self.width, self.height = _size((self.width, self.height))
        self.channels = _channels(self.channels)
        self.data = bytes(self.data)
        want = self.width * self.height * self.channels
        if len(self.data) != want:
            raise TextureError(f"data is {len(self.data)} bytes, need {want} "
                               f"for {self.width}x{self.height}x{self.channels}")
        self.color_space = _choice(self.color_space, _SPACE_ALIASES, "color_space")
        if not isinstance(self.sampler, Sampler):
            raise TextureError("sampler must be a Sampler")
        if not isinstance(self.uv_transform, UVTransform):
            raise TextureError("uv_transform must be a UVTransform")

    # -- basics -----------------------------------------------------------
    @property
    def size(self):
        return (self.width, self.height)

    def __repr__(self):
        return (f"Texture({self.width}x{self.height}x{self.channels} "
                f"{self.color_space} role={self.role!r} name={self.name!r})")

    def pixel(self, x, y):
        """Byte tuple at pixel (x, y); (0, 0) is top-left."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise TextureError(f"pixel ({x}, {y}) outside {self.width}x{self.height}")
        i = (y * self.width + x) * self.channels
        return tuple(self.data[i:i + self.channels])

    def with_params(self, *, wrap=None, wrap_u=None, wrap_v=None, filter=None,
                    anisotropy=None, mipmaps=None, tiling=None, offset=None,
                    rotation=None, color_space=None, role=None, name=None):
        """Copy with new sampler/UV/space params (pixel data shared, cheap)."""
        s = self.sampler
        sampler = Sampler.make(wrap or s.wrap_u, wrap_u, wrap_v or
                               (wrap if wrap else None), filter or s.filter,
                               s.anisotropy if anisotropy is None else anisotropy,
                               s.mipmaps if mipmaps is None else mipmaps)
        uv = self.uv_transform
        if tiling is not None or offset is not None or rotation is not None:
            uv = UVTransform(scale=tiling if tiling is not None else uv.scale,
                             offset=offset if offset is not None else uv.offset,
                             rotation=uv.rotation if rotation is None else rotation,
                             center=uv.center)
        return replace(self, sampler=sampler, uv_transform=uv,
                       color_space=color_space or self.color_space,
                       role=role or self.role, name=self.name if name is None else name)

    def to_dict(self):
        """Plain-dict params for a renderer/material layer (no pixel data)."""
        s, uv = self.sampler, self.uv_transform
        return {"name": self.name, "source": self.source, "format": self.format,
                "width": self.width, "height": self.height,
                "channels": self.channels, "color_space": self.color_space,
                "role": self.role,
                "sampler": {"wrap_u": s.wrap_u, "wrap_v": s.wrap_v,
                            "filter": s.filter, "anisotropy": s.anisotropy,
                            "mipmaps": s.mipmaps},
                "uv_transform": {"scale": uv.scale, "offset": uv.offset,
                                 "rotation": uv.rotation, "center": uv.center,
                                 "matrix": uv.matrix()}}

    # -- sampling ---------------------------------------------------------
    def sample(self, u, v, *, apply_uv_transform=True):
        """Float tuple 0..1 at UV (u right, v up), wrap+filter applied."""
        if apply_uv_transform:
            u, v = self.uv_transform.apply(u, v)
        u = _wrap(float(u), self.sampler.wrap_u)
        v = _wrap(float(v), self.sampler.wrap_v)
        # pixel-space coords, texel centres at (i+0.5)/w; v up -> row flipped
        x, y = u * self.width - 0.5, (1.0 - v) * self.height - 0.5
        if self.sampler.filter == "nearest" or (self.width == 1 and self.height == 1):
            return tuple(c / 255 for c in self.pixel(
                min(self.width - 1, max(0, round(x))),
                min(self.height - 1, max(0, round(y)))))
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        out = []
        for ch in range(self.channels):
            def at(xx, yy):
                xx = _wrap_index(xx, self.width, self.sampler.wrap_u)
                yy = _wrap_index(yy, self.height, self.sampler.wrap_v)
                return self.data[(yy * self.width + xx) * self.channels + ch]
            top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
            bot = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx
            out.append((top * (1 - fy) + bot * fy) / 255)
        return tuple(out)

    def sample_linear(self, u, v, **kw):
        """sample(), decoded to linear light if this texture is sRGB.
        Alpha (channel 4) and non-colour data are never gamma-decoded."""
        px = self.sample(u, v, **kw)
        if self.color_space != "srgb":
            return px
        n = min(self.channels, 3)
        return srgb_to_linear(px[:n]) + px[n:]

    def average_color(self):
        """Mean colour as floats 0..1 (alpha ignored)."""
        n = self.width * self.height
        ch = min(self.channels, 3)
        return tuple(sum(self.data[c::self.channels]) / (255 * n)
                     for c in range(ch))

    def material_color(self):
        """'#rrggbb' average -- drop-in Ashen Material(color=...) fallback."""
        avg = self.average_color()
        if self.channels == 1:
            avg = avg * 3
        elif self.color_space == "linear":   # Material hex is sRGB-authored
            avg = linear_to_srgb(avg)
        return "#" + "".join(f"{max(0, min(255, round(c * 255))):02x}" for c in avg)

    def to_core(self, texture_cls=None):
        """Convert to an ``ashen_core.Texture`` for the GL renderer.

        Sampler wrap/filter/anisotropy/mipmaps, colour space and the full
        UV transform (scale/offset/rotation/centre) carry over. Only
        albedo-role textures convert: a roughness/normal map in the albedo
        slot would shade wrong, so it raises instead of silently doing so.
        """
        if self.role not in ("albedo", "base_color", "diffuse", "color"):
            raise TextureError(
                f"role {self.role!r} cannot go in the core albedo slot; "
                "load it with role='albedo' for colour, or use pathtrace "
                "for roughness/normal/bump slots")
        if texture_cls is None:
            texture_cls = _core_texture_class()
        uv, sampler = self.uv_transform, self.sampler
        return texture_cls(
            self.width, self.height, self.data, channels=self.channels,
            color_space=self.color_space, wrap_u=sampler.wrap_u,
            wrap_v=sampler.wrap_v, filter=sampler.filter,
            anisotropy=sampler.anisotropy, mipmaps=sampler.mipmaps,
            uv_scale=uv.scale, uv_offset=uv.offset,
            uv_rotation=uv.rotation, uv_center=uv.center)

    # -- transforms (return new textures) ---------------------------------
    def flip_y(self):
        row = self.width * self.channels
        rows = [self.data[i:i + row] for i in range(0, len(self.data), row)]
        return replace(self, data=b"".join(reversed(rows)))

    def flip_x(self):
        c, w = self.channels, self.width
        out = bytearray(len(self.data))
        for y in range(self.height):
            base = y * w * c
            for x in range(w):
                out[base + x * c:base + (x + 1) * c] = \
                    self.data[base + (w - 1 - x) * c:base + (w - x) * c]
        return replace(self, data=bytes(out))

    def convert_channels(self, channels):
        channels = _channels(channels)
        if channels == self.channels:
            return replace(self)
        out = bytearray(self.width * self.height * channels)
        src, c = self.data, self.channels
        for i in range(self.width * self.height):
            px = src[i * c:(i + 1) * c]
            rgb = (px[0],) * 3 if c == 1 else tuple(px[:3])
            val = (round(0.2126 * rgb[0] + 0.7152 * rgb[1]
                         + 0.0722 * rgb[2]),) if channels == 1 else \
                rgb + ((px[3] if c == 4 else 255),) if channels == 4 else rgb
            out[i * channels:(i + 1) * channels] = bytes(val)
        return replace(self, data=bytes(out), channels=channels)

    def grayscale(self):
        return self.convert_channels(1)

    def convert_color_space(self, color_space):
        """Bake an sRGB<->linear conversion into the pixels (alpha untouched).
        'non-color' is a label, not a conversion: relabelling only."""
        target = _choice(color_space, _SPACE_ALIASES, "color_space")
        if target == self.color_space or "non-color" in (target, self.color_space):
            return replace(self, color_space=target)
        fn = srgb_to_linear if self.color_space == "srgb" else linear_to_srgb
        lut = bytes(round(fn(i / 255) * 255) for i in range(256))
        if self.channels == 4:  # keep alpha bytes exact
            out = bytearray(self.data)
            for c in range(3):
                out[c::4] = self.data[c::4].translate(lut)
            data = bytes(out)
        else:
            data = self.data.translate(lut)
        return replace(self, data=data, color_space=target)

    def resize(self, size, *, filter="linear"):
        w, h = _size(size)
        if (w, h) == self.size:
            return replace(self)
        filt = _choice(filter, _FILTER_ALIASES, "filter")
        probe = replace(self, sampler=replace(self.sampler, filter=filt,
                                              wrap_u="clamp", wrap_v="clamp"),
                        uv_transform=UVTransform())
        out = bytearray(w * h * self.channels)
        for y in range(h):
            for x in range(w):
                px = probe.sample((x + 0.5) / w, 1 - (y + 0.5) / h)
                i = (y * w + x) * self.channels
                out[i:i + self.channels] = bytes(round(c * 255) for c in px)
        return replace(self, width=w, height=h, data=bytes(out))

    def mip_levels(self):
        """[self, half, quarter, ..., 1x1] box-filtered (for upload/tests)."""
        levels, cur = [self], self
        while cur.width > 1 or cur.height > 1:
            w, h = max(1, cur.width // 2), max(1, cur.height // 2)
            c, out = cur.channels, bytearray(w * h * cur.channels)
            for y in range(h):
                for x in range(w):
                    for ch in range(c):
                        vals = [cur.data[((min(cur.height - 1, 2 * y + dy)) * cur.width
                                           + min(cur.width - 1, 2 * x + dx)) * c + ch]
                                for dy in (0, 1) for dx in (0, 1)]
                        out[(y * w + x) * c + ch] = round(sum(vals) / 4)
            cur = replace(cur, width=w, height=h, data=bytes(out))
            levels.append(cur)
        return levels

    # -- numpy / files ------------------------------------------------------
    def to_numpy(self):
        """(h, w, channels) uint8 array. Needs numpy; raises with the fix."""
        try:
            import numpy as np
        except ImportError:
            raise TextureError("to_numpy needs numpy: pip install numpy "
                               "(everything else works without it)") from None
        return np.frombuffer(self.data, dtype=np.uint8).reshape(
            self.height, self.width, self.channels).copy()

    @classmethod
    def from_numpy(cls, array, **kw):
        try:
            import numpy as np
        except ImportError:
            raise TextureError("from_numpy needs numpy: pip install numpy") from None
        a = np.asarray(array)
        if a.ndim == 2:
            a = a[:, :, None]
        if a.ndim != 3 or a.shape[2] not in (1, 3, 4):
            raise TextureError(f"array must be (h, w) or (h, w, 1|3|4), got {a.shape}")
        if a.dtype != np.uint8:  # float 0..1 (or 0..255) -> bytes
            a = np.clip(np.round(a * 255 if a.max(initial=0) <= 1.0 else a),
                        0, 255).astype(np.uint8)
        kw.setdefault("source", "numpy")
        return cls(a.shape[1], a.shape[0], a.tobytes(), channels=a.shape[2], **kw)

    @classmethod
    def from_pixels(cls, rows, **kw):
        """Texture from rows of colour tuples/hex, top row first."""
        rows = [list(r) for r in rows]
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise TextureError("rows must be a non-empty rectangle of colours")
        channels = _channels(kw.pop("channels", 3))
        data = b"".join(bytes(parse_color(px, channels))
                        for row in rows for px in row)
        return cls(len(rows[0]), len(rows), data, channels=channels, **kw)

    def save(self, path):
        """Write .png or .ppm/.pgm (pure Python). Returns the path."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext == ".png":
            p.write_bytes(_encode_png(self))
        elif ext in (".ppm", ".pgm"):
            gray = self.channels == 1 or ext == ".pgm"
            tex = self.grayscale() if gray and self.channels != 1 else \
                self.convert_channels(3) if self.channels == 4 else self
            magic = b"P5" if tex.channels == 1 else b"P6"
            p.write_bytes(b"%s\n%d %d\n255\n" % (magic, tex.width, tex.height)
                          + tex.data)
        else:
            raise TextureError(f"save supports .png/.ppm/.pgm, got {ext!r} "
                               f"(use Pillow for {ext or 'other formats'})")
        return str(p)


def _wrap(t, mode):
    if mode == "clamp":
        return min(1.0, max(0.0, t))
    if mode == "repeat":
        return t - math.floor(t)
    m = t % 2.0                       # mirrored
    return m if m <= 1.0 else 2.0 - m


def _wrap_index(i, n, mode):
    if mode == "clamp":
        return min(n - 1, max(0, i))
    if mode == "repeat":
        return i % n
    m = i % (2 * n)                   # mirrored
    return m if m < n else 2 * n - 1 - m


# ------------------------------------------------------------------ loaders
def load_texture(path, *, role="albedo", color_space="auto", wrap="repeat",
                 wrap_u=None, wrap_v=None, filter="linear", anisotropy=1.0,
                 mipmaps=True, tiling=None, offset=None, rotation=0.0,
                 uv_transform=None, flip_y=False, channels=None, resize=None,
                 name=None):
    """Load an image file as a Texture with sampler/UV/colour-space params.

    role picks the default colour space (albedo/emissive -> sRGB,
    roughness/normal/... -> non-color); pass color_space to override.
    tiling=(4, 4) repeats it 4x4; channels=1|3|4 converts; resize=(w, h).
    """
    p = Path(path)
    if not p.is_file():
        raise TextureError(f"texture file not found: {path} "
                           f"(check the path; cwd is {Path.cwd()})")
    tex = load_texture_bytes(p.read_bytes(), role=role, color_space=color_space,
                             wrap=wrap, wrap_u=wrap_u, wrap_v=wrap_v,
                             filter=filter, anisotropy=anisotropy,
                             mipmaps=mipmaps, tiling=tiling, offset=offset,
                             rotation=rotation, uv_transform=uv_transform,
                             flip_y=flip_y, channels=channels, resize=resize,
                             name=name or p.stem)
    tex.source = str(p)
    return tex


def load_texture_bytes(data, *, format=None, role="albedo", color_space="auto",
                       wrap="repeat", wrap_u=None, wrap_v=None, filter="linear",
                       anisotropy=1.0, mipmaps=True, tiling=None, offset=None,
                       rotation=0.0, uv_transform=None, flip_y=False,
                       channels=None, resize=None, name=""):
    """load_texture() from bytes; format auto-detected from magic bytes."""
    data = bytes(data)
    fmt = (format or _detect(data)).lower().lstrip(".")
    decoders = {"png": _decode_png, "ppm": _decode_pnm, "pgm": _decode_pnm,
                "pnm": _decode_pnm, "bmp": _decode_bmp, "tga": _decode_tga}
    if fmt in decoders:
        try:
            w, h, ch, pixels = decoders[fmt](data)
        except TextureError:
            if not _has_pillow():
                raise
            w, h, ch, pixels = _decode_pillow(data, fmt)
    else:
        w, h, ch, pixels = _decode_pillow(data, fmt)
    tex = Texture(w, h, pixels, channels=ch,
                  color_space=_resolve_space(color_space, role), role=role,
                  sampler=Sampler.make(wrap, wrap_u, wrap_v, filter,
                                       anisotropy, mipmaps),
                  uv_transform=_uv_transform(uv_transform, tiling, None,
                                             offset, rotation),
                  name=name, source="bytes", format=fmt)
    if channels is not None:
        tex = tex.convert_channels(channels)
    if resize is not None:
        tex = tex.resize(resize)
    return tex.flip_y() if flip_y else tex


# Friendly alias: texture("wall.png", tiling=(2, 2))
texture = load_texture


def _detect(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:2] in (b"P2", b"P3", b"P5", b"P6"):
        return "ppm"
    if data[:2] == b"BM":
        return "bmp"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if len(data) > 18 and data[2] in (2, 3, 10, 11) and data[16] in (8, 24, 32):
        return "tga"
    raise TextureError("unrecognised image data; supported natively: PNG, "
                       "PPM/PGM, BMP, TGA (JPEG/WebP need Pillow installed)")


def _has_pillow():
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


def _decode_pillow(data, fmt):
    try:
        import io
        from PIL import Image
    except ImportError:
        raise TextureError(f"{fmt} textures need Pillow: pip install Pillow "
                           f"(PNG/PPM/BMP/TGA work without it)") from None
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise TextureError(f"could not decode {fmt} image: {exc}") from exc
    if img.mode not in ("L", "RGB", "RGBA"):
        img = img.convert("RGBA" if "A" in img.getbands() or
                          img.info.get("transparency") is not None else "RGB")
    return img.width, img.height, len(img.getbands()), img.tobytes()


def _decode_png(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise TextureError("not a PNG file (bad signature)")
    pos, idat, palette, trns, header = 8, bytearray(), None, None, None
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        if len(chunk) < length:
            raise TextureError("truncated PNG chunk")
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk[:13])
        elif kind == b"PLTE":
            palette = [tuple(chunk[i:i + 3]) for i in range(0, len(chunk) - 2, 3)]
        elif kind == b"tRNS":
            trns = chunk
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
        pos += 12 + length
    if header is None or not idat:
        raise TextureError("PNG missing IHDR/IDAT")
    w, h, depth, ctype, _comp, _filt, interlace = header
    _size((w, h))
    if interlace:
        raise TextureError("interlaced PNG needs Pillow: pip install Pillow")
    if depth not in (8, 16):
        raise TextureError(f"PNG bit depth {depth} needs Pillow: pip install Pillow")
    src_ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ctype)
    if src_ch is None:
        raise TextureError(f"unsupported PNG colour type {ctype}")
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error as exc:
        raise TextureError(f"corrupt PNG image data: {exc}") from exc
    bpp = src_ch * (depth // 8)                # bytes per pixel (filter unit)
    stride = w * bpp
    if len(raw) < h * (stride + 1):
        raise TextureError("truncated PNG image data")
    rows, prev, p = [], bytearray(stride), 0
    for _y in range(h):
        ftype, line = raw[p], bytearray(raw[p + 1:p + 1 + stride])
        p += stride + 1
        for i in range(stride):                # unfilter (PNG spec filters)
            a = line[i - bpp] if i >= bpp else 0
            b, c = prev[i], prev[i - bpp] if i >= bpp else 0
            if ftype == 1:
                line[i] = (line[i] + a) & 255
            elif ftype == 2:
                line[i] = (line[i] + b) & 255
            elif ftype == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif ftype == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
                line[i] = (line[i] + pred) & 255
            elif ftype != 0:
                raise TextureError(f"bad PNG row filter {ftype}")
        rows.append(bytes(line))
        prev = line
    if depth == 16:                            # keep the high byte
        rows = [r[::2] for r in rows]
        src_ch_bpp = src_ch
    else:
        src_ch_bpp = src_ch
    flat = b"".join(rows)
    if ctype == 3:                             # palette (+ optional alpha)
        if not palette:
            raise TextureError("palette PNG missing PLTE chunk")
        ch = 4 if trns else 3
        out = bytearray(w * h * ch)
        for i, idx in enumerate(flat):
            if idx >= len(palette):
                raise TextureError("PNG palette index out of range")
            out[i * ch:i * ch + 3] = bytes(palette[idx])
            if ch == 4:
                out[i * ch + 3] = trns[idx] if idx < len(trns) else 255
        return w, h, ch, bytes(out)
    if ctype == 4:                             # gray+alpha -> RGBA
        out = bytearray(w * h * 4)
        out[0::4] = out[1::4] = out[2::4] = flat[0::2]
        out[3::4] = flat[1::2]
        return w, h, 4, bytes(out)
    return w, h, src_ch_bpp, flat


def _encode_png(tex):
    ctype = {1: 0, 3: 2, 4: 6}[tex.channels]
    stride = tex.width * tex.channels
    raw = b"".join(b"\x00" + tex.data[y * stride:(y + 1) * stride]
                   for y in range(tex.height))

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", tex.width, tex.height,
                                         8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def _decode_pnm(data):
    tokens, i = [], 0
    while len(tokens) < 4:                     # header, '#' comments allowed
        while i < len(data) and chr(data[i]) in " \t\r\n":
            i += 1
        if i < len(data) and data[i:i + 1] == b"#":
            while i < len(data) and data[i:i + 1] != b"\n":
                i += 1
            continue
        j = i
        while j < len(data) and chr(data[j]) not in " \t\r\n":
            j += 1
        tokens.append(data[i:j].decode("ascii", "replace"))
        i = j
    magic = tokens[0]
    if magic not in ("P2", "P3", "P5", "P6"):
        raise TextureError(f"unsupported PNM type {magic!r} (use P2/P3/P5/P6)")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    _size((w, h))
    if not 1 <= maxval <= 65535:
        raise TextureError(f"bad PNM maxval {maxval}")
    ch = 1 if magic in ("P2", "P5") else 3
    n = w * h * ch
    if magic in ("P2", "P3"):
        vals = [int(v) for v in data[i:].split()[:n]]
        if len(vals) < n:
            raise TextureError("truncated PNM pixel data")
    else:
        i += 1                                 # single whitespace after maxval
        step = 2 if maxval > 255 else 1
        raw = data[i:i + n * step]
        if len(raw) < n * step:
            raise TextureError("truncated PNM pixel data")
        vals = [raw[k] if step == 1 else (raw[k] << 8 | raw[k + 1])
                for k in range(0, n * step, step)]
    if maxval != 255:
        vals = [round(v * 255 / maxval) for v in vals]
    return w, h, ch, bytes(max(0, min(255, v)) for v in vals)


def _decode_bmp(data):
    if len(data) < 54 or data[:2] != b"BM":
        raise TextureError("not a BMP file")
    offset = struct.unpack_from("<I", data, 10)[0]
    header = struct.unpack_from("<I", data, 14)[0]
    if header < 40:
        raise TextureError("old BMP header needs Pillow: pip install Pillow")
    w, h_signed = struct.unpack_from("<ii", data, 18)
    planes, bpp = struct.unpack_from("<HH", data, 26)
    compression = struct.unpack_from("<I", data, 30)[0]
    if planes != 1 or compression != 0 or bpp not in (8, 24, 32):
        raise TextureError(f"unsupported BMP (bpp={bpp}, compression="
                           f"{compression}); convert to PNG or install Pillow")
    top_down, h = h_signed < 0, abs(h_signed)
    _size((w, h))
    palette = []
    if bpp == 8:
        start = 14 + header
        for i in range(256):
            b, g, r = data[start + i * 4:start + i * 4 + 3]
            palette.append((r, g, b))
    ch = 4 if bpp == 32 else 3
    row_bytes = ((w * bpp + 31) // 32) * 4     # rows padded to 4 bytes
    out = bytearray(w * h * ch)
    for row in range(h):
        y = row if top_down else h - 1 - row
        base = offset + row * row_bytes
        for x in range(w):
            i = (y * w + x) * ch
            if bpp == 8:
                out[i:i + 3] = bytes(palette[data[base + x]])
            else:
                p = base + x * (bpp // 8)      # BMP stores BGR(A)
                out[i], out[i + 1], out[i + 2] = data[p + 2], data[p + 1], data[p]
                if ch == 4:
                    out[i + 3] = data[p + 3]
    return w, h, ch, bytes(out)


def _decode_tga(data):
    if len(data) < 18:
        raise TextureError("truncated TGA file")
    id_len, cmap_type, img_type = data[0], data[1], data[2]
    w, h = struct.unpack_from("<HH", data, 12)
    depth, descriptor = data[16], data[17]
    _size((w, h))
    if cmap_type or img_type not in (2, 3, 10, 11) or depth not in (8, 24, 32):
        raise TextureError("unsupported TGA (need uncompressed/RLE truecolour "
                           "or gray); convert to PNG or install Pillow")
    ch = depth // 8
    if ch == 2:
        raise TextureError("16-bit TGA needs Pillow: pip install Pillow")
    p, pixels, total = 18 + id_len, bytearray(), w * h
    while len(pixels) < total * ch:
        if img_type in (10, 11):               # RLE packets
            if p >= len(data):
                raise TextureError("truncated TGA RLE data")
            count, p = (data[p] & 0x7F) + 1, p + 1
            if data[p - 1] & 0x80:
                pixels += data[p:p + ch] * count
                p += ch
            else:
                pixels += data[p:p + count * ch]
                p += count * ch
        else:
            pixels += data[p:p + total * ch]
            p += total * ch
    pixels = pixels[:total * ch]
    if ch >= 3:                                # TGA stores BGR(A) -> RGB(A)
        out = bytearray(pixels)
        out[0::ch], out[2::ch] = pixels[2::ch], pixels[0::ch]
        pixels = out
    if not descriptor & 0x20:                  # origin bottom-left: flip rows
        stride = w * ch
        pixels = b"".join(pixels[y * stride:(y + 1) * stride]
                          for y in reversed(range(h)))
    return w, h, ch, bytes(pixels)


# ------------------------------------------------------------------ procedural
def _procedural(name, w, h, data, channels, color_space, role, wrap, filter,
                tiling, name_override):
    return Texture(w, h, data, channels=channels,
                   color_space=_resolve_space(color_space, role), role=role,
                   sampler=Sampler.make(wrap, filter=filter),
                   uv_transform=_uv_transform(tiling=tiling),
                   name=name_override or name, source=f"procedural:{name}",
                   format="procedural")


def solid(color="#ffffff", size=1, *, channels=3, color_space="auto",
          role="albedo", wrap="repeat", filter="linear", tiling=None, name=""):
    """One flat colour (size 1x1 by default -- the cheapest texture)."""
    w, h = _size(size)
    channels = _channels(channels)
    data = bytes(parse_color(color, channels)) * (w * h)
    return _procedural("solid", w, h, data, channels, color_space, role,
                       wrap, filter, tiling, name)


def checker(size=256, squares=8, color1="#1a1a1a", color2="#f2f2f2", *,
            channels=3, color_space="auto", role="albedo", wrap="repeat",
            filter="nearest", tiling=None, name=""):
    """Checkerboard; squares=int or (across, down). Great UV test pattern."""
    w, h = _size(size)
    channels = _channels(channels)
    sx, sy = (squares, squares) if isinstance(squares, int) else squares
    if int(sx) < 1 or int(sy) < 1:
        raise TextureError(f"squares must be >= 1, got {squares!r}")
    c1, c2 = bytes(parse_color(color1, channels)), bytes(parse_color(color2, channels))
    rows = []
    for parity in (0, 1):                      # two row templates, then repeat
        row = b"".join(c1 if (int(x * sx / w) + parity) % 2 == 0 else c2
                       for x in range(w))
        rows.append(row)
    data = b"".join(rows[int(y * sy / h) % 2] for y in range(h))
    return _procedural("checker", w, h, data, channels, color_space, role,
                       wrap, filter, tiling, name)


def gradient(size=256, color1="#000000", color2="#ffffff", *, stops=None,
             direction="left_to_right", channels=3, color_space="auto",
             role="albedo", wrap="clamp", filter="linear", tiling=None, name=""):
    """Smooth ramp. direction: left_to_right / right_to_left / bottom_to_top /
    top_to_bottom / radial (aliases horizontal/vertical). Or stops=
    [(0.0, '#000'), (0.5, '#f00'), (1.0, '#fff')]."""
    w, h = _size(size)
    channels = _channels(channels)
    direction = {"horizontal": "left_to_right", "vertical": "bottom_to_top"}.get(
        str(direction).lower(), str(direction).lower())
    if direction not in ("left_to_right", "right_to_left", "bottom_to_top",
                         "top_to_bottom", "radial"):
        raise TextureError("direction must be left_to_right, right_to_left, "
                           f"bottom_to_top, top_to_bottom or radial, got {direction!r}")
    if stops is None:
        stops = [(0.0, color1), (1.0, color2)]
    stops = sorted((float(p), parse_color(c, channels)) for p, c in stops)
    if len(stops) < 2 or any(not 0.0 <= p <= 1.0 for p, _ in stops):
        raise TextureError("stops need >= 2 (position 0..1, colour) pairs")

    def ramp(t):
        if t <= stops[0][0]:
            return bytes(stops[0][1])
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if t <= p1:
                f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
                return bytes(round(a + (b - a) * f) for a, b in zip(c0, c1))
        return bytes(stops[-1][1])

    if direction in ("left_to_right", "right_to_left"):
        ts = [(x + 0.5) / w for x in range(w)]
        if direction == "right_to_left":
            ts = [1 - t for t in ts]
        data = b"".join(ramp(t) for t in ts) * h
    elif direction in ("bottom_to_top", "top_to_bottom"):
        rows = []
        for y in range(h):                     # y=0 is top row
            t = 1 - (y + 0.5) / h
            rows.append(ramp(t if direction == "bottom_to_top" else 1 - t) * w)
        data = b"".join(rows)
    else:                                      # radial: centre -> corners
        data = b"".join(
            ramp(min(1.0, math.hypot((x + 0.5) / w - 0.5,
                                     (y + 0.5) / h - 0.5) * 2))
            for y in range(h) for x in range(w))
    return _procedural("gradient", w, h, data, channels, color_space, role,
                       wrap, filter, tiling, name)


def brick(size=(512, 256), rows=8, cols=4, color="#b5654a", mortar="#d8d0c4",
          *, mortar_width=0.08, offset=0.5, variation=0.08, seed=1,
          channels=3, color_space="auto", role="albedo", wrap="repeat",
          filter="linear", tiling=None, name=""):
    """Running-bond brick wall. mortar_width is a fraction of brick height;
    variation (0..1) shades each brick deterministically from seed."""
    w, h = _size(size)
    channels = _channels(channels)
    rows, cols = int(rows), int(cols)
    if rows < 1 or cols < 1:
        raise TextureError(f"rows/cols must be >= 1, got {rows}x{cols}")
    if not 0.0 <= mortar_width < 0.5:
        raise TextureError(f"mortar_width must be 0..<0.5, got {mortar_width}")
    if not 0.0 <= variation <= 1.0:
        raise TextureError(f"variation must be 0..1, got {variation}")
    base, mort = parse_color(color, channels), bytes(parse_color(mortar, channels))
    bh, bw = h / rows, w / cols
    mv = mortar_width * bh                     # mortar half-thickness, px
    mh = mortar_width * bh * (bw / bh) * 0.5
    cache = {}

    def brick_px(r, c):
        key = (r, c % cols)
        if key not in cache:
            f = 1.0 + variation * (2 * _hash01(seed, r, key[1]) - 1)
            cache[key] = bytes(max(0, min(255, round(v * f))) if i < 3 else v
                               for i, v in enumerate(base))
        return cache[key]

    out = bytearray(w * h * channels)
    for y in range(h):
        r = min(rows - 1, int(y / bh))
        row0 = y * w * channels
        if (y % bh) < mv or (y % bh) > bh - mv:
            out[row0:row0 + w * channels] = mort * w
            continue
        shift = (r % 2) * offset * bw
        x = 0
        while x < w:                           # fill one brick/mortar span
            xx = (x + shift) % w
            c = int(xx / bw)
            edge = min(bw - (xx % bw), w - x)  # px to next vertical joint
            joint = (xx % bw) < mh or (xx % bw) > bw - mh
            if joint:                          # span ends where joint ends
                edge = min(edge, max(1, math.ceil(mh - (xx % bw))
                                     if (xx % bw) < mh else
                                     math.ceil(bw - (xx % bw))))
                px = mort
            else:
                edge = min(edge, max(1, math.ceil(bw - mh - (xx % bw))))
                px = brick_px(r, c)
            span = max(1, int(edge))
            out[row0 + x * channels:row0 + (x + span) * channels] = px * span
            x += span
    return _procedural("brick", w, h, bytes(out), channels, color_space, role,
                       wrap, filter, tiling, name)


def noise(size=256, scale=6, *, octaves=4, persistence=0.5, lacunarity=2.0,
          seed=1, color1="#000000", color2="#ffffff", tileable=False,
          channels=3, color_space="auto", role="albedo", wrap="repeat",
          filter="linear", tiling=None, name=""):
    """Deterministic value-noise fBm between color1 and color2.

    scale = noise cells across the texture; tileable=True wraps the lattice
    (scale must then be a whole number) so it tiles seamlessly with
    wrap='repeat'. Same seed => same texture, with or without numpy.
    """
    w, h = _size(size)
    channels = _channels(channels)
    scale, octaves = float(scale), int(octaves)
    if scale <= 0 or not 1 <= octaves <= 10:
        raise TextureError(f"scale must be > 0 and octaves 1..10, "
                           f"got scale={scale}, octaves={octaves}")
    if not 0.0 < persistence <= 1.0 or lacunarity < 1.0:
        raise TextureError("persistence must be 0..1 and lacunarity >= 1")
    if tileable and (scale != int(scale)
                     or abs(scale * h / w - round(scale * h / w)) > 1e-9):
        raise TextureError("tileable noise needs a whole-number scale (and "
                           f"scale*height/width whole), got scale={scale} "
                           f"for {w}x{h}; use a square size")
    c1, c2 = parse_color(color1, channels), parse_color(color2, channels)
    vals = _fbm(w, h, scale, octaves, persistence, lacunarity, int(seed), tileable)
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    gray = bytes(int((v - lo) * 255.0 / span + 0.5) for v in vals)
    out = bytearray(w * h * channels)
    for ch in range(channels):                # 256-entry ramp LUT per channel
        lut = bytes(round(c1[ch] + (c2[ch] - c1[ch]) * i / 255)
                    for i in range(256))
        out[ch::channels] = gray.translate(lut)
    return _procedural("noise", w, h, bytes(out), channels, color_space, role,
                       wrap, filter, tiling, name)


def _hash01(seed, x, y):
    """Deterministic lattice hash -> 0..1 (integer math, platform-stable)."""
    n = (x * 374761393 + y * 668265263 + seed * 974634211) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def _fbm(w, h, scale, octaves, persistence, lacunarity, seed, tileable):
    np = sys.modules.get("numpy")   # importing numpy costs ~0.5s: only pay
    if np is None and w * h >= 512 * 512:   # it for big textures
        try:
            import numpy as np
        except ImportError:
            np = None
    if np is not None:
        return _fbm_numpy(np, w, h, scale, octaves, persistence,
                          lacunarity, seed, tileable)
    vals = [0.0] * (w * h)
    amp, freq, norm = 1.0, scale, 0.0
    for octave in range(octaves):
        period = int(round(freq)) if tileable else None
        # pre-hash the lattice once per octave: the fast path in pure Python
        lat_w = (period if period else int(freq) + 2)
        lat_h = (int(round(freq * h / w)) if period
                 else int(freq * h / w) + 2)
        lattice = [[_hash01(seed + octave * 101, x, y) for x in range(lat_w)]
                   for y in range(lat_h)]
        cols = []                              # (xa, xb, smooth fx) per x
        for x in range(w):
            gx = (x + 0.5) / w * freq
            x0, fx = int(math.floor(gx)), gx - math.floor(gx)
            cols.append(((x0 % lat_w, (x0 + 1) % lat_w) if period else
                         (min(x0, lat_w - 1), min(x0 + 1, lat_w - 1)))
                        + (fx * fx * (3 - 2 * fx),))
        for y in range(h):
            gy = (y + 0.5) / h * freq * h / w
            y0, fy = int(math.floor(gy)), gy - math.floor(gy)
            sy = fy * fy * (3 - 2 * fy)
            row0 = lattice[y0 % lat_h] if period else lattice[min(y0, lat_h - 1)]
            row1 = lattice[(y0 + 1) % lat_h] if period else \
                lattice[min(y0 + 1, lat_h - 1)]
            base = y * w
            for x, (xa, xb, sx) in enumerate(cols):
                top = row0[xa] + (row0[xb] - row0[xa]) * sx
                bot = row1[xa] + (row1[xb] - row1[xa]) * sx
                vals[base + x] += amp * (top + (bot - top) * sy)
        norm += amp
        amp *= persistence
        freq *= lacunarity
        if tileable:
            freq = round(freq)
    return [v / norm for v in vals]


def _fbm_numpy(np, w, h, scale, octaves, persistence, lacunarity, seed, tileable):
    vals = np.zeros((h, w))
    amp, freq, norm = 1.0, scale, 0.0
    xs = (np.arange(w) + 0.5) / w
    ys = (np.arange(h) + 0.5) / h * h / w
    for octave in range(octaves):
        period = int(round(freq)) if tileable else None
        lat_w = period if period else int(freq) + 2
        lat_h = int(round(freq * h / w)) if period else int(freq * h / w) + 2
        lattice = np.array([[_hash01(seed + octave * 101, x, y)
                             for x in range(lat_w)] for y in range(lat_h)])
        gx, gy = xs * freq, ys * freq
        x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - x0, gy - y0
        sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        xa = x0 % lat_w if period else np.minimum(x0, lat_w - 1)
        xb = (x0 + 1) % lat_w if period else np.minimum(x0 + 1, lat_w - 1)
        ya = y0 % lat_h if period else np.minimum(y0, lat_h - 1)
        yb = (y0 + 1) % lat_h if period else np.minimum(y0 + 1, lat_h - 1)
        top = lattice[np.ix_(ya, xa)] * (1 - sx) + lattice[np.ix_(ya, xb)] * sx
        bot = lattice[np.ix_(yb, xa)] * (1 - sx) + lattice[np.ix_(yb, xb)] * sx
        vals += amp * (top * (1 - sy[:, None]) + bot * sy[:, None])
        norm += amp
        amp *= persistence
        freq = round(freq * lacunarity) if tileable else freq * lacunarity
    return (vals / norm).ravel().tolist()




def voronoi(size=256, cells=6, *, seed=1, color1="#20242c", color2="#e8e2d4",
            edge_color=None, channels=3, color_space="auto", role="albedo",
            wrap="repeat", filter="linear", tiling=None, name=""):
    """Voronoi cells (F1 distance ramp); tileable by wrapping cell points.

    color1 at cell centres -> color2 at borders; edge_color, if given,
    paints the thin F2-F1 border lines instead of the ramp there.
    """
    w, h = _size(size)
    channels = _channels(channels)
    cells = int(cells)
    if cells < 1:
        raise TextureError(f"cells must be >= 1, got {cells}")
    pts = [((cx + _hash01(seed, cx, cy)) / cells,
            (cy + _hash01(seed + 77, cx, cy)) / cells)
           for cy in range(cells) for cx in range(cells)]
    c1, c2 = parse_color(color1, channels), parse_color(color2, channels)
    ce = parse_color(edge_color, channels) if edge_color else None
    out = bytearray(w * h * channels)
    for y in range(h):
        v = (y + 0.5) / h
        for x in range(w):
            u = (x + 0.5) / w
            d1 = d2 = 9.0
            for px, py in pts:
                du = abs(u - px); du = min(du, 1.0 - du)
                dv = abs(v - py); dv = min(dv, 1.0 - dv)
                d = du * du + dv * dv
                if d < d1:
                    d1, d2 = d, d1
                elif d < d2:
                    d2 = d
            i = (y * w + x) * channels
            if ce is not None and math.sqrt(d2) - math.sqrt(d1) < 0.012:
                out[i:i + channels] = bytes(ce)
            else:
                t = min(1.0, math.sqrt(d1) * cells * 1.6)
                out[i:i + channels] = bytes(
                    round(a + (b - a) * t) for a, b in zip(c1, c2))
    return _procedural("voronoi", w, h, bytes(out), channels, color_space,
                       role, wrap, filter, tiling, name)


def wave(size=256, bands=6, *, distortion=0.35, seed=1,
         color1="#123a5c", color2="#bfe3f2", channels=3,
         color_space="auto", role="albedo", wrap="repeat",
         filter="linear", tiling=None, name=""):
    """Sine wave bands warped by tileable noise (Blender Wave-ish)."""
    w, h = _size(size)
    channels = _channels(channels)
    if float(bands) <= 0:
        raise TextureError(f"bands must be > 0, got {bands}")
    warp = _fbm(w, h, 4, 3, 0.5, 2.0, int(seed), True) if distortion else None
    c1, c2 = parse_color(color1, channels), parse_color(color2, channels)
    out = bytearray(w * h * channels)
    for y in range(h):
        for x in range(w):
            u = (x + 0.5) / w
            if warp is not None:
                u += distortion * (warp[y * w + x] - 0.5) / max(1.0, bands)
            t = 0.5 + 0.5 * math.sin(u * float(bands) * math.tau)
            i = (y * w + x) * channels
            out[i:i + channels] = bytes(
                round(a + (b - a) * t) for a, b in zip(c1, c2))
    return _procedural("wave", w, h, bytes(out), channels, color_space,
                       role, wrap, filter, tiling, name)


MUSGRAVE_TYPES = ("fbm", "multifractal", "hybrid_multifractal",
                  "ridged_multifractal", "hetero_terrain")


def musgrave(size=256, scale=5.0, *, detail=2.0, dimension=1.2,
             lacunarity=2.0, offset=0.0, gain=1.0, musgrave_type="fbm",
             seed=1, color1="#000000", color2="#ffffff", channels=3,
             color_space="auto", role="albedo", wrap="repeat",
             filter="linear", tiling=None, name=""):
    """Blender Musgrave fractal texture (all five fractal types).

    ``detail`` is Blender-style fractional octaves, ``dimension`` sets the
    per-octave amplitude falloff (amp = lacunarity**(-dimension*i)),
    ``offset``/``gain`` shape the multifractal/ridged/hetero variants.
    Deterministic per seed; value-noise octaves, normalised to the
    color1->color2 ramp. Aliases: type names accept spaces/hyphens and
    ``ridged`` / ``hetero`` / ``hybrid``.
    """
    w, h = _size(size)
    channels = _channels(channels)
    kind = str(musgrave_type).strip().lower().replace("-", "_").replace(" ", "_")
    kind = {"ridged": "ridged_multifractal", "hetero": "hetero_terrain",
            "hybrid": "hybrid_multifractal"}.get(kind, kind)
    if kind not in MUSGRAVE_TYPES:
        raise TextureError(f"musgrave_type must be one of {MUSGRAVE_TYPES}, "
                           f"got {musgrave_type!r}")
    scale, detail = float(scale), float(detail)
    dimension, lacunarity = float(dimension), float(lacunarity)
    offset, gain = float(offset), float(gain)
    if scale <= 0 or not 0.0 <= detail <= 15.0:
        raise TextureError(f"scale must be > 0 and detail 0..15, "
                           f"got scale={scale}, detail={detail}")
    if lacunarity < 1.0 or not math.isfinite(dimension + offset + gain):
        raise TextureError("lacunarity must be >= 1 and dimension/offset/"
                           "gain finite")
    octaves = int(math.ceil(detail)) + 1
    fields = []
    for i in range(octaves):
        frac = 1.0 if i <= detail else max(0.0, detail - (i - 1))
        if frac <= 0:
            break
        raw = _fbm(w, h, scale * lacunarity ** i, 1, 0.5, 2.0,
                   int(seed) + i * 101, False)
        amp = lacunarity ** (-dimension * i) * frac
        fields.append((amp, [2.0 * v - 1.0 for v in raw]))
    vals = [0.0] * (w * h)
    for px in range(w * h):
        if kind == "fbm":
            v = sum(amp * f[px] for amp, f in fields)
        elif kind == "multifractal":
            v = 1.0
            for amp, f in fields:
                v *= offset + amp * f[px] + 1.0
            v -= 1.0
        elif kind == "hybrid_multifractal":
            v = offset + fields[0][1][px]
            weight = gain * v
            for amp, f in fields[1:]:
                weight = min(1.0, max(0.0, weight))
                v += weight * amp * (offset + f[px])
                weight *= gain * (offset + f[px])
        elif kind == "ridged_multifractal":
            v, weight = 0.0, 1.0
            for amp, f in fields:
                signal = (offset + 1.0 - abs(f[px])) ** 2
                v += signal * amp * weight
                weight = min(1.0, max(0.0, signal * gain))
        else:  # hetero_terrain
            v = offset + fields[0][1][px]
            for amp, f in fields[1:]:
                v += amp * f[px] * v
        vals[px] = v
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    gray = bytes(int((v - lo) * 255.0 / span + 0.5) for v in vals)
    c1, c2 = parse_color(color1, channels), parse_color(color2, channels)
    out = bytearray(w * h * channels)
    for ch in range(channels):
        lut = bytes(round(c1[ch] + (c2[ch] - c1[ch]) * i / 255)
                    for i in range(256))
        out[ch::channels] = gray.translate(lut)
    return _procedural("musgrave", w, h, bytes(out), channels, color_space,
                       role, wrap, filter, tiling, name)


def magic(size=256, scale=5.0, *, depth=2, distortion=1.0, seed=1,
          channels=3, color_space="auto", role="albedo", wrap="repeat",
          filter="linear", tiling=None, name=""):
    """Blender Magic texture: layered sine/cosine colour interference.

    ``depth`` (0..10) adds interference layers, ``distortion`` feeds each
    layer's colour back into the next layer's phase. Deterministic;
    integer ``scale`` tiles seamlessly under wrap='repeat'.
    """
    w, h = _size(size)
    channels = _channels(channels)
    depth, scale, distortion = int(depth), float(scale), float(distortion)
    if not 0 <= depth <= 10 or scale <= 0 or not math.isfinite(distortion):
        raise TextureError(f"depth must be 0..10 and scale > 0, "
                           f"got depth={depth}, scale={scale}")
    phase = _hash01(int(seed), 7, 13) * math.tau
    out = bytearray(w * h * channels)
    for y in range(h):
        v = (y + 0.5) / h * scale * math.tau
        for x in range(w):
            u = (x + 0.5) / w * scale * math.tau
            r = math.sin((u + v) * 0.5 + phase)
            g = math.cos((u - v) * 0.5 - phase)
            b = math.sin((u * 0.3 - v * 0.7) + phase)
            for layer in range(depth):
                d = distortion * (layer + 1)
                r, g, b = (math.sin(u + d * g + phase),
                           math.cos(v + d * b - phase),
                           math.sin((u + v) * 0.5 + d * r))
            rgb = tuple(round((c * 0.5 + 0.5) * 255) for c in (r, g, b))
            i = (y * w + x) * channels
            if channels == 1:
                out[i] = round(0.2126 * rgb[0] + 0.7152 * rgb[1]
                               + 0.0722 * rgb[2])
            elif channels == 4:
                out[i:i + 4] = bytes(rgb + (255,))
            else:
                out[i:i + 3] = bytes(rgb)
    return _procedural("magic", w, h, bytes(out), channels, color_space,
                       role, wrap, filter, tiling, name)


def height_to_normal(tex, strength=2.0):
    """Height/grey texture -> tangent-space normal map (non-color, +Y up).

    Sobel gradient of luminance; result rgb = normal*0.5+0.5, wrap repeat
    so tileable heights stay tileable.
    """
    if not isinstance(tex, Texture):
        raise TextureError("height_to_normal needs a Texture")
    w, h, ch = tex.width, tex.height, tex.channels
    def lum(x, y):
        i = ((y % h) * w + (x % w)) * ch
        if ch == 1:
            return tex.data[i] / 255.0
        return (0.2126 * tex.data[i] + 0.7152 * tex.data[i + 1]
                + 0.0722 * tex.data[i + 2]) / 255.0
    out = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            dx = (lum(x + 1, y - 1) + 2 * lum(x + 1, y) + lum(x + 1, y + 1)
                  - lum(x - 1, y - 1) - 2 * lum(x - 1, y) - lum(x - 1, y + 1))
            dy = (lum(x - 1, y - 1) + 2 * lum(x, y - 1) + lum(x + 1, y - 1)
                  - lum(x - 1, y + 1) - 2 * lum(x, y + 1) - lum(x + 1, y + 1))
            # row 0 is top; v-up tangent means +dy (down rows) flips sign
            nx, ny, nz = -dx * strength, dy * strength, 1.0
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            i = (y * w + x) * 3
            out[i] = round((nx * inv * 0.5 + 0.5) * 255)
            out[i + 1] = round((ny * inv * 0.5 + 0.5) * 255)
            out[i + 2] = round((nz * inv * 0.5 + 0.5) * 255)
    return Texture(w, h, bytes(out), channels=3, color_space="non-color",
                   role="normal", sampler=Sampler.make("repeat"),
                   name=(tex.name or "height") + "_normal",
                   source="height_to_normal", format="procedural")


# ------------------------------------------------------- environment / HDRI
def _dir_to_uv(d):
    """Unit direction (Z-up) -> equirect UV. u: atan2(y,x), v: 1 at zenith."""
    x, y, z = d
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    z = max(-1.0, min(1.0, z / n))
    return (0.5 + math.atan2(y, x) / math.tau,
            0.5 + math.asin(z) / math.pi)


def _uv_to_dir(u, v):
    phi = (u - 0.5) * math.tau
    lat = (v - 0.5) * math.pi
    c = math.cos(lat)
    return (c * math.cos(phi), c * math.sin(phi), math.sin(lat))


class EnvironmentTexture:
    """Float equirect environment (HDRI): radiance by direction.

    Row 0 = zenith. Values are linear radiance, HDR (>1) allowed.
    sample_direction() for background/reflection; sample_importance(rng)
    draws directions proportional to luminance*sin(theta) and returns
    (direction, pdf_per_steradian, radiance) for next-event estimation.
    """

    def __init__(self, width, height, pixels, name="", source=""):
        w, h = _size((width, height))
        px = [tuple(float(c) for c in p[:3]) for p in pixels]
        if len(px) != w * h:
            raise TextureError(f"environment needs {w*h} pixels, got {len(px)}")
        if any(c < 0 or not math.isfinite(c) for p in px for c in p):
            raise TextureError("environment radiance must be finite and >= 0")
        self.width, self.height, self.pixels = w, h, px
        self.name, self.source = name, source
        self._cdf = None
        self._total = 0.0

    def __repr__(self):
        return f"EnvironmentTexture({self.width}x{self.height} name={self.name!r})"

    @property
    def max_radiance(self):
        return max(max(p) for p in self.pixels)

    def sample_uv(self, u, v):
        """Bilinear radiance at equirect UV (u wraps, v clamps)."""
        x = (u % 1.0) * self.width - 0.5
        y = (1.0 - max(0.0, min(1.0, v))) * self.height - 0.5
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        out = [0.0, 0.0, 0.0]
        for dy in (0, 1):
            yy = min(self.height - 1, max(0, y0 + dy))
            wy = fy if dy else 1.0 - fy
            for dx in (0, 1):
                xx = (x0 + dx) % self.width
                wgt = wy * (fx if dx else 1.0 - fx)
                p = self.pixels[yy * self.width + xx]
                for c in range(3):
                    out[c] += p[c] * wgt
        return tuple(out)

    def sample_direction(self, direction, rotation_deg=0.0):
        d = direction
        if rotation_deg:
            r = math.radians(-float(rotation_deg))
            c, s = math.cos(r), math.sin(r)
            d = (d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2])
        u, v = _dir_to_uv(d)
        return self.sample_uv(u, v)

    def _build_cdf(self):
        if self._cdf is not None:
            return
        cdf, total = [], 0.0
        for y in range(self.height):
            theta = (y + 0.5) / self.height * math.pi   # from zenith
            sin_t = math.sin(theta)
            for x in range(self.width):
                p = self.pixels[y * self.width + x]
                lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
                total += lum * sin_t
                cdf.append(total)
        self._cdf, self._total = cdf, total

    def _pixel_pdf(self, x, y):
        """pdf per steradian of landing in pixel (x, y) under importance."""
        self._build_cdf()
        if self._total <= 0:
            return 1.0 / (4.0 * math.pi)
        p = self.pixels[y * self.width + x]
        lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
        theta = (y + 0.5) / self.height * math.pi
        weight = lum * math.sin(theta)
        omega = math.sin(theta) * (math.pi / self.height) * (math.tau / self.width)
        if omega <= 0:
            return 0.0
        return (weight / self._total) / omega

    def pdf_direction(self, direction, rotation_deg=0.0):
        d = direction
        if rotation_deg:
            r = math.radians(-float(rotation_deg))
            c, s = math.cos(r), math.sin(r)
            d = (d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2])
        u, v = _dir_to_uv(d)
        x = min(self.width - 1, int((u % 1.0) * self.width))
        y = min(self.height - 1, int((1.0 - max(0.0, min(1.0, v))) * self.height))
        return self._pixel_pdf(x, y)

    def sample_importance(self, rng, rotation_deg=0.0):
        """(direction, pdf, radiance): bright areas drawn more often."""
        self._build_cdf()
        if self._total <= 0:
            # black env: uniform sphere, zero radiance, valid pdf
            z = rng.uniform(-1.0, 1.0)
            phi = rng.uniform(0.0, math.tau)
            r = math.sqrt(max(0.0, 1.0 - z * z))
            return ((r * math.cos(phi), r * math.sin(phi), z),
                    1.0 / (4.0 * math.pi), (0.0, 0.0, 0.0))
        target = rng.random() * self._total
        lo = min(bisect.bisect_left(self._cdf, target),
                 len(self._cdf) - 1)
        x, y = lo % self.width, lo // self.width
        u = (x + rng.random()) / self.width
        v = 1.0 - (y + rng.random()) / self.height
        direction = _uv_to_dir(u, v)
        if rotation_deg:
            r = math.radians(float(rotation_deg))
            c, s = math.cos(r), math.sin(r)
            direction = (direction[0] * c - direction[1] * s,
                         direction[0] * s + direction[1] * c, direction[2])
        return direction, self._pixel_pdf(x, y), self.pixels[lo]

    @classmethod
    def from_texture(cls, tex, strength=1.0, name=""):
        """LDR equirect Texture -> environment (sRGB decoded to linear)."""
        px = []
        for y in range(tex.height):
            for x in range(tex.width):
                i = (y * tex.width + x) * tex.channels
                rgb = tuple(tex.data[i + c] / 255.0 for c in range(min(3, tex.channels)))
                if len(rgb) == 1:
                    rgb = rgb * 3
                if tex.color_space == "srgb":
                    rgb = srgb_to_linear(rgb)
                px.append(tuple(c * strength for c in rgb))
        return cls(tex.width, tex.height, px,
                   name=name or tex.name, source=tex.source)

    @classmethod
    def from_sky(cls, horizon=(0.75, 0.82, 0.85), zenith=(0.20, 0.42, 0.68),
                 ground=(0.35, 0.33, 0.30), strength=1.0, tint=(1.0, 1.0, 1.0),
                 sun_direction=None, sun_colour=(1.0, 0.95, 0.85),
                 sun_power=8.0, sun_angle_deg=4.0, size=(128, 64),
                 name="sky"):
        """Procedural sky env: zenith/horizon/ground gradient + sun disc."""
        w, h = _size(size)
        px = []
        sun = None
        if sun_direction is not None:
            n = math.sqrt(sum(c * c for c in sun_direction)) or 1.0
            sun = tuple(c / n for c in sun_direction)
        cos_disc = math.cos(math.radians(sun_angle_deg))
        for y in range(h):
            v = 1.0 - (y + 0.5) / h
            lat = (v - 0.5) * math.pi
            t = min(1.0, max(0.0, 0.5 + 0.5 * math.sin(lat))) ** 0.7
            if math.sin(lat) >= 0:
                base = tuple(horizon[c] + (zenith[c] - horizon[c]) * t
                             for c in range(3))
            else:
                base = tuple(ground[c] + (horizon[c] - ground[c]) * t
                             for c in range(3))
            for x in range(w):
                rgb = [base[c] * tint[c] * strength for c in range(3)]
                if sun is not None:
                    d = _uv_to_dir((x + 0.5) / w, v)
                    cosang = sum(d[c] * sun[c] for c in range(3))
                    if cosang > cos_disc:
                        f = ((cosang - cos_disc) / (1.0 - cos_disc)) ** 2
                        for c in range(3):
                            rgb[c] += sun_colour[c] * sun_power * f * strength
                px.append(tuple(rgb))
        return cls(w, h, px, name=name, source="procedural:sky")

    def save_hdr(self, path):
        """Write Radiance .hdr (RGBE, RLE scanlines). Returns path."""
        w, h = self.width, self.height
        out = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        out += f"-Y {h} +X {w}\n".encode()
        for y in range(h):
            scan = [self.pixels[y * w + x] for x in range(w)]
            rgbe = []
            for r, g, b in scan:
                m = max(r, g, b)
                if m < 1e-32:
                    rgbe.append((0, 0, 0, 0))
                else:
                    mant, exp = math.frexp(m)
                    scale = mant * 256.0 / m
                    rgbe.append((min(255, int(r * scale)),
                                 min(255, int(g * scale)),
                                 min(255, int(b * scale)), exp + 128))
            if 8 <= w <= 32767:
                out += bytes((2, 2, w >> 8, w & 255))
                for ch in range(4):
                    vals = bytes(p[ch] for p in rgbe)
                    i = 0
                    while i < w:      # literal runs of <=128 (valid RLE)
                        n = min(128, w - i)
                        out.append(n)
                        out += vals[i:i + n]
                        i += n
            else:
                for p in rgbe:
                    out += bytes(p)
        with open(path, "wb") as fh:
            fh.write(bytes(out))
        return str(path)


def _decode_hdr(data):
    """Radiance .hdr bytes -> EnvironmentTexture (flat + RLE scanlines)."""
    pos = 0
    header = {}
    while True:
        nl = data.find(b"\n", pos)
        if nl < 0:
            raise TextureError("bad .hdr: header never ends")
        line = data[pos:nl].decode("ascii", "replace").strip()
        pos = nl + 1
        if not line:
            break
        if "=" in line:
            k, v = line.split("=", 1)
            header[k.strip().upper()] = v.strip()
    if header.get("FORMAT", "32-bit_rle_rgbe") != "32-bit_rle_rgbe":
        raise TextureError(f"unsupported .hdr FORMAT {header.get('FORMAT')!r}")
    nl = data.find(b"\n", pos)
    res = data[pos:nl].decode("ascii", "replace").split()
    pos = nl + 1
    if len(res) != 4 or res[0] != "-Y" or res[2] != "+X":
        raise TextureError(f"only '-Y <h> +X <w>' .hdr supported, got {res!r}")
    h, w = int(res[1]), int(res[3])
    _size((w, h))
    pixels = []
    for _y in range(h):
        if pos + 4 <= len(data) and data[pos] == 2 and data[pos + 1] == 2 \
                and not data[pos + 2] & 0x80:
            scan_w = (data[pos + 2] << 8) | data[pos + 3]
            pos += 4
            if scan_w != w:
                raise TextureError("bad .hdr scanline width")
            channels = []
            for _ch in range(4):
                vals = bytearray()
                while len(vals) < w:
                    count = data[pos]; pos += 1
                    if count > 128:
                        vals += bytes((data[pos],)) * (count - 128)
                        pos += 1
                    else:
                        vals += data[pos:pos + count]
                        pos += count
                channels.append(vals[:w])
            rgbe = list(zip(*channels))
        else:
            rgbe = [tuple(data[pos + i * 4:pos + i * 4 + 4]) for i in range(w)]
            pos += w * 4
        for r, g, b, e in rgbe:
            if e == 0:
                pixels.append((0.0, 0.0, 0.0))
            else:
                f = math.ldexp(1.0, e - 136)   # (v+0.5)/256 * 2^(e-128)
                pixels.append(((r + 0.5) * f, (g + 0.5) * f, (b + 0.5) * f))
    return EnvironmentTexture(w, h, pixels, source="hdr")


def load_environment(path, strength=1.0):
    """Load an equirect environment: .hdr (Radiance RGBE, HDR values) or
    any LDR image load_texture supports (.png/.jpg/...), sRGB-decoded.
    .exr is NOT supported yet -- raises with the fix, never faked."""
    p = str(path)
    low = p.lower()
    if low.endswith(".exr"):
        raise TextureError("EXR environment not supported yet; convert to "
                           ".hdr (Radiance) or .png equirect and retry")
    if low.endswith(".hdr"):
        with open(p, "rb") as fh:
            env = _decode_hdr(fh.read())
        env.name = p.rsplit("/", 1)[-1]
        env.source = p
    else:
        env = EnvironmentTexture.from_texture(load_texture(p, role="albedo"),
                                              name=p.rsplit("/", 1)[-1])
        env.source = p
    if strength != 1.0:
        env = EnvironmentTexture(env.width, env.height,
                                 [tuple(c * strength for c in px)
                                  for px in env.pixels],
                                 name=env.name, source=env.source)
    return env


def procedural_environment(kind="studio", size=(256, 128), strength=1.0):
    """Built-in HDRI-ish envs with real HDR range (no file needed).

    'studio': soft grey room, one big bright softbox (12x), warm/cool
    side panels -- reflections + directional env light are obvious.
    'sunset': orange horizon, blue zenith, bright sun disc (25x).
    'sky': plain gradient + sun disc via from_sky.
    """
    w, h = _size(size)
    kind = str(kind).strip().lower()
    if kind == "sky":
        return EnvironmentTexture.from_sky(size=(w, h), strength=strength,
                                           sun_direction=(-0.4, -0.3, 1.0))
    if kind not in ("studio", "sunset"):
        raise TextureError(f"environment kind must be studio/sunset/sky, got {kind!r}")
    px = []
    for y in range(h):
        v = 1.0 - (y + 0.5) / h
        lat = (v - 0.5) * math.pi
        for x in range(w):
            u = (x + 0.5) / w
            d = _uv_to_dir(u, v)
            if kind == "studio":
                base = 0.32 + 0.25 * max(0.0, d[2])       # ceiling brighter
                rgb = [base, base, base * 1.04]
                # softbox: bright rectangle upper-left-front
                if 0.58 < u < 0.78 and 0.62 < v < 0.92:
                    rgb = [c + 11.0 for c in rgb]
                if 0.05 < u < 0.20 and 0.35 < v < 0.75:   # warm panel
                    rgb[0] += 2.2; rgb[1] += 0.9; rgb[2] += 0.25
                if 0.85 < u < 0.97 and 0.35 < v < 0.75:   # cool panel
                    rgb[0] += 0.25; rgb[1] += 0.8; rgb[2] += 2.0
                if d[2] < -0.25:
                    rgb = [c * 0.35 for c in rgb]          # dark floor
            else:  # sunset
                t = min(1.0, max(0.0, 0.5 + 0.5 * math.sin(lat)))
                rgb = [0.95 + (0.16 - 0.95) * t ** 0.6,
                       0.45 + (0.28 - 0.45) * t ** 0.6,
                       0.22 + (0.55 - 0.22) * t ** 0.6]
                sun = _uv_to_dir(0.68, 0.56)
                cosang = sum(d[c] * sun[c] for c in range(3))
                if cosang > math.cos(math.radians(5.0)):
                    f = ((cosang - math.cos(math.radians(5.0)))
                         / (1 - math.cos(math.radians(5.0)))) ** 2
                    rgb = [rgb[0] + 24.0 * f, rgb[1] + 13.0 * f,
                           rgb[2] + 5.0 * f]
                if d[2] < 0:
                    rgb = [c * 0.3 for c in rgb]
            px.append(tuple(c * strength for c in rgb))
    return EnvironmentTexture(w, h, px, name=kind,
                              source=f"procedural:{kind}")


_GENERATORS = {"checker": checker, "gradient": gradient, "noise": noise,
               "brick": brick, "solid": solid, "voronoi": voronoi,
               "wave": wave, "musgrave": musgrave, "magic": magic}


def procedural(kind, **kw):
    """procedural('checker', squares=8) -- dispatch by name."""
    key = str(kind).strip().lower()
    if key not in _GENERATORS:
        raise TextureError(f"procedural kind must be one of "
                           f"{sorted(_GENERATORS)}, got {kind!r}")
    return _GENERATORS[key](**kw)


checker_texture, gradient_texture = checker, gradient
noise_texture, brick_texture = noise, brick
musgrave_texture, magic_texture = musgrave, magic
