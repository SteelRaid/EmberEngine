"""Easy lights for Ashen: sun / point / spot / area, Kelvin, HDRI world, rigs.

    from lights import light_rig, sun, point, kelvin_to_hex

    rig = light_rig("three_point", target=(0, 0, 1), scale=4)
    report = rig.apply_to_scene(scene)      # maps onto the real Ashen Core
    print(rig.describe(), kelvin_to_hex(3200))

    lamp = point(at=(2, -1, 3), power=40, kelvin=2700)
    lamp.irradiance_at((0, 0, 1), normal=(0, 0, 1))   # -> linear RGB tuple

Conventions: metres, Z-up (same as Ashen Core). A sun's ``direction`` points
*toward* the sun (Core's convention); spot/area ``direction`` is where the
light *shines*. ``power`` is in Ashen-ish units (sun ~2, point/spot/area are
tens, falling off with distance) -- not physical watts. Colours resolve to
linear RGB, the space Core's ``Sun.color`` uses; hex/Kelvin inputs are treated
as sRGB and converted.

Rendering: stock Ashen Core renders exactly one ``Sun``; the full rig
(sun+point+spot+area, max 16) renders for real via ``multilight.py``:
``install_multilight(renderer, rig)`` then ``renderer.render(...)``.
Add ``shadows=True`` for point/spot/area shadows via the shadow atlas
in ``shadow_atlas.py`` (sun keeps the stock map; area lights shade via
LTC in ``area_ltc.py`` and cast PCSS soft shadows).
``apply_to_scene`` alone still installs only the strongest sun + world
approximation and reports the rest. ``irradiance_at`` is exact enough
maths to plan exposure/placement.
Stdlib only, no numpy, nothing renders here.
"""
from __future__ import annotations

import difflib
import json
import math
from dataclasses import dataclass, field, replace

__all__ = [
    "SunLight", "PointLight", "SpotLight", "AreaLight", "Light",
    "ShadowParams", "WorldSpec", "HDRIWorld", "LightRig",
    "sun", "point", "spot", "area", "make_light", "light_from_dict",
    "light_rig", "three_point_rig", "RIGS", "WORLD_PRESETS",
    "kelvin_to_rgb", "kelvin_to_linear_rgb", "kelvin_to_hex", "KELVIN_PRESETS",
    "range_cutoff_factor", "world_preset",
    "resolve_color", "cheat_sheet", "contact_shadow_factor",
    "IESProfile", "GoboPattern", "NishitaSky", "LightAnimation",
    "ev100", "exposure_multiplier", "luminance", "AREA_SHAPES",
]

Vec = tuple  # (x, y, z) floats, Z-up, metres


# ------------------------------------------------------------------ helpers
def _vec(value, name):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {value!r}. "
                         f"Example: {name}=(0, 0, 3).") from None
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return (x, y, z)


def _num(value, name, lo=None, hi=None, example=""):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}. {example}") from None
    if not math.isfinite(value) or (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ValueError(f"{name} must be finite"
                         + (f" and >= {lo}" if lo is not None else "")
                         + (f" and <= {hi}" if hi is not None else "")
                         + f", got {value!r}. {example}")
    return value


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length, got {a!r}. "
                         "Fix: give a real direction, e.g. direction=(-1, -0.4, 0.7).")
    return (a[0] / n, a[1] / n, a[2] / n)


def _suggest(word, options):
    close = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.5)
    return f" Did you mean '{close[0]}'?" if close else ""


def _smoothstep(edge0, edge1, x):
    if edge0 == edge1:
        return 1.0 if x >= edge1 else 0.0
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------- colour
KELVIN_PRESETS = {
    "candle": 1900, "warm_home": 2700, "tungsten": 3200, "halogen": 3400,
    "morning": 4300, "daylight": 5600, "noon": 6500, "overcast": 7000,
    "shade": 7500, "blue_sky": 10000,
}


def kelvin_to_rgb(kelvin):
    """Colour temperature -> sRGB (r, g, b) in 0..1 (Tanner Helland fit)."""
    if isinstance(kelvin, str):
        key = kelvin.strip().lower()
        if key not in KELVIN_PRESETS:
            raise ValueError(f"Unknown Kelvin preset '{kelvin}'.{_suggest(key, KELVIN_PRESETS)} "
                             f"Valid: {', '.join(sorted(KELVIN_PRESETS))}, or a number 1000..20000.")
        kelvin = KELVIN_PRESETS[key]
    k = _num(kelvin, "kelvin", 1000, 20000,
             "Typical: 1900 candle, 2700 warm home, 3200 tungsten, 5600 daylight, 6500 noon.")
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(t) - 161.1195681661) if t <= 66 \
        else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    return tuple(min(255.0, max(0.0, v)) / 255.0 for v in (r, g, b))


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c):
    c = max(0.0, c)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def kelvin_to_linear_rgb(kelvin):
    """Colour temperature -> linear RGB (Core ``Sun.color`` space)."""
    return tuple(_srgb_to_linear(c) for c in kelvin_to_rgb(kelvin))


def kelvin_to_hex(kelvin):
    """Colour temperature -> '#rrggbb' (sRGB)."""
    return "#" + "".join(f"{round(c * 255):02x}" for c in kelvin_to_rgb(kelvin))


_NAMED = {"white": (1, 1, 1), "warm": None, "cool": None, "red": (1, .1, .05),
          "orange": (1, .45, .1), "amber": (1, .65, .2), "green": (.2, 1, .35),
          "teal": (.1, .8, .75), "blue": (.2, .45, 1), "purple": (.6, .3, 1),
          "pink": (1, .45, .65)}


def resolve_color(color=None, kelvin=None):
    """color (name / '#rrggbb' / linear (r,g,b)) or kelvin -> linear RGB.

    ``color`` wins if both are given. Neither -> white (1, 1, 1).
    """
    if color is None:
        return kelvin_to_linear_rgb(kelvin) if kelvin is not None else (1.0, 1.0, 1.0)
    if isinstance(color, str):
        key = color.strip().lower()
        if key in KELVIN_PRESETS:
            return kelvin_to_linear_rgb(key)
        if key == "warm":
            return kelvin_to_linear_rgb(2700)
        if key == "cool":
            return kelvin_to_linear_rgb(7500)
        if key in _NAMED:
            return tuple(float(v) for v in _NAMED[key])
        hexpart = key.removeprefix("#")
        if len(hexpart) == 6 and all(c in "0123456789abcdef" for c in hexpart):
            return tuple(_srgb_to_linear(int(hexpart[i:i + 2], 16) / 255) for i in (0, 2, 4))
        raise ValueError(f"Unknown light color '{color}'.{_suggest(key, list(_NAMED) + list(KELVIN_PRESETS))} "
                         "Use a name ('warm', 'amber', 'daylight'), '#rrggbb', "
                         "a linear (r, g, b) tuple, or kelvin=3200.")
    rgb = _vec(color, "color")
    if any(v < 0 for v in rgb):
        raise ValueError(f"color channels must be >= 0, got {color!r}. Example: color=(1, 0.8, 0.6).")
    return rgb



# ------------------------------------------------- IES profiles + gobos
@dataclass(frozen=True)
class IESProfile:
    """Photometric candela distribution (Blender IES texture node).

    ``candela[v][h]`` for vertical angles (deg from light axis/nadir)
    and horizontal angles (deg around axis). ``intensity_at`` bilinearly
    interpolates and wraps horizontally; ``factor_at`` normalises by the
    peak so it multiplies a light's power without changing its peak.
    Parse real LM-63 files with ``from_text``/``from_file``.
    """
    vertical_deg: tuple = (0.0, 45.0, 90.0, 180.0)
    horizontal_deg: tuple = (0.0,)
    candela: tuple = ((1.0,), (0.7,), (0.25,), (0.0,))
    lumens: float = -1.0
    multiplier: float = 1.0

    def __post_init__(self):
        v=tuple(float(x) for x in self.vertical_deg); h=tuple(float(x) for x in self.horizontal_deg)
        c=tuple(tuple(float(x) for x in row) for row in self.candela)
        if len(v)<2 or any(v[i]>=v[i+1] for i in range(len(v)-1)) or v[0]<0 or v[-1]>180:
            raise ValueError(f"IES vertical angles must increase within 0..180, got {v!r}.")
        if not h or len(c)!=len(v) or any(len(r)!=len(h) for r in c):
            raise ValueError("IES candela must be a [vertical][horizontal] grid matching the angles.")
        if any(x<0 or not math.isfinite(x) for r in c for x in r):
            raise ValueError("IES candela values must be finite and >= 0.")
        for n,val in (("vertical_deg",v),("horizontal_deg",h),("candela",c)):
            object.__setattr__(self,n,val)
        object.__setattr__(self,"multiplier",_num(self.multiplier,"IES multiplier",0))

    @property
    def peak(self): return max(max(r) for r in self.candela)*self.multiplier

    def intensity_at(self, vertical_deg, horizontal_deg=0.0):
        v=min(max(float(vertical_deg),self.vertical_deg[0]),self.vertical_deg[-1])
        i=max(0,min(len(self.vertical_deg)-2,
            next((k for k in range(len(self.vertical_deg)-1) if v<=self.vertical_deg[k+1]),len(self.vertical_deg)-2)))
        fv=(v-self.vertical_deg[i])/max(self.vertical_deg[i+1]-self.vertical_deg[i],1e-9)
        h=self.horizontal_deg
        if len(h)==1:
            return (self.candela[i][0]*(1-fv)+self.candela[i+1][0]*fv)*self.multiplier
        span=h[-1]-h[0]
        x=h[0]+((float(horizontal_deg)-h[0])%span if span>=360 else min(max(float(horizontal_deg),h[0]),h[-1])-h[0])
        j=max(0,min(len(h)-2,next((k for k in range(len(h)-1) if x<=h[k+1]),len(h)-2)))
        fh=(x-h[j])/max(h[j+1]-h[j],1e-9)
        top=self.candela[i][j]*(1-fh)+self.candela[i][j+1]*fh
        bot=self.candela[i+1][j]*(1-fh)+self.candela[i+1][j+1]*fh
        return (top*(1-fv)+bot*fv)*self.multiplier

    def factor_at(self, vertical_deg, horizontal_deg=0.0):
        return self.intensity_at(vertical_deg,horizontal_deg)/self.peak if self.peak>0 else 0.0

    def total_lumens(self, steps=180):
        """Integrate candela over the sphere (trapezoid, axisymmetric
        average over horizontal planes) -> lumens."""
        total=0.0
        for k in range(steps+1):
            th=math.pi*k/steps
            avg=sum(self.intensity_at(math.degrees(th),h) for h in self.horizontal_deg)/len(self.horizontal_deg)
            w=0.5 if k in (0,steps) else 1.0
            total+=w*avg*math.sin(th)
        return total*2*math.pi/steps

    @classmethod
    def from_text(cls, text):
        """Parse IES LM-63 text (TILT=NONE; type-C photometry)."""
        lines=[ln.strip() for ln in str(text).splitlines()]
        idx=next((i for i,ln in enumerate(lines) if ln.upper().startswith("TILT")),None)
        if idx is None: raise ValueError("IES text has no TILT= line; not an LM-63 file.")
        if "NONE" not in lines[idx].upper():
            raise ValueError(f"Only TILT=NONE IES files supported, got {lines[idx]!r}.")
        nums=[]
        for ln in lines[idx+1:]:
            nums += [float(t) for t in ln.replace(","," ").split()]
        if len(nums)<13: raise ValueError("IES data truncated after TILT line.")
        # lamps, lumens, multiplier, n_vert, n_horiz, type, units, w,l,h,
        # ballast, future, input_watts, then angles, then candela grid.
        lumens,mult=nums[1],nums[2]; nv,nh=int(nums[3]),int(nums[4])
        need=13+nv+nh+nv*nh
        if len(nums)<need: raise ValueError(f"IES data truncated: need {need} numbers, got {len(nums)}.")
        v=tuple(nums[13:13+nv]); h=tuple(nums[13+nv:13+nv+nh])
        vals=nums[13+nv+nh:need]
        # LM-63 stores candela per horizontal plane, vertical fastest.
        candela=tuple(tuple(vals[j*nv+i] for j in range(nh)) for i in range(nv))
        return cls(v,h,candela,lumens=lumens,multiplier=mult)

    @classmethod
    def from_file(cls, path):
        with open(path,encoding="utf-8",errors="replace") as f: return cls.from_text(f.read())

    @classmethod
    def preset(cls, name="downlight"):
        presets={
          "downlight":((0,30,60,90,180),((1.0,),(0.92,),(0.55,),(0.05,),(0.0,))),
          "wall_washer":((0,20,45,70,90,180),((0.4,),(1.0,),(0.9,),(0.5,),(0.1,),(0.0,))),
          "batwing":((0,30,55,75,90,180),((0.55,),(0.8,),(1.0,),(0.85,),(0.2,),(0.0,))),
          "isotropic":((0,90,180),((1.0,),(1.0,),(1.0,))),
        }
        key=str(name).strip().lower()
        if key not in presets:
            raise ValueError(f"Unknown IES preset '{name}'.{_suggest(key,presets)} Valid: {', '.join(sorted(presets))}.")
        v,c=presets[key]; return cls(tuple(float(x) for x in v),(0.0,),c)

    def to_dict(self):
        return dict(vertical_deg=list(self.vertical_deg),horizontal_deg=list(self.horizontal_deg),
                    candela=[list(r) for r in self.candela],lumens=self.lumens,multiplier=self.multiplier)
    @classmethod
    def from_dict(cls,data):
        if isinstance(data,(cls,type(None))): return data
        if isinstance(data,str): return cls.preset(data)
        return cls(**dict(data))


@dataclass(frozen=True)
class GoboPattern:
    """Procedural gobo/cookie projected by a spot (Blender light texture).

    pattern: stripes | grid | blinds | circle | ring | noise | checker.
    ``factor(u,v)`` with u,v in -1..1 across the cone; scale/rotation/
    softness shape it. Deterministic (hash noise, no RNG state)."""
    pattern: str = "grid"
    scale: float = 3.0
    rotation_deg: float = 0.0
    softness: float = 0.15
    invert: bool = False
    def __post_init__(self):
        pat=str(self.pattern).strip().lower()
        valid=("stripes","grid","blinds","circle","ring","noise","checker","none")
        if pat not in valid:
            raise ValueError(f"Unknown gobo pattern '{self.pattern}'.{_suggest(pat,valid)} Valid: {', '.join(valid)}.")
        object.__setattr__(self,"pattern",pat)
        object.__setattr__(self,"scale",_num(self.scale,"gobo scale",0.01))
        object.__setattr__(self,"rotation_deg",_num(self.rotation_deg,"gobo rotation_deg"))
        object.__setattr__(self,"softness",_num(self.softness,"gobo softness",0,1))
    def factor(self,u,v):
        if self.pattern=="none": return 1.0
        a=math.radians(self.rotation_deg)
        x=(u*math.cos(a)-v*math.sin(a))*self.scale
        y=(u*math.sin(a)+v*math.cos(a))*self.scale
        soft=max(self.softness,1e-3)
        def band(t):  # 1 inside |frac|<.25, smooth edge
            d=abs(t-round(t))
            return _smoothstep(0.25+soft,0.25-soft,d)
        if self.pattern in ("stripes","blinds"): f=band(x)
        elif self.pattern=="grid": f=max(band(x),band(y)) if False else 1.0-(1-band(x))*(1-band(y))
        elif self.pattern=="checker": f=1.0 if (math.floor(x)+math.floor(y))%2==0 else 0.15
        elif self.pattern=="circle":
            f=_smoothstep(0.8+soft,0.8-soft,math.hypot(u,v)*self.scale/3)
        elif self.pattern=="ring":
            f=_smoothstep(soft,0.0,abs(math.hypot(u,v)*self.scale/3-0.7))
        else:  # value noise, bilinear hash lattice
            ix,iy=math.floor(x),math.floor(y); fx,fy=x-ix,y-iy
            def h(i,j):
                n=math.sin(i*127.1+j*311.7)*43758.5453; return n-math.floor(n)
            sx=fx*fx*(3-2*fx); sy=fy*fy*(3-2*fy)
            f=(h(ix,iy)*(1-sx)+h(ix+1,iy)*sx)*(1-sy)+(h(ix,iy+1)*(1-sx)+h(ix+1,iy+1)*sx)*sy
            f=_smoothstep(0.35,0.65,f)
        return 1.0-f if self.invert else min(1.0,max(0.0,f))
    def to_dict(self):
        return dict(pattern=self.pattern,scale=self.scale,rotation_deg=self.rotation_deg,
                    softness=self.softness,invert=self.invert)
    @classmethod
    def from_dict(cls,data):
        if isinstance(data,(cls,type(None))): return data
        if isinstance(data,str): return cls(data)
        return cls(**dict(data))

# ------------------------------------------------------------------ shadows
@dataclass(frozen=True)
class ShadowParams:
    """Shadow-map settings. Core honours map_size (Renderer) + enabled
    (render flag) for the sun; bias/normal_bias/radius/near/far tune the
    point/spot shadow atlas (shadow_atlas.py, shadows=True)."""
    enabled: bool = True
    map_size: int = 2048
    bias: float = 0.0005
    normal_bias: float = 0.02
    radius: float = 1.0        # softness, in texels-ish units
    near: float = 0.1
    far: float = 100.0
    cascades: int = 1
    contact_shadow: bool = False   # Eevee-style contact hardening
    contact_distance: float = 0.2  # metres the contact ray marches
    contact_thickness: float = 0.05
    strength: float = 1.0      # 0..1 shadow darkness (Eevee/Cycles)
    filter_type: str = "pcf"   # hard | pcf | pcss | vsm | esm
    cascade_split_lambda: float = 0.5  # CSM log/uniform blend 0..1
    cascade_fade: float = 0.1  # CSM cascade blend band fraction
    clip_start: object = None  # Eevee shadow clip start (None = near)

    def __post_init__(self):
        if not isinstance(self.map_size, int) or self.map_size < 256 or self.map_size > 8192 \
                or self.map_size & (self.map_size - 1):
            raise ValueError(f"shadow map_size must be a power of two 256..8192, got {self.map_size!r}. "
                             "Typical: 1024 fast, 2048 normal, 4096 sharp.")
        for name in ("bias", "normal_bias", "radius"):
            object.__setattr__(self, name, _num(getattr(self, name), f"shadow {name}", 0))
        object.__setattr__(self, "near", _num(self.near, "shadow near", 0))
        object.__setattr__(self, "far", _num(self.far, "shadow far", 0))
        if self.far <= self.near:
            raise ValueError(f"shadow far ({self.far}) must exceed near ({self.near}).")
        for name in ("contact_distance", "contact_thickness"):
            object.__setattr__(self, name,
                               _num(getattr(self, name), f"shadow {name}", 0))
        if not isinstance(self.cascades, int) or not 1 <= self.cascades <= 4:
            raise ValueError(f"shadow cascades must be an integer 1..4, got {self.cascades!r}.")
        object.__setattr__(self,"strength",_num(self.strength,"shadow strength",0,1))
        ft=str(self.filter_type).strip().lower()
        if ft not in ("hard","pcf","pcss","vsm","esm"):
            raise ValueError(f"shadow filter_type must be hard/pcf/pcss/vsm/esm, got {self.filter_type!r}.")
        object.__setattr__(self,"filter_type",ft)
        object.__setattr__(self,"cascade_split_lambda",
                           _num(self.cascade_split_lambda,"cascade_split_lambda",0,1))
        object.__setattr__(self,"cascade_fade",_num(self.cascade_fade,"cascade_fade",0,0.9))
        if self.clip_start is not None:
            object.__setattr__(self,"clip_start",_num(self.clip_start,"shadow clip_start",0))

    @classmethod
    def quality(cls, name="medium"):
        presets = {"off": dict(enabled=False, map_size=512),
                   "low": dict(map_size=1024, radius=2.0),
                   "medium": dict(map_size=2048),
                   "high": dict(map_size=4096, radius=1.5, cascades=3),
                   "ultra": dict(map_size=8192, radius=2.0, cascades=4)}
        key = str(name).strip().lower()
        if key not in presets:
            raise ValueError(f"Unknown shadow quality '{name}'.{_suggest(key, presets)} "
                             f"Valid: {', '.join(sorted(presets))}.")
        return cls(**presets[key])

    def renderer_kwargs(self):
        """Kwargs for Ashen Core ``Renderer(...)``."""
        return {"shadow_size": self.map_size}

    def render_kwargs(self):
        """Kwargs for Ashen Core ``renderer.render(scene, camera, ...)``."""
        return {"shadows": bool(self.enabled)}

    def to_dict(self):
        return dict(enabled=self.enabled, map_size=self.map_size, bias=self.bias,
                    normal_bias=self.normal_bias, radius=self.radius,
                    near=self.near, far=self.far, cascades=self.cascades,
                    contact_shadow=self.contact_shadow,
                    contact_distance=self.contact_distance,
                    contact_thickness=self.contact_thickness,
                    strength=self.strength, filter_type=self.filter_type,
                    cascade_split_lambda=self.cascade_split_lambda,
                    cascade_fade=self.cascade_fade, clip_start=self.clip_start)

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, (ShadowParams, type(None))):
            return data if data is not None else cls()
        if isinstance(data, str):
            return cls.quality(data)
        if isinstance(data, bool):
            return cls(enabled=data)
        return cls(**dict(data))


def _shadow(value):
    return ShadowParams.from_dict(value)


def contact_shadow_factor(distance, params=None):
    """Contact-shadow occlusion 0..1 for an occluder ``distance`` m away.

    1 at touching contact, smoothstepping to 0 at
    ``params.contact_distance``; 0 when contact shadows are disabled on
    ``params`` (default params here enable them). Multiply light by
    ``1 - factor`` -- the analytic core a raster contact-shadow march
    evaluates per pixel."""
    p = ShadowParams.from_dict(params) if params is not None \
        else ShadowParams(contact_shadow=True)
    if not p.contact_shadow:
        return 0.0
    d = _num(distance, "contact distance", 0)
    if p.contact_distance <= p.contact_thickness:
        return 1.0 if d <= p.contact_thickness else 0.0
    return 1.0 - _smoothstep(p.contact_thickness, p.contact_distance, d)


# ------------------------------------------------------------------- lights
@dataclass(frozen=True)
class _Base:
    name: str = "light"
    power: float = 1.0
    color: object = None       # name / '#hex' / linear rgb; wins over kelvin
    kelvin: object = None      # number or preset name ('tungsten', ...)
    enabled: bool = True
    cast_shadow: bool = True
    shadow: object = None      # ShadowParams | quality name | dict | bool
    diffuse_factor: float = 1.0       # Cycles light contribution factors
    glossy_factor: float = 1.0
    transmission_factor: float = 1.0
    volume_factor: float = 1.0
    multiple_importance: bool = True  # Cycles MIS sampling of this light
    max_bounces: int = 1024           # Cycles per-light bounce cap
    shadow_caustics: bool = False     # Cycles shadow-caustics casting
    light_group: object = None        # light-group / pass name
    exposure: float = 0.0             # stops; power *= 2**exposure
    role: object = None               # rig role: key/fill/rim/top/...

    def __post_init__(self):
        object.__setattr__(self, "name", str(self.name) or "light")
        object.__setattr__(self, "power", _num(self.power, f"{self.kind} power", 0,
                                               example="Example: power=2 (sun) or power=40 (point)."))
        resolve_color(self.color, self.kelvin)  # validate eagerly
        for fname in ("diffuse_factor","glossy_factor","transmission_factor","volume_factor"):
            object.__setattr__(self,fname,_num(getattr(self,fname),fname,0,10))
        object.__setattr__(self,"exposure",_num(self.exposure,"exposure",-16,16))
        if not isinstance(self.max_bounces,int) or self.max_bounces<0:
            raise ValueError(f"max_bounces must be an int >= 0, got {self.max_bounces!r}.")
        if self.light_group is not None:
            object.__setattr__(self,"light_group",str(self.light_group))
        if self.role is not None:
            role = str(self.role).strip().lower().replace(" ", "_")
            if not role:
                raise ValueError("light role must be a non-empty word, "
                                 "e.g. role='key' / 'fill' / 'rim'.")
            object.__setattr__(self, "role", role)
        sh = _shadow(self.shadow)
        if not self.cast_shadow and sh.enabled:
            sh = replace(sh, enabled=False)
        object.__setattr__(self, "shadow", sh)

    kind = "light"

    @property
    def rgb(self):
        """Resolved linear RGB."""
        return resolve_color(self.color, self.kelvin)

    @property
    def srgb(self):
        return tuple(min(1.0, _linear_to_srgb(c)) for c in self.rgb)

    @property
    def hex(self):
        return "#" + "".join(f"{round(c * 255):02x}" for c in self.srgb)

    def replace(self, **changes):
        return replace(self, **changes)

    def _scale(self, amount):
        amount = amount * self.diffuse_factor * (2.0 ** self.exposure)
        return tuple(c * amount for c in self.rgb) if self.enabled else (0.0, 0.0, 0.0)

    @property
    def effective_power(self):
        return self.power * (2.0 ** self.exposure) if self.enabled else 0.0

    def contribution_factor(self, kind="diffuse"):
        """Cycles contribution factor for diffuse/glossy(specular)/
        transmission/volume."""
        key=str(kind).strip().lower()
        key={"specular":"glossy","scatter":"volume"}.get(key,key)
        if key not in ("diffuse","glossy","transmission","volume"):
            raise ValueError(f"Unknown contribution '{kind}'. Valid: diffuse, glossy, transmission, volume.")
        return getattr(self, key+"_factor")

    def _common_dict(self):
        return dict(type=self.kind, name=self.name, power=self.power,
                    color=list(self.color) if isinstance(self.color, (list, tuple)) else self.color,
                    kelvin=self.kelvin, enabled=self.enabled,
                    cast_shadow=self.cast_shadow, shadow=self.shadow.to_dict(),
                    diffuse_factor=self.diffuse_factor, glossy_factor=self.glossy_factor,
                    transmission_factor=self.transmission_factor,
                    volume_factor=self.volume_factor,
                    multiple_importance=self.multiple_importance,
                    max_bounces=self.max_bounces, shadow_caustics=self.shadow_caustics,
                    light_group=self.light_group, exposure=self.exposure,
                    role=self.role)


@dataclass(frozen=True)
class SunLight(_Base):
    """Directional sun. ``direction`` points toward the sun (Core convention)."""
    name: str = "sun"
    power: float = 2.0
    direction: Vec = (-0.55, -0.55, 0.8)
    angular_diameter_deg: float = 0.53   # real sun; bigger = softer shadows

    kind = "sun"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "direction", _unit(_vec(self.direction, "sun direction"),
                                                    "sun direction"))
        object.__setattr__(self, "angular_diameter_deg",
                           _num(self.angular_diameter_deg, "angular_diameter_deg", 0, 90))

    @classmethod
    def from_angles(cls, azimuth_deg=225, elevation_deg=45, **kw):
        """Azimuth 0=+X, 90=+Y (counter-clockwise from above); elevation up."""
        a, e = math.radians(_num(azimuth_deg, "azimuth_deg")), \
            math.radians(_num(elevation_deg, "elevation_deg", -90, 90))
        return cls(direction=(math.cos(a) * math.cos(e), math.sin(a) * math.cos(e),
                              math.sin(e)), **kw)

    @classmethod
    def at_time(cls, hour=12.0, **kw):
        """Rough day arc: 6h sunrise (+X, warm), 12h noon, 18h sunset (-X).
        Sets kelvin/power from elevation unless you pass them."""
        h = _num(hour, "hour", 0, 24, "Example: hour=17.5 for golden hour.")
        frac = (h - 6.0) / 12.0
        elevation = math.sin(math.pi * min(1.0, max(0.0, frac))) * 65.0
        azimuth = 180.0 * frac           # +X -> +Y -> -X across the day
        daylight = math.sqrt(max(0.0, math.sin(math.pi * min(1.0, max(0.0, frac)))))
        kw.setdefault("kelvin", round(2400 + 4100 * daylight))
        kw.setdefault("power", round(0.5 + 1.7 * daylight, 3))
        return cls.from_angles(azimuth, max(elevation, -5.0), **kw)

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        amount = self.power
        if normal is not None:
            amount *= max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"), self.direction))
        return self._scale(amount)

    def to_core_kwargs(self):
        """Kwargs for Ashen Core ``Sun(direction, power, color)``."""
        return dict(direction=self.direction, power=self.power if self.enabled else 0.0,
                    color=self.rgb)

    def to_dict(self):
        return {**self._common_dict(), "direction": list(self.direction),
                "angular_diameter_deg": self.angular_diameter_deg}


def range_cutoff_factor(distance, range_):
    """Smooth range cutoff: 1 at the light, 0 at/beyond ``range_`` metres
    (``None`` = infinite range, factor 1). Same curve multilight GLSL uses:
    ``(1 - (d/range)**4)**2`` clamped at 0."""
    d = _num(distance, "distance", 0)
    if range_ is None:
        return 1.0
    r = _num(range_, "range", 0.001)
    return max(0.0, 1.0 - (d / r) ** 4) ** 2


def _falloff(power, distance, decay, radius, range_):
    d = math.sqrt(distance * distance + radius * radius)
    amount = power / max(d, 1e-6) ** decay
    return amount * range_cutoff_factor(distance, range_)


@dataclass(frozen=True)
class PointLight(_Base):
    """Omnidirectional bulb. ``radius`` softens shadows / tames the 1/d^2 spike."""
    name: str = "point"
    power: float = 30.0
    position: Vec = (0.0, 0.0, 3.0)
    radius: float = 0.1
    range: object = None       # metres; None = infinite (smooth cutoff at range)
    decay: float = 2.0         # 2 = physical inverse-square
    ies: object = None         # IESProfile | preset name | dict

    kind = "point"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "position", _vec(self.position, "point position"))
        object.__setattr__(self, "radius", _num(self.radius, "point radius", 0))
        object.__setattr__(self, "decay", _num(self.decay, "point decay", 0, 4))
        if self.range is not None:
            object.__setattr__(self, "range", _num(self.range, "point range", 0.001))
        object.__setattr__(self, "ies", IESProfile.from_dict(self.ies))

    @property
    def power_watts(self):
        """Blender-style point power in watts (= ``power``; 0 W is dark,
        doubling watts doubles irradiance at every distance)."""
        return self.power

    @property
    def intensity_candela(self):
        """Isotropic intensity in candela: watts spread over 4*pi steradians."""
        return self.power / (4.0 * math.pi)

    @classmethod
    def from_watts(cls, watts, **kw):
        """``PointLight.from_watts(60, at=(0,0,3))`` -- watts is the power."""
        if "power" in kw:
            raise ValueError("Pass watts positionally or power=, not both.")
        return make_light("point", power=_num(watts, "watts", 0), **kw)

    def range_factor(self, distance):
        """Range-cutoff multiplier at ``distance`` metres (0 beyond range)."""
        return range_cutoff_factor(distance, self.range)

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        to_light = _sub(self.position, _vec(point, "point"))
        d = _len(to_light)
        amount = _falloff(self.power, d, self.decay, self.radius, self.range)
        if self.ies is not None and d > 1e-12:
            down = _unit(_sub(_vec(point, "point"), self.position))
            amount *= self.ies.factor_at(math.degrees(math.acos(min(1.0,max(-1.0,-down[2])))),
                                         math.degrees(math.atan2(down[1],down[0]))%360)
        if normal is not None and d > 1e-12:
            amount *= max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"),
                                    _unit(to_light)))
        return self._scale(amount)

    def to_dict(self):
        return {**self._common_dict(), "position": list(self.position),
                "radius": self.radius, "range": self.range, "decay": self.decay,
                "ies": self.ies.to_dict() if self.ies else None}


@dataclass(frozen=True)
class SpotLight(_Base):
    """Cone light. ``cone_deg`` is the full cone angle; ``blend`` 0..1 is the
    soft edge (penumbra) fraction. Aim with ``target`` or ``direction``."""
    name: str = "spot"
    power: float = 60.0
    position: Vec = (0.0, -4.0, 5.0)
    target: object = (0.0, 0.0, 0.0)
    direction: object = None   # emission direction; overrides target
    cone_deg: float = 45.0
    blend: float = 0.4
    radius: float = 0.1
    range: object = None
    decay: float = 2.0
    show_cone: bool = False    # Blender viewport cone display flag
    gobo: object = None        # GoboPattern | pattern name | dict
    ies: object = None         # IESProfile | preset name | dict

    kind = "spot"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "position", _vec(self.position, "spot position"))
        object.__setattr__(self, "cone_deg", _num(self.cone_deg, "spot cone_deg", 1, 179,
                                                  "Example: cone_deg=45."))
        object.__setattr__(self, "blend", _num(self.blend, "spot blend", 0, 1))
        object.__setattr__(self, "radius", _num(self.radius, "spot radius", 0))
        object.__setattr__(self, "decay", _num(self.decay, "spot decay", 0, 4))
        if self.range is not None:
            object.__setattr__(self, "range", _num(self.range, "spot range", 0.001))
        object.__setattr__(self, "gobo", GoboPattern.from_dict(self.gobo))
        object.__setattr__(self, "ies", IESProfile.from_dict(self.ies))
        if self.direction is not None:
            object.__setattr__(self, "direction",
                               _unit(_vec(self.direction, "spot direction"), "spot direction"))
            object.__setattr__(self, "target", None)
        else:
            target = _vec(self.target if self.target is not None else (0, 0, 0), "spot target")
            if _len(_sub(target, self.position)) < 1e-9:
                raise ValueError("spot target equals its position; it cannot aim at itself. "
                                 "Fix: move target, e.g. target=(0, 0, 0), position=(0, -4, 5).")
            object.__setattr__(self, "target", target)
            object.__setattr__(self, "direction", _unit(_sub(target, self.position)))

    @property
    def solid_angle(self):
        """Cone solid angle in steradians."""
        return 2*math.pi*(1-math.cos(math.radians(self.cone_deg/2)))

    def cone_uv(self, point):
        """(u,v) in -1..1 across the cone at point (gobo projection)."""
        to_point=_sub(_vec(point,"point"),self.position)
        d=_len(to_point)
        if d<1e-12: return (0.0,0.0)
        helper=(0.0,0.0,1.0) if abs(self.direction[2])<0.9 else (0.0,1.0,0.0)
        right=_unit((self.direction[1]*helper[2]-self.direction[2]*helper[1],
                     self.direction[2]*helper[0]-self.direction[0]*helper[2],
                     self.direction[0]*helper[1]-self.direction[1]*helper[0]))
        up=(right[1]*self.direction[2]-right[2]*self.direction[1],
            right[2]*self.direction[0]-right[0]*self.direction[2],
            right[0]*self.direction[1]-right[1]*self.direction[0])
        axial=max(_dot(to_point,self.direction),1e-9)
        tan_half=math.tan(math.radians(self.cone_deg/2))
        return (_dot(to_point,right)/(axial*tan_half),
                _dot(to_point,up)/(axial*tan_half))

    def gobo_factor(self, point):
        if self.gobo is None: return 1.0
        u,v=self.cone_uv(point)
        return self.gobo.factor(u,v) if abs(u)<=1 and abs(v)<=1 else 0.0

    def cone_factor(self, point):
        """0 outside the cone, 1 in the full-strength core, smooth between."""
        to_point = _sub(_vec(point, "point"), self.position)
        if _len(to_point) < 1e-12:
            return 1.0
        cosang = _dot(_unit(to_point), self.direction)
        outer = math.cos(math.radians(self.cone_deg / 2))
        inner = math.cos(math.radians(self.cone_deg / 2 * (1 - self.blend)))
        return _smoothstep(outer, inner, cosang)

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        point = _vec(point, "point")
        to_light = _sub(self.position, point)
        d = _len(to_light)
        amount = _falloff(self.power, d, self.decay, self.radius, self.range) \
            * self.cone_factor(point) * self.gobo_factor(point)
        if self.ies is not None and d > 1e-12:
            cosang=min(1.0,max(-1.0,_dot(_unit(_sub(point,self.position)),self.direction)))
            amount *= self.ies.factor_at(math.degrees(math.acos(cosang)))
        if normal is not None and d > 1e-12:
            amount *= max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"), _unit(to_light)))
        return self._scale(amount)

    def to_dict(self):
        return {**self._common_dict(), "position": list(self.position),
                "target": list(self.target) if self.target else None,
                "direction": list(self.direction), "cone_deg": self.cone_deg,
                "blend": self.blend, "radius": self.radius,
                "range": self.range, "decay": self.decay,
                "show_cone": self.show_cone,
                "gobo": self.gobo.to_dict() if self.gobo else None,
                "ies": self.ies.to_dict() if self.ies else None}


@dataclass(frozen=True)
class AreaLight(_Base):
    """Rect/disk softbox. Bigger area = softer shadows, same total power.
    Aim with ``target`` or ``direction`` (emission direction)."""
    name: str = "area"
    power: float = 60.0
    position: Vec = (0.0, -4.0, 4.0)
    target: object = (0.0, 0.0, 0.0)
    direction: object = None
    width: float = 2.0
    height: float = 1.0
    shape: str = "rect"        # rect|square|disk|ellipse (Blender shapes)
    range: object = None
    spread_deg: float = 180.0  # Blender spread: emission cone full angle
    is_portal: bool = False    # Cycles portal light (guides env sampling)
    two_sided: bool = False    # emit from both faces

    kind = "area"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "position", _vec(self.position, "area position"))
        object.__setattr__(self, "width", _num(self.width, "area width", 0.001))
        object.__setattr__(self, "height", _num(self.height, "area height", 0.001))
        shape = str(self.shape).strip().lower()
        shape = {"rectangle":"rect","circle":"disk"}.get(shape,shape)
        if shape not in AREA_SHAPES:
            raise ValueError(f"area shape must be one of {AREA_SHAPES}, got {self.shape!r}.")
        object.__setattr__(self, "shape", shape)
        if shape == "square":
            object.__setattr__(self, "height", self.width)
        if self.range is not None:
            object.__setattr__(self, "range", _num(self.range, "area range", 0.001))
        object.__setattr__(self, "spread_deg",
                           _num(self.spread_deg, "area spread_deg", 1.0, 180.0,
                                "Example: spread_deg=60 for a narrow softbox."))
        if self.direction is not None:
            object.__setattr__(self, "direction",
                               _unit(_vec(self.direction, "area direction"), "area direction"))
            object.__setattr__(self, "target", None)
        else:
            target = _vec(self.target if self.target is not None else (0, 0, 0), "area target")
            if _len(_sub(target, self.position)) < 1e-9:
                raise ValueError("area target equals its position; it cannot aim at itself.")
            object.__setattr__(self, "target", target)
            object.__setattr__(self, "direction", _unit(_sub(target, self.position)))

    @property
    def area(self):
        if self.shape == "disk": return math.pi * (self.width / 2) ** 2
        if self.shape == "ellipse": return math.pi * self.width/2 * self.height/2
        return self.width * self.height

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        """Lambertian emitter approximation: power*cos(emit)*cos(receive)/(pi d^2)."""
        if self.is_portal:
            return (0.0, 0.0, 0.0)  # portal guides env sampling, no emit
        point = _vec(point, "point")
        to_point = _sub(point, self.position)
        d = _len(to_point)
        if d < 1e-9:
            return self._scale(self.power)
        cos_emit = _dot(self.direction, _unit(to_point))
        cos_emit = abs(cos_emit) if self.two_sided else max(0.0, cos_emit)
        if self.spread_deg < 180.0:  # cone edge, smooth over last 10%
            half = math.radians(self.spread_deg / 2)
            cos_emit *= _smoothstep(math.cos(half), math.cos(half * 0.9),
                                    cos_emit)
        amount = self.power * cos_emit / (math.pi * max(d, 0.05) ** 2)
        if self.range is not None:
            amount *= max(0.0, 1.0 - (d / self.range) ** 4) ** 2
        if normal is not None:
            amount *= max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"),
                                    _unit(_sub(self.position, point))))
        return self._scale(amount)

    def to_dict(self):
        return {**self._common_dict(), "position": list(self.position),
                "target": list(self.target) if self.target else None,
                "direction": list(self.direction), "width": self.width,
                "height": self.height, "shape": self.shape, "range": self.range,
                "spread_deg": self.spread_deg, "is_portal": self.is_portal,
                "two_sided": self.two_sided}


AREA_SHAPES = ("rect", "square", "disk", "ellipse")
Light = (SunLight, PointLight, SpotLight, AreaLight)
_KINDS = {"sun": SunLight, "directional": SunLight, "point": PointLight,
          "bulb": PointLight, "spot": SpotLight, "spotlight": SpotLight,
          "area": AreaLight, "softbox": AreaLight, "rect": AreaLight}

_ALIASES = {"at": "position", "pos": "position", "look_at": "target",
            "aim": "target", "temp": "kelvin", "temperature": "kelvin",
            "strength": "power", "intensity": "power", "watts": "power",
            "colour": "color",
            "angle": "cone_deg", "cone": "cone_deg", "penumbra": "blend",
            "spot_size": "cone_deg", "spot_blend": "blend",
            "cutoff_distance": "range", "custom_distance": "range",
            "shadow_soft_size": "radius", "size_y": "height",
            "specular_factor": "glossy_factor", "portal": "is_portal",
            "size": None}  # size handled per-kind below


def make_light(kind="sun", **kw):
    """Friendly factory: make_light('spot', at=(0,-4,5), look_at=(0,0,1),
    cone=40, temp='tungsten', strength=80). Aliases: at/look_at/temp/
    strength/colour/angle/penumbra; size= sets area width+height (or disk
    diameter) / point+spot radius."""
    key = str(kind).strip().lower()
    if key not in _KINDS:
        raise ValueError(f"Unknown light kind '{kind}'.{_suggest(key, _KINDS)} "
                         f"Valid: {', '.join(sorted(set(_KINDS)))}.")
    cls = _KINDS[key]
    size = kw.pop("size", None)
    for alias, real in _ALIASES.items():
        if real and alias in kw:
            if real in kw:
                raise ValueError(f"Pass only one of {alias}= / {real}=.")
            kw[real] = kw.pop(alias)
    if size is not None:
        if cls is AreaLight:
            if isinstance(size, (list, tuple)):
                kw.setdefault("width", size[0]); kw.setdefault("height", size[1])
            else:
                kw.setdefault("width", size); kw.setdefault("height", size)
        elif cls in (PointLight, SpotLight):
            kw.setdefault("radius", size)
        else:
            raise ValueError("size= does not apply to a sun; use angular_diameter_deg=.")
    # A spot/area given an explicit direction should not keep a stale target.
    if cls in (SpotLight, AreaLight) and "direction" in kw and "target" not in kw:
        kw["target"] = None
    try:
        return cls(**kw)
    except TypeError as exc:
        raise ValueError(f"Bad {key} light option ({exc}). "
                         f"Valid options: {', '.join(sorted(cls.__dataclass_fields__))} "
                         "plus aliases at/look_at/temp/strength/colour/size.") from exc


def sun(**kw): return make_light("sun", **kw)
def point(**kw): return make_light("point", **kw)
def spot(**kw): return make_light("spot", **kw)
def area(**kw): return make_light("area", **kw)


def light_from_dict(data):
    """Inverse of ``light.to_dict()`` (JSON-safe dicts round-trip)."""
    if isinstance(data, Light):
        return data
    if not isinstance(data, dict):
        raise ValueError(f"A light spec must be a dict, got {data!r}. "
                         "Example: {'type': 'point', 'at': [0, 0, 3], 'kelvin': 2700}.")
    data = dict(data)
    kind = data.pop("type", data.pop("kind", "sun"))
    if "shadow" in data:
        data["shadow"] = ShadowParams.from_dict(data["shadow"])
    if data.get("direction") and data.get("target"):
        data.pop("direction")  # target re-derives it; keeps round-trips stable
    return make_light(kind, **data)


# -------------------------------------------------------------- HDRI / world
@dataclass(frozen=True)
class WorldSpec:
    """Environment/world lighting spec (HDRI file and/or procedural sky).

    ``path`` (.hdr/.png equirect) is loaded for real by the pathtrace
    renderer: ``pathtrace.Scene(world=world_spec)`` builds an
    EnvironmentTexture (path file, or horizon/zenith/ground sky + sun disc
    when path=None) and lights from it with importance sampling.
    ``apply_to_scene`` still writes the Core ambient/fog approximation,
    because Ashen Core itself has no HDRI sampler.
    """
    name: str = "world"
    path: object = None        # '.hdr' / '.exr' / image path or URL, or None
    strength: float = 1.0
    rotation_deg: float = 0.0  # rotate the environment around Z
    kelvin: object = None
    tint: object = None        # name / '#hex' / linear rgb, multiplies sky
    ambient: float = 0.39      # Core Scene.ambient at strength 1
    fog: float = 0.009         # Core Scene.fog
    horizon: Vec = (0.62, 0.69, 0.68)
    zenith: Vec = (0.10, 0.23, 0.36)
    ground: Vec = (0.35, 0.33, 0.30)
    visible: bool = True       # show as background (future renderer)

    def __post_init__(self):
        object.__setattr__(self, "strength", _num(self.strength, "world strength", 0))
        object.__setattr__(self, "rotation_deg", _num(self.rotation_deg, "world rotation_deg") % 360)
        object.__setattr__(self, "ambient", _num(self.ambient, "world ambient", 0))
        object.__setattr__(self, "fog", _num(self.fog, "world fog", 0))
        for name in ("horizon", "zenith", "ground"):
            rgb = _vec(getattr(self, name), f"world {name}")
            if any(v < 0 for v in rgb):
                raise ValueError(f"world {name} channels must be >= 0, got {rgb!r}.")
            object.__setattr__(self, name, rgb)
        resolve_color(self.tint, self.kelvin)  # validate
        if self.path is not None:
            p = str(self.path)
            if not p.lower().endswith((".hdr", ".exr", ".png", ".jpg", ".jpeg", ".webp")):
                raise ValueError(f"HDRI path should end .hdr/.exr (or an image), got {p!r}. "
                                 "Example: path='studio.hdr', or path=None for a procedural sky.")
            object.__setattr__(self, "path", p)

    @property
    def tint_rgb(self):
        return resolve_color(self.tint, self.kelvin)

    @classmethod
    def hdri(cls, path, strength=1.0, rotation_deg=0.0, **kw):
        """HDRI world spec from an equirect file (.hdr/.exr/image)."""
        if path is None:
            raise ValueError("HDRI spec needs a file path, e.g. "
                             "WorldSpec.hdri('studio.hdr', strength=1.2); "
                             "use WorldSpec() for a procedural sky.")
        return cls(path=path, strength=strength,
                   rotation_deg=rotation_deg, **kw)

    def hdri_spec(self):
        """JSON-safe HDRI description (path/format/strength/rotation)."""
        fmt = None
        if self.path:
            fmt = str(self.path).rsplit(".", 1)[-1].lower()
        return dict(path=self.path, format=fmt, strength=self.strength,
                    rotation_deg=self.rotation_deg, visible=self.visible,
                    is_hdri=self.path is not None)

    def with_strength(self, strength):
        """Copy with a new world strength (sky + applied ambient scale)."""
        return replace(self, strength=_num(strength, "world strength", 0))

    def sky_rgb(self, elevation_deg=45):
        """Procedural sky colour at an elevation (linear RGB, tinted, scaled)."""
        t = _smoothstep(-5, 60, _num(elevation_deg, "elevation_deg", -90, 90))
        base = self.ground if elevation_deg < 0 else self.horizon
        top = self.horizon if elevation_deg < 0 else self.zenith
        return tuple((base[i] + (top[i] - base[i]) * t) * self.tint_rgb[i] * self.strength
                     for i in range(3))

    def apply_to_scene(self, scene):
        """Write the Core approximation (ambient/fog/horizon/zenith)."""
        applied = []
        values = dict(ambient=self.ambient * self.strength, fog=self.fog,
                      horizon=tuple(c * t for c, t in zip(self.horizon, self.tint_rgb)),
                      zenith=tuple(c * t for c, t in zip(self.zenith, self.tint_rgb)))
        for attr, value in values.items():
            if hasattr(scene, attr):
                try:
                    setattr(scene, attr, value); applied.append(attr)
                except Exception:
                    pass
        return applied

    def to_dict(self):
        return dict(name=self.name, path=self.path, strength=self.strength,
                    rotation_deg=self.rotation_deg, kelvin=self.kelvin,
                    tint=list(self.tint) if isinstance(self.tint, (list, tuple)) else self.tint,
                    ambient=self.ambient, fog=self.fog, horizon=list(self.horizon),
                    zenith=list(self.zenith), ground=list(self.ground), visible=self.visible)

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, (WorldSpec, type(None))):
            return data
        if isinstance(data, str):
            return world_preset(data)
        return cls(**dict(data))


HDRIWorld = WorldSpec  # same spec; use whichever name reads better

WORLD_PRESETS = {
    "noon": dict(ambient=0.42, fog=0.006, horizon=(0.75, 0.82, 0.85), zenith=(0.20, 0.42, 0.68)),
    "morning": dict(ambient=0.39, fog=0.009, horizon=(0.82, 0.78, 0.68), zenith=(0.16, 0.32, 0.52)),
    "sunset": dict(ambient=0.30, fog=0.012, horizon=(0.95, 0.62, 0.42), zenith=(0.18, 0.22, 0.42)),
    "overcast": dict(ambient=0.62, fog=0.014, horizon=(0.78, 0.81, 0.82), zenith=(0.45, 0.54, 0.62)),
    "studio": dict(ambient=0.55, fog=0.0, horizon=(0.88, 0.88, 0.86), zenith=(0.62, 0.68, 0.74)),
    "night": dict(ambient=0.08, fog=0.006, horizon=(0.10, 0.13, 0.20), zenith=(0.02, 0.04, 0.10),
                  ground=(0.05, 0.05, 0.06)),
}


def world_preset(name="noon", **overrides):
    key = str(name).strip().lower()
    if key not in WORLD_PRESETS:
        raise ValueError(f"Unknown world preset '{name}'.{_suggest(key, WORLD_PRESETS)} "
                         f"Valid: {', '.join(sorted(WORLD_PRESETS))}.")
    return WorldSpec(name=key, **{**WORLD_PRESETS[key], **overrides})


# --------------------------------------------------------------------- rigs
@dataclass
class LightRig:
    """A named set of lights + world. Chainable; serialisable; applicable."""
    name: str = "rig"
    lights: list = field(default_factory=list)
    world: object = None       # WorldSpec | preset name | dict | None

    def __post_init__(self):
        self.lights = [light_from_dict(l) for l in self.lights]
        self.world = WorldSpec.from_dict(self.world)

    def add(self, light_or_kind, **kw):
        self.lights.append(light_from_dict(light_or_kind) if not kw
                           else make_light(light_or_kind, **kw))
        return self

    def sun(self, **kw): return self.add("sun", **kw)
    def point(self, **kw): return self.add("point", **kw)
    def spot(self, **kw): return self.add("spot", **kw)
    def area(self, **kw): return self.add("area", **kw)

    def set_world(self, world, **kw):
        self.world = world_preset(world, **kw) if isinstance(world, str) and kw \
            else WorldSpec.from_dict(world)
        return self

    @property
    def enabled_lights(self):
        return [l for l in self.lights if l.enabled]

    def by_name(self, name):
        for light in self.lights:
            if light.name == name:
                return light
        raise ValueError(f"No light named '{name}' in rig '{self.name}'. "
                         f"Lights: {', '.join(l.name for l in self.lights) or '(none)' }.")

    def groups(self):
        """{light_group: [lights]} (None key = ungrouped)."""
        out={}
        for l in self.lights: out.setdefault(l.light_group,[]).append(l)
        return out

    def by_group(self, group):
        return [l for l in self.lights if l.light_group==group]

    def roles(self):
        """{role: light} for role-tagged lights (key/fill/rim/...)."""
        return {l.role: l for l in self.lights if l.role}

    def by_role(self, role):
        key = str(role).strip().lower().replace(" ", "_")
        found = self.roles()
        if key not in found:
            raise ValueError(f"No light with role '{role}' in rig "
                             f"'{self.name}'. Roles: "
                             f"{', '.join(sorted(found)) or '(none)'}.")
        return found[key]

    def set_group_enabled(self, group, enabled=True):
        """Enable/disable a whole light group (returns count changed)."""
        n=0
        for i,l in enumerate(self.lights):
            if l.light_group==group and l.enabled!=enabled:
                self.lights[i]=l.replace(enabled=enabled); n+=1
        return n

    def group_irradiance(self, point=(0,0,0), normal=None):
        """{group: linear RGB} light-group passes at a point."""
        out={}
        for group,lights in self.groups().items():
            tot=[0.0,0.0,0.0]
            for l in lights:
                if l.enabled:
                    rgb=l.irradiance_at(point,normal)
                    for i in range(3): tot[i]+=rgb[i]
            out[group]=tuple(tot)
        return out

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        """Total linear RGB from every enabled light at a point."""
        total = [0.0, 0.0, 0.0]
        for light in self.enabled_lights:
            rgb = light.irradiance_at(point, normal)
            for i in range(3):
                total[i] += rgb[i]
        if self.world is not None:
            sky = self.world.sky_rgb(60)
            for i in range(3):
                total[i] += sky[i] * self.world.ambient
        return tuple(total)

    def describe(self):
        lines = [f"rig '{self.name}': {len(self.lights)} light(s)"
                 + (f", world '{self.world.name}'" if self.world else "")]
        for l in self.lights:
            extra = f" {l.kelvin}K" if isinstance(l.kelvin, (int, float)) else ""
            lines.append(f"  {l.kind:<5} {l.name:<10} power={l.power:g}{extra} "
                         f"{l.hex}" + ("" if l.enabled else " (off)")
                         + ("" if l.shadow.enabled else " no-shadow"))
        return "\n".join(lines)

    def apply_to_scene(self, scene):
        """Install what Core can render; report what it cannot (yet).

        Strongest enabled sun -> ``scene.sun`` (same class as the existing
        one, so this is the real Core Sun); world -> ambient/fog/sky; the
        full rig is stored on ``scene.easy_light_rig``. Returns a report
        dict -- check ``not_rendered_by_core`` before promising a look.
        """
        suns = [l for l in self.enabled_lights if isinstance(l, SunLight)]
        core_sun = max(suns, key=lambda l: l.power) if suns else None
        if core_sun is not None and hasattr(scene, "sun"):
            sun_cls = type(scene.sun)
            try:
                scene.sun = sun_cls(**core_sun.to_core_kwargs())
            except Exception:
                scene.sun = core_sun.to_core_kwargs()
        world_applied = self.world.apply_to_scene(scene) if self.world else []
        try:
            scene.easy_light_rig = self.to_dict()
        except Exception:
            pass
        shadow = core_sun.shadow if core_sun else ShadowParams()
        return dict(core_sun=core_sun.name if core_sun else None,
                    world_applied=world_applied,
                    not_rendered_by_core=[l.name for l in self.enabled_lights
                                          if l is not core_sun],
                    renderer_kwargs=shadow.renderer_kwargs(),
                    render_kwargs=shadow.render_kwargs())

    def to_dict(self):
        return dict(name=self.name, lights=[l.to_dict() for l in self.lights],
                    world=self.world.to_dict() if self.world else None)

    @classmethod
    def from_dict(cls, data):
        return cls(name=data.get("name", "rig"), lights=data.get("lights", []),
                   world=data.get("world"))

    def to_json(self, **kw):
        """Rig as a JSON string (lights + roles + world round-trip)."""
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_json(cls, text):
        """Inverse of ``to_json``; also accepts an already-parsed dict."""
        return cls.from_dict(json.loads(text) if isinstance(text, str)
                             else text)

    def __len__(self):
        return len(self.lights)

    def __iter__(self):
        return iter(self.lights)


def three_point_rig(target=(0, 0, 1), scale=4.0, key_kelvin=4500, name="three_point"):
    """Classic key / fill / rim around ``target``; ``scale`` ~ subject size."""
    t = _vec(target, "target")
    s = _num(scale, "scale", 0.01)
    def at(x, y, z): return (t[0] + x * s, t[1] + y * s, t[2] + z * s)
    return LightRig(name, world=world_preset("studio"), lights=[
        AreaLight("key", power=14 * s * s, position=at(-0.9, -1.0, 0.8), target=t,
                  width=0.9 * s, height=0.6 * s, kelvin=key_kelvin, role="key"),
        AreaLight("fill", power=5 * s * s, position=at(1.0, -0.8, 0.3), target=t,
                  width=1.1 * s, height=0.8 * s, kelvin=5600, cast_shadow=False,
                  role="fill"),
        SpotLight("rim", power=22 * s * s, position=at(0.4, 1.1, 1.0), target=t,
                  cone_deg=40, kelvin=6500, role="rim"),
    ])


def _rig(name, target, scale):
    t, s = _vec(target, "target"), _num(scale, "scale", 0.01)
    def at(x, y, z): return (t[0] + x * s, t[1] + y * s, t[2] + z * s)
    if name == "three_point":
        return three_point_rig(t, s)
    if name == "studio":
        rig = three_point_rig(t, s, key_kelvin=5600, name="studio")
        rig.add("area", name="top", power=8 * s * s, position=at(0, 0, 1.6),
                target=t, size=(1.4 * s, 1.4 * s), kelvin=5600, cast_shadow=False)
        return rig
    if name == "sunset":
        return LightRig(name, world=world_preset("sunset"), lights=[
            SunLight.at_time(17.8, name="sun"),
            PointLight("bounce", power=6 * s * s, position=at(-1, -1, 0.4),
                       kelvin=2700, cast_shadow=False)])
    if name == "noon":
        return LightRig(name, world=world_preset("noon"),
                        lights=[SunLight.at_time(12, name="sun")])
    if name == "overcast":
        return LightRig(name, world=world_preset("overcast"), lights=[
            SunLight(name="sun", direction=(-0.4, -0.4, 1), power=0.9, kelvin=7000,
                     angular_diameter_deg=8, shadow="low")])
    if name == "night":
        return LightRig(name, world=world_preset("night"), lights=[
            SunLight(name="moon", direction=(0.5, 0.3, 0.8), power=0.35, kelvin=7500),
            PointLight("lamp", power=18 * s * s, position=at(0.8, -0.6, 0.7),
                       kelvin=2700)])
    if name == "neon":
        return LightRig(name, world=world_preset("night"), lights=[
            PointLight("pink", power=30 * s * s, position=at(-1, -0.5, 0.6), color="pink"),
            PointLight("teal", power=30 * s * s, position=at(1, -0.5, 0.6), color="teal"),
            SpotLight("top", power=20 * s * s, position=at(0, 0, 1.5), target=t,
                      cone_deg=60, color="purple")])
    if name == "product":
        return LightRig(name, world=world_preset("studio"), lights=[
            AreaLight("key", power=16 * s * s, position=at(-1, -1, 0.9), target=t,
                      width=0.5*s, height=1.4*s, kelvin=5600),
            AreaLight("strip", power=10 * s * s, position=at(1.1, -0.4, 0.6), target=t,
                      width=0.25*s, height=1.4*s, kelvin=5600, cast_shadow=False),
            SpotLight("rim", power=18 * s * s, position=at(0, 1.2, 1.0), target=t,
                      cone_deg=35, kelvin=6500)])
    raise AssertionError(name)


RIGS = ("three_point", "studio", "sunset", "noon", "overcast", "night",
        "neon", "product")


def light_rig(name="three_point", target=(0, 0, 1), scale=4.0):
    """Ready-made rig: three_point / studio / sunset / noon / overcast /
    night / neon / product. ``scale`` ~ subject size in metres."""
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in RIGS:
        raise ValueError(f"Unknown light rig '{name}'.{_suggest(key, RIGS)} "
                         f"Valid rigs: {', '.join(RIGS)}.")
    return _rig(key, target, scale)



# ------------------------------------------- Nishita sky / animation / EV
@dataclass(frozen=True)
class NishitaSky:
    """Blender Sky Texture (Nishita) parameters + analytic radiance.

    Honest limit: radiance() is a Rayleigh/Mie-style analytic gradient
    with a sun disc shaped by altitude/air/dust/ozone -- not the full
    Nishita multiple-scattering tables. Parameter names/ranges match
    Blender (sun_elevation/rotation, altitude km, air/dust/ozone
    density, sun_disc/intensity/diameter) so specs port 1:1."""
    sun_elevation_deg: float = 35.0
    sun_rotation_deg: float = 0.0
    altitude_km: float = 0.0
    air_density: float = 1.0
    dust_density: float = 1.0
    ozone_density: float = 1.0
    sun_disc: bool = True
    sun_intensity: float = 1.0
    sun_diameter_deg: float = 0.526
    strength: float = 1.0
    def __post_init__(self):
        object.__setattr__(self,"sun_elevation_deg",_num(self.sun_elevation_deg,"sun_elevation_deg",-90,90))
        object.__setattr__(self,"sun_rotation_deg",_num(self.sun_rotation_deg,"sun_rotation_deg")%360)
        for n,hi in (("altitude_km",60),("air_density",10),("dust_density",10),
                     ("ozone_density",10),("sun_intensity",100),("strength",100)):
            object.__setattr__(self,n,_num(getattr(self,n),n,0,hi))
        object.__setattr__(self,"sun_diameter_deg",_num(self.sun_diameter_deg,"sun_diameter_deg",0,10))
    @property
    def sun_direction(self):
        e,a=math.radians(self.sun_elevation_deg),math.radians(self.sun_rotation_deg)
        return (math.cos(e)*math.cos(a),math.cos(e)*math.sin(a),math.sin(e))
    def radiance(self, direction):
        d=_unit(_vec(direction,"direction"),"direction")
        elev=math.degrees(math.asin(min(1,max(-1,d[2]))))
        sun_elev=self.sun_elevation_deg
        day=_smoothstep(-6,12,sun_elev)
        # Air mass grows at horizon + with density, thins with altitude.
        airmass=(1.0/max(math.sin(math.radians(max(elev,0.5)))+0.15,0.15)) \
            * self.air_density * math.exp(-self.altitude_km/8.0)
        rayleigh=(0.18,0.38,0.85)
        warm=_smoothstep(25,-2,sun_elev)  # sunset reddening
        horizon=(0.75+0.35*warm,0.72-0.18*warm,0.78-0.45*warm)
        t=_smoothstep(-2,55,elev)
        dust=max(0.0,self.dust_density-1)*0.12
        ozone=max(0.0,self.ozone_density-1)*0.05
        base=tuple((horizon[i]*(1-t)+rayleigh[i]*t)*day
                   *math.exp(-0.06*airmass*(2-i)*0.4)
                   *(1-dust if i==2 else 1.0)*(1-ozone if i==0 else 1.0)
                   for i in range(3))
        if elev<0: base=tuple(c*0.25 for c in base)  # ground bounce
        cosang=min(1.0,max(-1.0,_dot(d,self.sun_direction)))
        ang=math.degrees(math.acos(cosang))
        glow=math.exp(-ang/18.0)*(0.35+0.5*warm+0.2*self.dust_density)*day
        disc=0.0
        if self.sun_disc and ang<=self.sun_diameter_deg/2:
            disc=18.0*self.sun_intensity*day
        return tuple((base[i]+glow*(1.0,0.75-0.3*warm,0.5-0.35*warm)[i]+disc)
                     *self.strength for i in range(3))
    def sun_light(self, name="sun", **kw):
        kw.setdefault("power",2.2*_smoothstep(-4,20,self.sun_elevation_deg))
        kw.setdefault("kelvin",round(2400+4100*_smoothstep(-2,45,self.sun_elevation_deg)))
        return SunLight(name=name,direction=self.sun_direction,
                        angular_diameter_deg=max(self.sun_diameter_deg,0.01),**kw)
    def to_world_spec(self, name="nishita"):
        zen=self.radiance((0,0,1)); hor=self.radiance((1,0,0.02))
        return WorldSpec(name=name,strength=self.strength,
                         rotation_deg=self.sun_rotation_deg,
                         horizon=tuple(min(c,2.0) for c in hor),
                         zenith=tuple(min(c,2.0) for c in zen))
    def to_dict(self):
        return {k:getattr(self,k) for k in
                ("sun_elevation_deg","sun_rotation_deg","altitude_km","air_density",
                 "dust_density","ozone_density","sun_disc","sun_intensity",
                 "sun_diameter_deg","strength")}
    @classmethod
    def from_dict(cls,data): return cls(**dict(data))


def luminance(rgb):
    """Rec.709 linear luminance."""
    r,g,b=_vec(rgb,"rgb"); return 0.2126*r+0.7152*g+0.0722*b

def ev100(aperture, shutter_s, iso=100.0):
    """Exposure value at ISO 100 from f-number/shutter (Blender filmic
    exposure planning): EV = log2(N^2/t) - log2(iso/100)."""
    n=_num(aperture,"aperture",0.1); t=_num(shutter_s,"shutter_s",1e-6)
    return math.log2(n*n/t)-math.log2(_num(iso,"iso",1)/100.0)

def exposure_multiplier(stops):
    return 2.0**_num(stops,"stops",-32,32)


@dataclass(frozen=True)
class LightAnimation:
    """Keyframed light (Blender f-curve subset): power/kelvin/exposure
    keyframes {frame: value}, linear or smooth (Catmull-Rom-ish
    smoothstep between keys). sample(frame) -> new light."""
    light: object
    power_keys: tuple = ()     # ((frame, power), ...)
    kelvin_keys: tuple = ()
    exposure_keys: tuple = ()
    interpolation: str = "smooth"
    def __post_init__(self):
        if not isinstance(self.light,Light):
            raise ValueError(f"LightAnimation needs a light, got {self.light!r}.")
        if self.interpolation not in ("linear","smooth","constant"):
            raise ValueError("interpolation must be linear/smooth/constant.")
        for name in ("power_keys","kelvin_keys","exposure_keys"):
            keys=tuple(sorted((float(f),float(v)) for f,v in getattr(self,name)))
            object.__setattr__(self,name,keys)
    def _eval(self,keys,frame,default):
        if not keys: return default
        if frame<=keys[0][0]: return keys[0][1]
        if frame>=keys[-1][0]: return keys[-1][1]
        for (f0,v0),(f1,v1) in zip(keys,keys[1:]):
            if f0<=frame<=f1:
                if self.interpolation=="constant": return v0
                t=(frame-f0)/max(f1-f0,1e-9)
                if self.interpolation=="smooth": t=t*t*(3-2*t)
                return v0+(v1-v0)*t
        return default
    def sample(self,frame):
        f=_num(frame,"frame")
        changes={}
        if self.power_keys: changes["power"]=max(0.0,self._eval(self.power_keys,f,self.light.power))
        if self.kelvin_keys:
            changes["kelvin"]=self._eval(self.kelvin_keys,f,5600); changes["color"]=None
        if self.exposure_keys: changes["exposure"]=self._eval(self.exposure_keys,f,0.0)
        return self.light.replace(**changes) if changes else self.light


def cheat_sheet():
    return (
        "ashen_easy lights cheat sheet\n"
        "  sun(direction=(-1,-.4,.7), power=2, kelvin=5600)   # direction = toward sun\n"
        "  SunLight.from_angles(azimuth_deg, elevation_deg) / .at_time(hour)\n"
        "  point(at=(0,0,3), power=30, kelvin=2700, radius=.1, range=None, decay=2)\n"
        "  spot(at=(0,-4,5), look_at=(0,0,1), cone_deg=45, blend=.4, power=60)\n"
        "  area(at=(0,-4,4), look_at=(0,0,1), size=(2,1), shape='rect'|'disk', power=60)\n"
        "  make_light(kind, ...) / light_from_dict({...}) / light.to_dict()\n"
        "  kelvin_to_rgb/kelvin_to_linear_rgb/kelvin_to_hex(3200); presets: "
        + ", ".join(sorted(KELVIN_PRESETS)) + "\n"
        "  ShadowParams.quality('off'|'low'|'medium'|'high'|'ultra')\n"
        "    .renderer_kwargs() -> Renderer(shadow_size=..); .render_kwargs() -> shadows=..\n"
        "  WorldSpec(path='studio.hdr', strength=1, rotation_deg=0) / world_preset(name)\n"
        f"    world presets: {', '.join(sorted(WORLD_PRESETS))}\n"
        f"  light_rig(name, target=(0,0,1), scale=4); rigs: {', '.join(RIGS)}\n"
        "  rig.add('point', at=..).sun(..); rig.irradiance_at(point, normal)\n"
        "  rig.apply_to_scene(scene) -> report (Core renders sun+world only;\n"
        "    HDRI world renders via pathtrace.Scene(world=...); point/spot/area\n"
        "    render via multilight.install_multilight(renderer, rig, shadows=True))\n"
        "  Units metres, Z-up. Power: sun ~2, point/spot/area tens (1/d^2).\n"
        "  Breadth: diffuse/glossy/transmission/volume_factor, light_group,\n"
        "    exposure stops, IESProfile.from_file/preset, GoboPattern, area\n"
        "    square/ellipse/is_portal/two_sided, NishitaSky, LightAnimation,\n"
        "    ShadowParams(strength, filter_type, cascades/cascade_fade)"
    )
