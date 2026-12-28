"""Wave10 lights: Nishita-style sky, IES photometric lights, gobo spots.

    from sky_lights import NishitaSky, IESLight, GoboSpot, ies_preset

    sky = NishitaSky(sun_elevation_deg=35, sun_azimuth_deg=210, dust=1.5)
    sky.radiance((0, 0, 1))                 # linear RGB toward zenith
    env = sky.to_environment(size=(256, 128))   # textures.EnvironmentTexture
    # -> pathtrace.Scene(environment=env) lights/backgrounds from it for real

    lamp = IESLight(profile=ies_preset("downlight"), position=(0, 0, 3),
                    target=(0, 0, 0), power=800)   # power = peak candela scale
    lamp.irradiance_at((0.5, 0, 0), normal=(0, 0, 1))

    real = IESLight.from_file("fixture.ies", position=(0, 0, 3), target=(0, 0, 0))
    gobo = GoboSpot(pattern="window", position=(0, -4, 4), target=(0, 0, 0),
                    cone_deg=50, power=120, rotation_deg=15)
    gobo.factor((0, 0, 0))                  # 0..1 mask at a point
    gobo.irradiance_at((0, 0, 0), normal=(0, 0, 1))

Honest scope: the sky is a Nishita-*style* single-scattering approximation
(Rayleigh + Mie/Henyey-Greenstein + ozone absorption + Kasten-Young air
mass, Blender-like sun/air/dust/ozone knobs), not Blender's exact Nishita
coefficients / multiple scattering (so dust whitens and dims
rather than brightening the horizon as real haze does). IES parsing is real LM-63 (TILT=NONE;
TILT=INCLUDE raises). IES/gobo irradiance is exact analytic maths like
lights.py; they are NOT yet wired into the multilight GL shader (light
freeze) -- the sky IS renderable today via to_environment() + pathtrace.
Stdlib only. Metres, Z-up, linear RGB.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace as _dc_replace

try:  # flat-module layout (proofs/tests) and package layout both work
    from lights import resolve_color, WorldSpec
except ImportError:  # pragma: no cover
    from .lights import resolve_color, WorldSpec

__all__ = ["NishitaSky", "IESProfile", "IESLight", "ies_preset", "IES_PRESETS",
           "GoboSpot", "GOBO_PATTERNS", "cheat_sheet"]


# ------------------------------------------------------------------ helpers
def _vec(v, name):
    try:
        x, y, z = (float(a) for a in v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {v!r}. "
                         f"Example: {name}=(0, 0, 3).") from None
    if not all(math.isfinite(a) for a in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {v!r}.")
    return (x, y, z)


def _num(v, name, lo=None, hi=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {v!r}.") from None
    if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name} must be finite"
                         + (f" >= {lo}" if lo is not None else "")
                         + (f" <= {hi}" if hi is not None else "") + f", got {v!r}.")
    return v


def _sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def _dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def _cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                          a[0]*b[1]-a[1]*b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length, got {a!r}.")
    return (a[0]/n, a[1]/n, a[2]/n)


def _smoothstep(e0, e1, x):
    if e0 == e1:
        return 1.0 if x >= e1 else 0.0
    t = min(1.0, max(0.0, (x-e0)/(e1-e0)))
    return t*t*(3-2*t)


def _frame(axis, roll_deg=0.0):
    """(right, up) perpendicular to unit axis; roll rotates the pair."""
    hint = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.95 else (0.0, 1.0, 0.0)
    right = _unit(_cross(axis, hint))
    up = _cross(right, axis)
    if roll_deg:
        r = math.radians(roll_deg)
        c, s = math.cos(r), math.sin(r)
        right, up = (tuple(right[i]*c + up[i]*s for i in range(3)),
                     tuple(up[i]*c - right[i]*s for i in range(3)))
    return right, up


def _aim(position, target, direction, kind):
    if direction is not None:
        return _unit(_vec(direction, f"{kind} direction"), f"{kind} direction"), None
    tgt = _vec(target if target is not None else (0, 0, 0), f"{kind} target")
    if _len(_sub(tgt, position)) < 1e-9:
        raise ValueError(f"{kind} target equals its position; move one of them.")
    return _unit(_sub(tgt, position)), tgt


# --------------------------------------------------------------- Nishita sky
# Vertical Rayleigh optical depth (sea level, RGB ~650/550/450nm) and ozone
# (Chappuis band, mostly green/orange) -- standard textbook magnitudes.
_TAU_RAYLEIGH = (0.032, 0.095, 0.300)
_TAU_OZONE = (0.002, 0.011, 0.004)


def _air_mass(mu):
    """Kasten-Young relative optical air mass for cos(zenith)=mu."""
    zen_deg = math.degrees(math.acos(max(-1.0, min(1.0, mu))))
    if zen_deg >= 96.0:
        return 40.0
    return 1.0 / (mu + 0.50572 * max(96.07995 - zen_deg, 0.1) ** -1.6364)


@dataclass(frozen=True)
class NishitaSky:
    """Physical-ish sky (Blender Sky Texture knobs, single scattering).

    sun_elevation_deg / sun_azimuth_deg: azimuth 0=+X, 90=+Y (lights.py
    convention). air/dust/ozone are density multipliers (Blender defaults
    ~1); altitude_m thins the air; sun_intensity scales everything,
    sun_disc=False removes the disc (keep it for lighting-only envs if a
    separate SunLight provides shadows).
    """
    sun_elevation_deg: float = 35.0
    sun_azimuth_deg: float = 225.0
    altitude_m: float = 0.0
    air: float = 1.0
    dust: float = 1.0
    ozone: float = 1.0
    sun_intensity: float = 1.0
    sun_disc: bool = True
    sun_angular_diameter_deg: float = 0.53
    ground_albedo: tuple = (0.35, 0.33, 0.30)
    name: str = "nishita"

    def __post_init__(self):
        for f, lo, hi in (("sun_elevation_deg", -18, 90), ("altitude_m", 0, 20000),
                          ("air", 0, 10), ("dust", 0, 20), ("ozone", 0, 10),
                          ("sun_intensity", 0, None),
                          ("sun_angular_diameter_deg", 0.05, 10)):
            object.__setattr__(self, f, _num(getattr(self, f), f, lo, hi))
        object.__setattr__(self, "sun_azimuth_deg",
                           _num(self.sun_azimuth_deg, "sun_azimuth_deg") % 360)
        alb = _vec(self.ground_albedo, "ground_albedo")
        if any(not 0 <= c <= 1 for c in alb):
            raise ValueError(f"ground_albedo channels must be 0..1, got {alb!r}.")
        object.__setattr__(self, "ground_albedo", alb)

    @classmethod
    def at_time(cls, hour=12.0, **kw):
        """Rough day arc (same convention as SunLight.at_time)."""
        h = _num(hour, "hour", 0, 24)
        frac = (h - 6.0) / 12.0
        elev = math.sin(math.pi * min(1.0, max(0.0, frac))) * 65.0
        if h < 6 or h > 18:
            elev = -8.0
        return cls(sun_elevation_deg=max(elev, -8.0),
                   sun_azimuth_deg=180.0 * frac, **kw)

    @property
    def sun_direction(self):
        a, e = math.radians(self.sun_azimuth_deg), math.radians(self.sun_elevation_deg)
        return (math.cos(a)*math.cos(e), math.sin(a)*math.cos(e), math.sin(e))

    def _taus(self):
        thin = math.exp(-self.altitude_m / 8000.0)
        tau_r = tuple(t * self.air * thin for t in _TAU_RAYLEIGH)
        # Mie: weakly blue-weighted (Angstrom ~1.3), ~0.10 vertical at dust=1
        tau_m = tuple(0.10 * self.dust * thin * w for w in (0.85, 1.0, 1.18))
        tau_o = tuple(t * self.ozone * thin for t in _TAU_OZONE)
        return tau_r, tau_m, tau_o

    def sun_transmittance(self):
        """Direct-sun colour after atmospheric extinction (sunset = red)."""
        tau_r, tau_m, tau_o = self._taus()
        m = _air_mass(self.sun_direction[2])
        return tuple(math.exp(-(tau_r[i]+tau_m[i]+tau_o[i]) * m) for i in range(3))

    def radiance(self, direction):
        """Linear RGB radiance looking along ``direction`` (Z-up)."""
        v = _unit(_vec(direction, "direction"))
        sun = self.sun_direction
        tau_r, tau_m, tau_o = self._taus()
        tau = tuple(tau_r[i]+tau_m[i]+tau_o[i] for i in range(3))
        # Scattering happens mid-atmosphere: effective sun air mass is
        # compressed, else the sunset zenith turns red (it stays blue).
        m_sun = 1.0 + (_air_mass(sun[2]) - 1.0) * 0.35
        day = _smoothstep(-12.0, 2.0, self.sun_elevation_deg) ** 1.5
        cos_t = max(-1.0, min(1.0, _dot(v, sun)))
        phase_r = 3.0/(16.0*math.pi) * (1.0 + cos_t*cos_t)
        g = 0.65
        # Cap the Mie forward peak: uncapped HG makes a huge white blob
        # around the sun at this single-scattering fidelity.
        phase_m = min(0.25, (1-g*g) / (4*math.pi * (1+g*g-2*g*cos_t) ** 1.5))
        m_view = _air_mass(max(v[2], -0.02))
        scale = 18.0 * self.sun_intensity * day
        out = []
        for i in range(3):
            scat = tau_r[i]*phase_r + 0.35*tau_m[i]*phase_m
            # (1-exp(-c*tau*m_view)) saturates at the horizon -> pale and
            # bright; at zenith blue saturates first -> blue-dominant.
            inscatter = scat / max(tau[i], 1e-6) \
                * (1.0 - math.exp(-1.6*tau[i]*m_view)) \
                * math.exp(-0.35*tau[i]*m_sun)
            out.append(scale * inscatter)
        if v[2] < 0.02:  # ground hemisphere, blended at the horizon
            t = _smoothstep(0.02, -0.12, v[2])
            amb = 0.35 * self.sun_intensity * day \
                * max(0.05, self.sun_transmittance()[1])
            for i in range(3):
                ground = self.ground_albedo[i] * amb * 2.2
                out[i] = out[i]*(1-t) + ground*t
        if self.sun_disc and self.sun_elevation_deg > -0.5 and v[2] > 0:
            cos_disc = math.cos(math.radians(self.sun_angular_diameter_deg/2))
            if cos_t > cos_disc:
                edge = _smoothstep(cos_disc, cos_disc + (1-cos_disc)*0.35, cos_t)
                trans = self.sun_transmittance()
                for i in range(3):
                    out[i] += 160.0 * self.sun_intensity * trans[i] * edge
        return tuple(max(0.0, c) for c in out)

    def zenith_rgb(self):
        return self.radiance((0, 0, 1))

    def horizon_rgb(self, azimuth_deg=None):
        a = math.radians(self.sun_azimuth_deg if azimuth_deg is None
                         else azimuth_deg)
        return self.radiance((math.cos(a), math.sin(a), 0.01))

    def to_environment(self, size=(256, 128)):
        """textures.EnvironmentTexture (equirect, row 0 = zenith).

        Feed straight to pathtrace: Scene(environment=sky.to_environment()).
        Importance sampling then draws sun/sky directions for real.
        """
        try:
            import textures as _tex
        except ImportError:  # pragma: no cover
            from . import textures as _tex
        w, h = int(size[0]), int(size[1])
        if w < 8 or h < 4:
            raise ValueError(f"environment size too small: {size!r}, use (256, 128).")
        # A real 0.53deg disc falls between equirect pixels and vanishes
        # from the env (and its importance sampling): widen it to ~1.4 px.
        sky = self
        min_disc = 1.4 * 360.0 / w
        if self.sun_disc and self.sun_angular_diameter_deg < min_disc:
            sky = _dc_replace(self, sun_angular_diameter_deg=min_disc)
        px = []
        for y in range(h):
            lat = (0.5 - (y+0.5)/h) * math.pi
            for x in range(w):
                phi = ((x+0.5)/w - 0.5) * math.tau
                px.append(sky.radiance((math.cos(lat)*math.cos(phi),
                                         math.cos(lat)*math.sin(phi),
                                         math.sin(lat))))
        return _tex.EnvironmentTexture(w, h, px, name=self.name,
                                       source="procedural:nishita")

    def to_world_spec(self, strength=1.0):
        """lights.WorldSpec approximation (Core ambient/fog path)."""
        return WorldSpec(name=self.name, strength=strength,
                         horizon=tuple(min(c, 1.5) for c in self.horizon_rgb()),
                         zenith=tuple(min(c, 1.5) for c in self.zenith_rgb()),
                         ground=self.ground_albedo)

    def to_dict(self):
        return dict(type="nishita_sky", name=self.name,
                    sun_elevation_deg=self.sun_elevation_deg,
                    sun_azimuth_deg=self.sun_azimuth_deg,
                    altitude_m=self.altitude_m, air=self.air, dust=self.dust, ozone=self.ozone,
                    sun_intensity=self.sun_intensity, sun_disc=self.sun_disc,
                    sun_angular_diameter_deg=self.sun_angular_diameter_deg,
                    ground_albedo=list(self.ground_albedo))

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        data = {k: v for k, v in dict(data).items()
                if k != "type"}
        return cls(**data)


# --------------------------------------------------------------------- IES
@dataclass(frozen=True)
class IESProfile:
    """Photometric candela distribution. theta = angle from the light's
    axis (0 = straight ahead/down for a downlight), phi = around it.
    candela[phi_index][theta_index], before ``multiplier``."""
    vertical_angles: tuple      # theta, degrees, ascending
    horizontal_angles: tuple    # phi, degrees, ascending
    candela: tuple              # tuple of rows, one per horizontal angle
    multiplier: float = 1.0
    lumens: float = -1.0        # -1 = absolute photometry
    watts: float = 0.0
    name: str = "ies"

    def __post_init__(self):
        va = tuple(_num(a, "vertical angle", 0, 180) for a in self.vertical_angles)
        ha = tuple(_num(a, "horizontal angle", 0, 360) for a in self.horizontal_angles)
        if len(va) < 2 or list(va) != sorted(va) or len(set(va)) != len(va):
            raise ValueError(f"vertical_angles must ascend uniquely, got {va!r}.")
        if not ha or list(ha) != sorted(ha):
            raise ValueError(f"horizontal_angles must ascend, got {ha!r}.")
        rows = tuple(tuple(_num(c, "candela", 0) for c in row)
                     for row in self.candela)
        if len(rows) != len(ha) or any(len(r) != len(va) for r in rows):
            raise ValueError(f"candela must be {len(ha)} rows x {len(va)} values, "
                             f"got {[len(r) for r in rows]}.")
        object.__setattr__(self, "vertical_angles", va)
        object.__setattr__(self, "horizontal_angles", ha)
        object.__setattr__(self, "candela", rows)
        object.__setattr__(self, "multiplier", _num(self.multiplier, "multiplier", 0))

    @property
    def peak_candela(self):
        return max(max(r) for r in self.candela) * self.multiplier

    def _phi_map(self, phi):
        """Fold phi into the stored range using LM-63 symmetry rules."""
        ha = self.horizontal_angles
        phi %= 360.0
        if len(ha) == 1:
            return ha[0]
        top = ha[-1]
        if top <= 90.0 + 1e-9:        # quadrant symmetry
            phi %= 180.0
            if phi > 90.0:
                phi = 180.0 - phi
        elif top <= 180.0 + 1e-9:     # bilateral symmetry
            if phi > 180.0:
                phi = 360.0 - phi
        return min(max(phi, ha[0]), top)

    @staticmethod
    def _interp(xs, ys, x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs)-1
        while hi - lo > 1:
            mid = (lo+hi)//2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        t = (x - xs[lo]) / (xs[hi] - xs[lo])
        return ys[lo] + (ys[hi]-ys[lo]) * t

    def intensity(self, theta_deg, phi_deg=0.0):
        """Candela in direction (theta from axis, phi around it)."""
        theta = _num(theta_deg, "theta_deg", 0, 180)
        if theta > self.vertical_angles[-1]:
            return 0.0     # fixture emits nothing beyond its last angle
        phi = self._phi_map(_num(phi_deg, "phi_deg"))
        ha = self.horizontal_angles
        if len(ha) == 1:
            row = self.candela[0]
            return self._interp(self.vertical_angles, row, theta) * self.multiplier
        # bilinear: interpolate theta in the two bracketing phi rows
        if phi <= ha[0]:
            rows = [(self.candela[0], 1.0)]
        elif phi >= ha[-1]:
            rows = [(self.candela[-1], 1.0)]
        else:
            lo = max(i for i in range(len(ha)-1) if ha[i] <= phi)
            t = (phi - ha[lo]) / (ha[lo+1] - ha[lo])
            rows = [(self.candela[lo], 1-t), (self.candela[lo+1], t)]
        return sum(w * self._interp(self.vertical_angles, r, theta)
                   for r, w in rows) * self.multiplier

    def total_flux_lumens(self, theta_steps=180, phi_steps=72):
        """Numeric integral of intensity over the sphere (lumens)."""
        total = 0.0
        dtheta = math.pi / theta_steps
        for i in range(theta_steps):
            theta = (i+0.5) * 180.0/theta_steps
            ring = sum(self.intensity(theta, j*360.0/phi_steps)
                       for j in range(phi_steps)) / phi_steps
            total += ring * math.sin(math.radians(theta)) * dtheta
        return total * math.tau

    def beam_angle_deg(self, fraction=0.5):
        """Full angle where intensity falls to ``fraction`` of peak (phi=0)."""
        peak = self.intensity(0.0)
        if peak <= 0:
            peak = self.peak_candela
        theta = 0.0
        while theta < self.vertical_angles[-1]:
            if self.intensity(theta) < fraction * peak:
                return 2.0 * theta
            theta += 0.5
        return 2.0 * self.vertical_angles[-1]

    @classmethod
    def from_text(cls, text, name="ies"):
        """Parse IES LM-63 text (TILT=NONE). Keywords before TILT= ignored
        except [LUMINAIRE]/[TEST] naming."""
        lines = str(text).splitlines()
        tilt_at = None
        label = name
        for i, line in enumerate(lines):
            s = line.strip()
            if s.upper().startswith("[LUMINAIRE]") or s.upper().startswith("[TEST]"):
                label = s.split("]", 1)[1].strip() or label
            if s.upper().startswith("TILT="):
                tilt = s.split("=", 1)[1].strip().upper()
                if tilt != "NONE":
                    raise ValueError(f"IES TILT={tilt} not supported (only "
                                     "TILT=NONE); re-export the fixture file.")
                tilt_at = i
                break
        if tilt_at is None:
            raise ValueError("Not an IES file: no TILT= line found.")
        try:
            nums = [float(tok) for tok in
                    " ".join(lines[tilt_at+1:]).replace(",", " ").split()]
        except ValueError as exc:
            raise ValueError(f"Bad numeric data in IES file: {exc}") from exc
        if len(nums) < 13:
            raise ValueError(f"IES data too short: {len(nums)} numbers.")
        (_lamps, lumens, multiplier, n_vert, n_horiz, _ptype, _units,
         _w, _l, _h, _ballast, _future, watts) = nums[:13]
        n_vert, n_horiz = int(n_vert), int(n_horiz)
        need = 13 + n_vert + n_horiz + n_vert*n_horiz
        if n_vert < 2 or n_horiz < 1 or len(nums) < need:
            raise ValueError(f"IES declares {n_vert}x{n_horiz} candela grid "
                             f"({need} numbers) but file has {len(nums)}.")
        va = nums[13:13+n_vert]
        ha = nums[13+n_vert:13+n_vert+n_horiz]
        grid = nums[13+n_vert+n_horiz:need]
        rows = tuple(tuple(grid[r*n_vert:(r+1)*n_vert]) for r in range(n_horiz))
        return cls(vertical_angles=tuple(va), horizontal_angles=tuple(ha),
                   candela=rows, multiplier=multiplier, lumens=lumens,
                   watts=watts, name=label)

    @classmethod
    def from_file(cls, path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            return cls.from_text(fh.read(), name=str(path).rsplit("/", 1)[-1])

    @classmethod
    def from_function(cls, fn, name="custom", theta_max=180.0, step=5.0):
        """Sample fn(theta_deg, phi_deg)->candela into a profile. Rotational
        if fn ignores phi is NOT assumed; phi planes every 15 deg."""
        va = tuple(i*step for i in range(int(theta_max/step)+1))
        ha = tuple(float(i*15) for i in range(25))  # 0..360
        rows = tuple(tuple(max(0.0, float(fn(t, p))) for t in va) for p in ha)
        return cls(vertical_angles=va, horizontal_angles=ha, candela=rows,
                   name=name)

    def to_dict(self):
        return dict(name=self.name, vertical_angles=list(self.vertical_angles),
                    horizontal_angles=list(self.horizontal_angles),
                    candela=[list(r) for r in self.candela],
                    multiplier=self.multiplier, lumens=self.lumens,
                    watts=self.watts)

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        if isinstance(data, str):
            return ies_preset(data)
        return cls(**dict(data))


def _rotational(fn, name, theta_max=90.0):
    va = tuple(float(i*5) for i in range(int(theta_max/5)+1))
    return IESProfile(vertical_angles=va, horizontal_angles=(0.0,),
                      candela=(tuple(max(0.0, fn(t)) for t in va),), name=name)


IES_PRESETS = ("downlight", "narrow_spot", "wide_flood", "wallwasher",
               "batwing", "isotropic", "uplight")


def ies_preset(name="downlight"):
    """Built-in candela shapes, peak-normalised to 1.0 candela (scale with
    IESLight power=). Shapes are analytic, not a real fixture file."""
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key == "downlight":
        return _peak_normalised(_rotational(lambda t: math.cos(math.radians(t))**1.6, key))
    if key == "narrow_spot":
        return _peak_normalised(_rotational(lambda t: math.exp(-(t/14.0)**2), key, 60))
    if key == "wide_flood":
        return _peak_normalised(_rotational(lambda t: math.cos(math.radians(t))**0.6, key))
    if key == "isotropic":
        return _peak_normalised(_rotational(lambda t: 1.0, key, 180))
    if key == "uplight":
        return _peak_normalised(_rotational(lambda t: 0.0 if t < 90 else
                           math.sin(math.radians(t-90))**1.5, key, 180))
    if key == "batwing":  # peak off-axis (~45 deg), dip straight down
        return _peak_normalised(_rotational(lambda t: (0.45 + 0.85*math.sin(math.radians(t))**2)
                           * math.cos(math.radians(t))**0.7, key))
    if key == "wallwasher":  # asymmetric: throws toward phi=0
        def wallwasher(t, p):
            if t > 90:
                return 0.0
            # Asymmetry fades in with theta: at theta=0 every phi is the
            # same direction, so intensity must not depend on phi there.
            asym = min(1.0, t / 30.0)
            throw = 0.3 + 0.7 * (0.5 + 0.5 * math.cos(math.radians(p)))
            return (math.cos(math.radians(t)) ** 1.2
                    * (1.0 - asym + asym * throw)
                    * (0.4 + 0.6 * math.sin(math.radians(t))))
        return _peak_normalised(IESProfile.from_function(
            wallwasher, name=key, theta_max=90.0))
    raise ValueError(f"Unknown IES preset '{name}'. Valid: {', '.join(IES_PRESETS)}.")


def _peak_normalised(profile):
    peak = profile.peak_candela
    if peak <= 0 or abs(peak-1.0) < 1e-9:
        return profile
    return IESProfile(profile.vertical_angles, profile.horizontal_angles,
                      tuple(tuple(c/peak for c in row) for row in profile.candela),
                      name=profile.name)


@dataclass(frozen=True)
class IESLight:
    """A fixture with a real candela distribution.

    power scales the profile: irradiance = power * I(theta,phi)/peak
    / d^2 * cos(receive), so power reads as peak candela. Pass
    power=None to use the file's own candela values as-is.
    Aim with target= or direction= (axis = theta 0). roll_deg rotates phi.
    """
    profile: object = "downlight"     # IESProfile | preset name | dict
    name: str = "ies"
    power: object = 800.0
    position: tuple = (0.0, 0.0, 3.0)
    target: object = (0.0, 0.0, 0.0)
    direction: object = None
    roll_deg: float = 0.0
    color: object = None
    kelvin: object = None
    enabled: bool = True

    kind = "ies"

    def __post_init__(self):
        object.__setattr__(self, "profile", IESProfile.from_dict(self.profile))
        object.__setattr__(self, "position", _vec(self.position, "ies position"))
        if self.power is not None:
            object.__setattr__(self, "power", _num(self.power, "ies power", 0))
        object.__setattr__(self, "roll_deg", _num(self.roll_deg, "roll_deg"))
        axis, tgt = _aim(self.position, self.target, self.direction, "ies")
        object.__setattr__(self, "direction", axis)
        object.__setattr__(self, "target", tgt)
        resolve_color(self.color, self.kelvin)

    @classmethod
    def from_file(cls, path, **kw):
        return cls(profile=IESProfile.from_file(path), **kw)

    @property
    def rgb(self):
        return resolve_color(self.color, self.kelvin)

    def angles_to(self, point):
        """(theta_deg, phi_deg, distance) of a point in fixture space."""
        rel = _sub(_vec(point, "point"), self.position)
        d = _len(rel)
        if d < 1e-12:
            return 0.0, 0.0, 0.0
        u = tuple(c/d for c in rel)
        theta = math.degrees(math.acos(max(-1.0, min(1.0, _dot(u, self.direction)))))
        right, up = _frame(self.direction, self.roll_deg)
        # phi=0 is the 'up' side of the fixture (forward throw for a
        # wallwasher aimed down-forward); roll_deg rotates it.
        phi = math.degrees(math.atan2(_dot(u, right), _dot(u, up))) % 360.0
        return theta, phi, d

    def candela_toward(self, point):
        theta, phi, _d = self.angles_to(point)
        i = self.profile.intensity(theta, phi)
        if self.power is not None and self.profile.peak_candela > 0:
            i *= self.power / self.profile.peak_candela
        return i

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        if not self.enabled:
            return (0.0, 0.0, 0.0)
        point = _vec(point, "point")
        _t, _p, d = self.angles_to(point)
        amount = self.candela_toward(point) / max(d, 0.05) ** 2
        if normal is not None and d > 1e-12:
            to_light = _unit(_sub(self.position, point))
            amount *= max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"),
                                    to_light))
        return tuple(c*amount for c in self.rgb)

    def to_dict(self):
        return dict(type="ies", name=self.name, power=self.power,
                    position=list(self.position),
                    target=list(self.target) if self.target else None,
                    direction=list(self.direction), roll_deg=self.roll_deg,
                    color=list(self.color) if isinstance(self.color, (list, tuple))
                    else self.color, kelvin=self.kelvin, enabled=self.enabled,
                    profile=self.profile.to_dict())

    @classmethod
    def from_dict(cls, data):
        data = {k: v for k, v in dict(data).items() if k != "type"}
        if data.get("direction") and data.get("target"):
            data.pop("direction")
        return cls(**data)


# -------------------------------------------------------------------- gobo
GOBO_PATTERNS = ("blinds", "window", "leaves", "dots", "stripes",
                 "checker", "ring", "bars")


def _leaf_blobs(seed=7, count=26):
    rng = random.Random(seed)
    return tuple((rng.uniform(-1, 1), rng.uniform(-1, 1),
                  rng.uniform(0.08, 0.20)) for _ in range(count))


@dataclass(frozen=True)
class GoboSpot:
    """Spotlight through a stencil (gobo / cookie).

    pattern: blinds|window|leaves|dots|stripes|checker|ring|bars, a grid
    (list of rows of 0..1, row 0 = top), or callable(u, v)->0..1 with
    u,v in -1..1 across the cone. rotation_deg spins the stencil,
    scale zooms it (smaller = bigger features), softness blurs edges.
    power/cone/blend match lights.SpotLight semantics.
    """
    pattern: object = "window"
    name: str = "gobo"
    power: float = 120.0
    position: tuple = (0.0, -4.0, 4.0)
    target: object = (0.0, 0.0, 0.0)
    direction: object = None
    cone_deg: float = 50.0
    blend: float = 0.25
    rotation_deg: float = 0.0
    scale: float = 1.0
    softness: float = 0.06
    color: object = None
    kelvin: object = None
    enabled: bool = True
    seed: int = 7
    _blobs: tuple = field(default=(), repr=False, compare=False)

    kind = "gobo"

    def __post_init__(self):
        object.__setattr__(self, "position", _vec(self.position, "gobo position"))
        object.__setattr__(self, "power", _num(self.power, "gobo power", 0))
        object.__setattr__(self, "cone_deg", _num(self.cone_deg, "cone_deg", 1, 179))
        object.__setattr__(self, "blend", _num(self.blend, "blend", 0, 1))
        object.__setattr__(self, "scale", _num(self.scale, "scale", 0.05, 20))
        object.__setattr__(self, "softness", _num(self.softness, "softness", 0, 1))
        object.__setattr__(self, "rotation_deg", _num(self.rotation_deg, "rotation_deg"))
        axis, tgt = _aim(self.position, self.target, self.direction, "gobo")
        object.__setattr__(self, "direction", axis)
        object.__setattr__(self, "target", tgt)
        resolve_color(self.color, self.kelvin)
        pat = self.pattern
        if isinstance(pat, str):
            key = pat.strip().lower()
            if key not in GOBO_PATTERNS:
                raise ValueError(f"Unknown gobo pattern '{pat}'. "
                                 f"Valid: {', '.join(GOBO_PATTERNS)}, a grid, "
                                 "or callable(u, v).")
            object.__setattr__(self, "pattern", key)
            if key == "leaves":
                object.__setattr__(self, "_blobs", _leaf_blobs(self.seed))
        elif callable(pat):
            pass
        elif isinstance(pat, (list, tuple)):
            rows = tuple(tuple(_num(c, "gobo grid value", 0, 1) for c in row)
                         for row in pat)
            if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
                raise ValueError("gobo grid must be rectangular rows of 0..1.")
            object.__setattr__(self, "pattern", rows)
        else:
            raise ValueError(f"gobo pattern must be a name/grid/callable, got {pat!r}.")

    @property
    def rgb(self):
        return resolve_color(self.color, self.kelvin)

    def _pattern_value(self, u, v):
        """Stencil transmission 0..1 at cone coords u,v in -1..1."""
        s = max(self.softness, 1e-4)
        pat = self.pattern
        if callable(pat):
            return min(1.0, max(0.0, float(pat(u, v))))
        if isinstance(pat, tuple):  # grid, bilinear; outside = dark
            if abs(u) > 1 or abs(v) > 1:
                return 0.0
            rows, cols = len(pat), len(pat[0])
            x = (u+1)/2*(cols-1)
            y = (1-v)/2*(rows-1)
            x0, y0 = int(math.floor(x)), int(math.floor(y))
            x1, y1 = min(x0+1, cols-1), min(y0+1, rows-1)
            fx, fy = x-x0, y-y0
            return (pat[y0][x0]*(1-fx)*(1-fy) + pat[y0][x1]*fx*(1-fy)
                    + pat[y1][x0]*(1-fx)*fy + pat[y1][x1]*fx*fy)
        if pat in ("blinds", "stripes"):
            coord = v if pat == "blinds" else u
            f = (coord*3.0 + 0.5) % 1.0     # bright for f < duty
            duty = 0.55 if pat == "blinds" else 0.5
            return 1.0 - _smoothstep(duty-s, duty+s, f) \
                + _smoothstep(1.0-s, 1.0, f)
        if pat == "bars":        # jail bars: dark verticals on bright
            f = abs((u*2.5 + 0.5) % 1.0 - 0.5)
            return _smoothstep(0.10-s, 0.10+s, f)
        if pat == "window":      # bright panes, dark cross + frame
            bar = min(abs(u), abs(v))
            frame = 1.0 - max(abs(u), abs(v))
            return _smoothstep(0.055-s, 0.055+s, bar) \
                * _smoothstep(0.03-s, 0.03+s, frame)
        if pat == "checker":
            cx, cy = math.floor((u+1)*2), math.floor((v+1)*2)
            edge = min(abs((u+1)*2 % 1 - 0.5), abs((v+1)*2 % 1 - 0.5))
            base = 1.0 if (cx+cy) % 2 == 0 else 0.0
            return base*_smoothstep(0.5-s*2, 0.5, edge) + \
                (1-base)*(1-_smoothstep(0.5-s*2, 0.5, edge)) \
                if edge > 0.5-s*2 else base
        if pat == "dots":
            gx, gy = (u*2.5) % 1.0 - 0.5, (v*2.5) % 1.0 - 0.5
            return 1.0 - _smoothstep(0.22-s, 0.22+s, math.hypot(gx, gy))
        if pat == "ring":
            return 1.0 - _smoothstep(0.10-s, 0.10+s, abs(math.hypot(u, v)-0.55))
        if pat == "leaves":      # dappled light through foliage
            cover = 0.0
            for bx, by, br in self._blobs:
                d = math.hypot(u-bx, v-by)
                cover = max(cover, 1.0-_smoothstep(br-s, br+s, d))
            return 0.18 + 0.82*(1.0-cover)
        raise AssertionError(pat)

    def uv_at(self, point):
        """Cone coords (u, v, r) of a point; r>1 is outside the cone."""
        rel = _sub(_vec(point, "point"), self.position)
        axial = _dot(rel, self.direction)
        if axial <= 1e-9:
            return 0.0, 0.0, 9.9
        right, up = _frame(self.direction)
        tan_half = math.tan(math.radians(self.cone_deg/2))
        u = _dot(rel, right)/axial/tan_half
        v = _dot(rel, up)/axial/tan_half
        return u, v, math.hypot(u, v)

    def factor(self, point):
        """0..1 stencil x cone-edge transmission toward a point."""
        u, v, r = self.uv_at(point)
        if r > 1.0:
            return 0.0
        edge = 1.0 - _smoothstep(1.0-self.blend, 1.0, r) if self.blend else 1.0
        rot = math.radians(self.rotation_deg)
        c, s = math.cos(rot), math.sin(rot)
        ru = (u*c - v*s) * self.scale
        rv = (u*s + v*c) * self.scale
        return edge * self._pattern_value(ru, rv)

    def irradiance_at(self, point=(0, 0, 0), normal=None):
        if not self.enabled:
            return (0.0, 0.0, 0.0)
        point = _vec(point, "point")
        d = _len(_sub(self.position, point))
        amount = self.power / max(d, 0.05) ** 2 * self.factor(point)
        if normal is not None and d > 1e-12:
            to_light = _unit(_sub(self.position, point))
            amount *= max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"),
                                    to_light))
        return tuple(c*amount for c in self.rgb)

    def to_dict(self):
        pat = self.pattern
        return dict(type="gobo", name=self.name, power=self.power,
                    position=list(self.position),
                    target=list(self.target) if self.target else None,
                    direction=list(self.direction), cone_deg=self.cone_deg,
                    blend=self.blend, rotation_deg=self.rotation_deg,
                    scale=self.scale, softness=self.softness,
                    color=list(self.color) if isinstance(self.color, (list, tuple))
                    else self.color, kelvin=self.kelvin, enabled=self.enabled,
                    seed=self.seed,
                    pattern=[list(r) for r in pat] if isinstance(pat, tuple)
                    else pat if isinstance(pat, str) else "callable")

    @classmethod
    def from_dict(cls, data):
        data = {k: v for k, v in dict(data).items() if k != "type"}
        if data.get("pattern") == "callable":
            raise ValueError("callable gobo patterns do not serialise; "
                             "pass the callable again.")
        if data.get("direction") and data.get("target"):
            data.pop("direction")
        return cls(**data)


def cheat_sheet():
    return (
        "ashen_easy wave10 sky/IES/gobo cheat sheet\n"
        "  NishitaSky(sun_elevation_deg=35, sun_azimuth_deg=225, air=1, dust=1,\n"
        "             ozone=1, altitude_m=0, sun_intensity=1, sun_disc=True)\n"
        "    .radiance(dir) .sun_direction .sun_transmittance() .at_time(hour)\n"
        "    .to_environment((256,128)) -> pathtrace.Scene(environment=env)\n"
        "    .to_world_spec() / .to_dict() / NishitaSky.from_dict(d)\n"
        f"  ies_preset(name): {', '.join(IES_PRESETS)} (peak = 1 candela)\n"
        "  IESProfile.from_file('fixture.ies') / .from_text(s) / .from_function(f)\n"
        "    .intensity(theta_deg, phi_deg) .total_flux_lumens() .beam_angle_deg()\n"
        "  IESLight(profile, position=(0,0,3), target=(0,0,0), power=800, kelvin=3000)\n"
        "    power = peak candela (None = file candela as-is); .irradiance_at(p, n)\n"
        f"  GoboSpot(pattern, position=, target=, cone_deg=50, power=120, rotation_deg=0,\n"
        f"           scale=1, softness=.06); patterns: {', '.join(GOBO_PATTERNS)}\n"
        "           or grid rows 0..1 or callable(u, v); .factor(p) .irradiance_at(p, n)\n"
        "  Limits: sky = single-scattering approximation; IES TILT=NONE only;\n"
        "  IES/gobo analytic + multilight GL (baked factor textures)."
    )
