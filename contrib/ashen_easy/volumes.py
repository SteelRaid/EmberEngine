"""Easy fog / smoke / fire density-field volumes for Ashen (Z-up).

A small voxel grid holding two fields -- ``density`` (how much stuff is
there, dimensionless, 0 = clear air) and ``temperature`` (kelvin, drives
buoyancy and fire colour) -- stepped with semi-Lagrangian advection,
explicit diffusion, dissipation and cooling.  For an AI (or human)
directing a shot, not a Blender/Mantaflow replacement::

    from volumes import fire, smoke, fog, make_volume

    camp = fire()                          # preset, emitter included
    camp.prewarm(2.0)                      # simulate 2 s before the shot
    for _ in range(24):
        camp.step(1 / 24)
    sprites = camp.sprites(threshold=0.05) # [{position, scale, color, alpha}]
    hit = camp.march(camera_pos, view_dir) # opacity + emitted colour on a ray

    mist = fog(size=(40, 40, 6), density=0.5, height=2.0, wind=(0.4, 0, 0))
    custom = make_volume("smoke", resolution=(20, 20, 24), seed=3)

Presets: ``fog``/``mist``/``ground_fog``, ``smoke``/``chimney_smoke``,
``fire``/``campfire``/``explosion`` (see ``PRESETS``).  Deterministic:
same seed + same dt sequence => identical fields.  Flat lists, default
grid 24x24x16 (9,216 cells, ~150 KB for both fields); numpy (an Ashen
Core dependency) accelerates stepping when importable, with a pure
stdlib fallback for small grids.

Honest limits: this module has no pressure projection -- velocity is
analytic (wind +
buoyancy from temperature + seeded sinusoidal turbulence), so this
looks like drifting fog, rising smoke and licking flame, but it will
not roll up into proper mushroom clouds or interact with colliders.
For the real incompressible solver (MAC grid, pressure projection,
production 128^3 preset) use ``fluid_volume.PressureFluid``.
Density is one combined field: in a fire, hot dense cells read as
flame and cooled dense cells read as smoke (that is how ``color``
decides), there is no separate fuel/soot chemistry.  Keep grids small
(<= 131,072 cells enforced); this is a shot-dressing tool, not CFD.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

try:  # numpy is an accelerator, not a requirement (Ashen Core pins it)
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only without numpy
    _np = None

__all__ = [
    "Volume", "DensityField", "Emitter", "MarchResult", "Stats",
    "PRESETS", "make_volume", "fog", "mist", "ground_fog",
    "smoke", "chimney_smoke", "fire", "campfire", "explosion",
    "shade", "HAS_NUMPY", "marching_cubes", "smooth_mesh",
    "volume_boolean",
]

HAS_NUMPY = _np is not None

Vec = tuple  # (x, y, z) floats, Z up, metres / seconds / kelvin

_MAX_CELLS = 131_072
_AMBIENT = 293.15


# ---------------------------------------------------------------- helpers
def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _num(value, name, lo=None, hi=None):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _smoothstep(t):
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def shade(density, temperature, tint=(1.0, 1.0, 1.0), ambient=_AMBIENT):
    """RGB (0..1) for a cell: tinted grey when cold, blackbody ramp when hot.

    Cold smoke/fog is ``tint`` darkened a little by density; above
    ~700 K the colour runs dull red -> orange -> yellow-white, so a
    fire preset needs no separate flame material.
    """
    tint = tuple(_clamp(float(c), 0.0, 1.0) for c in _vec(tint, "tint"))
    heat = _clamp((float(temperature) - 650.0) / 850.0, 0.0, 1.0)
    if heat <= 0.0:
        shade_down = 1.0 - 0.35 * _clamp(float(density), 0.0, 1.5) / 1.5
        return tuple(c * shade_down for c in tint)
    # Piecewise blackbody-ish ramp through (r, g, b) stops.
    stops = ((0.25, 0.02, 0.0), (0.85, 0.18, 0.02),
             (1.0, 0.55, 0.08), (1.0, 0.92, 0.55))
    pos = heat * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    f = pos - i
    hot = tuple(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f
                for c in range(3))
    # Blend in from the cold tint so the flame edge is not a hard cut.
    blend = _smoothstep(heat / 0.25)
    cold = tuple(c * 0.55 for c in tint)
    return tuple(cold[c] + (hot[c] - cold[c]) * blend for c in range(3))


@dataclass(frozen=True)
class Emitter:
    """A persistent spherical source. ``rate`` is density/second at centre."""
    position: Vec
    radius: float = 0.5
    rate: float = 1.0
    temperature: float = _AMBIENT

    def __post_init__(self):
        object.__setattr__(self, "position", _vec(self.position, "position"))
        object.__setattr__(self, "radius", _num(self.radius, "radius", lo=1e-6))
        object.__setattr__(self, "rate", _num(self.rate, "rate", lo=0.0))
        object.__setattr__(self, "temperature",
                           _num(self.temperature, "temperature", lo=0.0))


@dataclass(frozen=True)
class MarchResult:
    opacity: float        # 1 - transmittance along the ray, 0..1
    transmittance: float  # fraction of background light that gets through
    color: Vec            # emitted/scattered RGB accumulated on the ray
    distance: float       # metres actually marched inside the volume


@dataclass(frozen=True)
class Stats:
    cells: int
    filled: int           # cells with density > 0.01
    total_density: float  # sum over cells (divide by cells for the mean)
    mean_density: float
    max_density: float
    max_temperature: float
    centroid: Vec         # density-weighted centre, world space


# ---------------------------------------------------------------- volume
class Volume:
    """A density + temperature voxel field in a world-space box.

    ``size`` is the box extent in metres, ``origin`` its minimum corner,
    ``resolution`` the cell counts.  Parameters (per second unless noted):
    ``diffusion`` spreads density/heat to neighbours (m^2/s),
    ``dissipation`` fades density, ``cooling`` relaxes temperature to
    ``ambient``, ``buoyancy`` is upward acceleration scale for hot cells
    (velocity gain ~ buoyancy * (T-ambient)/ambient), ``wind`` is a
    constant drift, ``turbulence`` the amplitude (m/s) of seeded
    sinusoidal swirl, ``extinction`` scales opacity in :meth:`march`.
    ``boundary="open"`` lets density leave the box; ``"closed"`` keeps
    it in (right for a fog bank filling the whole box).
    """

    def __init__(self, size=(6.0, 6.0, 4.0), resolution=(24, 24, 16),
                 origin=None, *, tint=(0.75, 0.78, 0.82),
                 diffusion=0.02, dissipation=0.05, cooling=0.4,
                 buoyancy=2.5, wind=(0.0, 0.0, 0.0), turbulence=0.15,
                 extinction=1.6, ambient=_AMBIENT, max_density=3.0,
                 boundary="open", seed=0):
        self.size = _vec(size, "size")
        if any(s <= 0 for s in self.size):
            raise ValueError(f"size must be positive, got {size!r}")
        try:
            res = tuple(int(r) for r in resolution)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"resolution must be three ints, got {resolution!r}") from exc
        if len(res) != 3 or any(r < 2 or r > 96 for r in res):
            raise ValueError(f"resolution axes must be 2..96, got {resolution!r}")
        if res[0] * res[1] * res[2] > _MAX_CELLS:
            raise ValueError(
                f"resolution {res} is {res[0] * res[1] * res[2]} cells; "
                f"keep it <= {_MAX_CELLS} (small grid, low RAM)")
        self.resolution = res
        # Default: centred on x/y, sitting on z=0 -- where shots usually are.
        self.origin = (_vec(origin, "origin") if origin is not None
                       else (-self.size[0] / 2, -self.size[1] / 2, 0.0))
        self.tint = tuple(_clamp(c, 0.0, 1.0) for c in _vec(tint, "tint"))
        self.diffusion = _num(diffusion, "diffusion", lo=0.0)
        self.dissipation = _num(dissipation, "dissipation", lo=0.0)
        self.cooling = _num(cooling, "cooling", lo=0.0)
        self.buoyancy = _num(buoyancy, "buoyancy")
        self.wind = _vec(wind, "wind")
        self.turbulence = _num(turbulence, "turbulence", lo=0.0)
        self.extinction = _num(extinction, "extinction", lo=0.0)
        self.ambient = _num(ambient, "ambient", lo=0.0)
        self.max_density = _num(max_density, "max_density", lo=1e-6)
        if boundary not in ("open", "closed"):
            raise ValueError(f"boundary must be 'open' or 'closed', got {boundary!r}")
        self.boundary = boundary
        self.seed = int(seed)
        rng = random.Random(self.seed)
        self._phases = tuple(rng.uniform(0.0, math.tau) for _ in range(6))
        self.cell = tuple(self.size[i] / res[i] for i in range(3))
        self._centers = tuple(
            [self.origin[i] + (j + 0.5) * self.cell[i] for j in range(res[i])]
            for i in range(3))
        n = res[0] * res[1] * res[2]
        self.density = [0.0] * n
        self.temperature = [self.ambient] * n
        self._density2 = [0.0] * n
        self._temperature2 = [self.ambient] * n
        self.emitters = []        # list[Emitter]
        self._emitter_cells = []  # parallel: [(index, falloff weight), ...]
        self.time = 0.0

    # -- basic access ---------------------------------------------------
    def __repr__(self):
        s = self.stats()
        return (f"Volume(res={self.resolution}, size={self.size}, "
                f"t={self.time:.2f}s, filled={s.filled}/{s.cells}, "
                f"max_density={s.max_density:.2f}, "
                f"max_temp={s.max_temperature:.0f}K)")

    def index(self, i, j, k):
        nx, ny, nz = self.resolution
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            raise IndexError(f"cell {(i, j, k)} outside resolution {self.resolution}")
        return (k * ny + j) * nx + i

    def cell_center(self, i, j, k):
        self.index(i, j, k)  # bounds check
        return (self._centers[0][i], self._centers[1][j], self._centers[2][k])

    def clear(self):
        """Empty the field (emitters and clock are kept)."""
        self.density = [0.0] * len(self.density)
        self.temperature = [self.ambient] * len(self.temperature)
        return self

    def reset(self):
        self.clear()
        self.time = 0.0
        return self

    # -- sources ----------------------------------------------------------
    def _sphere_cells(self, position, radius):
        """[(index, smooth falloff 0..1)] for cells within ``radius``."""
        nx, ny, nz = self.resolution
        out = []
        lo = [max(0, int((position[a] - radius - self.origin[a]) / self.cell[a]))
              for a in range(3)]
        hi = [min(self.resolution[a] - 1,
                  int((position[a] + radius - self.origin[a]) / self.cell[a]))
              for a in range(3)]
        for k in range(lo[2], hi[2] + 1):
            dz = self._centers[2][k] - position[2]
            for j in range(lo[1], hi[1] + 1):
                dy = self._centers[1][j] - position[1]
                base = (k * ny + j) * nx
                for i in range(lo[0], hi[0] + 1):
                    dx = self._centers[0][i] - position[0]
                    d = math.sqrt(dx * dx + dy * dy + dz * dz) / radius
                    if d < 1.0:
                        out.append((base + i, _smoothstep(1.0 - d)))
        return out

    def add_emitter(self, position, radius=0.5, rate=1.0, temperature=None):
        """Add a persistent source; returns the :class:`Emitter`."""
        emitter = Emitter(position, radius, rate,
                          self.ambient if temperature is None else temperature)
        self.emitters.append(emitter)
        self._emitter_cells.append(
            self._sphere_cells(emitter.position, emitter.radius))
        return emitter

    def puff(self, position, radius=0.6, density=1.0, temperature=None):
        """One-shot injection of a soft sphere (a smoke burst, a blast)."""
        position = _vec(position, "position")
        radius = _num(radius, "radius", lo=1e-6)
        density = _num(density, "density", lo=0.0)
        temp = self.ambient if temperature is None else _num(
            temperature, "temperature", lo=0.0)
        for idx, w in self._sphere_cells(position, radius):
            add = density * w
            old = self.density[idx]
            self.density[idx] = min(self.max_density, old + add)
            if old + add > 1e-9:  # density-weighted temperature mix
                self.temperature[idx] = (
                    (self.temperature[idx] * old + temp * add) / (old + add))
        return self

    def fill(self, density=0.4, temperature=None):
        """Fill the whole box uniformly (a fog bank / room haze)."""
        density = _num(density, "density", lo=0.0)
        temp = self.ambient if temperature is None else _num(
            temperature, "temperature", lo=0.0)
        self.density = [min(self.max_density, density)] * len(self.density)
        self.temperature = [temp] * len(self.temperature)
        return self

    def fill_fog(self, density=0.6, height=1.5, falloff=1.0, noise=0.35):
        """Ground-hugging fog: dense below ``height``, thinning above it.

        ``noise`` (0..1) breaks the layer up with seeded lumps so it does
        not read as a flat slab.  Heights are world z.
        """
        density = _num(density, "density", lo=0.0)
        height = _num(height, "height")
        falloff = _num(falloff, "falloff", lo=1e-6)
        noise = _num(noise, "noise", lo=0.0, hi=1.0)
        p = self._phases
        nx, ny, nz = self.resolution
        for k in range(nz):
            z = self._centers[2][k]
            layer = density / (1.0 + math.exp((z - height) / falloff))
            for j in range(ny):
                y = self._centers[1][j]
                base = (k * ny + j) * nx
                for i in range(nx):
                    x = self._centers[0][i]
                    lump = 0.5 + 0.5 * math.sin(
                        0.55 * x + p[0] + 1.7 * math.sin(0.4 * y + p[1])) * math.cos(
                        0.5 * y + p[2] + 1.3 * math.sin(0.45 * x + p[3]))
                    self.density[base + i] = min(
                        self.max_density,
                        layer * (1.0 - noise + 2.0 * noise * lump))
                    self.temperature[base + i] = self.ambient
        return self

    # -- simulation -------------------------------------------------------
    def step(self, dt, substeps=None):
        """Advance ``dt`` seconds.  Large ``dt`` auto-substeps (<= 1/20 s
        each, at most 60) so a 1 s step stays stable instead of exploding."""
        dt = _num(dt, "dt", lo=0.0)
        if dt == 0.0:
            return self
        if substeps is None:
            substeps = min(60, max(1, math.ceil(dt / 0.05)))
        substeps = int(substeps)
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        h = dt / substeps
        if _np is not None and len(self.density) >= 512:
            self._step_numpy(h, substeps)
        else:
            for _ in range(substeps):
                self._advect(h)
                self._emit(h)
                self._diffuse_and_decay(h)
                self.time += h
        return self

    def _step_numpy(self, dt, substeps):
        """Vectorised twin of _emit/_advect/_diffuse_and_decay.

        Same equations; results agree to float rounding, not bit-for-bit
        with the pure-Python path.  Fields stay plain lists outside here.
        """
        np = _np
        nx, ny, nz = self.resolution
        shape = (nz, ny, nx)
        dens = np.asarray(self.density, dtype=np.float64).reshape(shape)
        temp = np.asarray(self.temperature, dtype=np.float64).reshape(shape)
        if getattr(self, "_np_coords", None) is None:
            zs, ys, xs = np.meshgrid(self._centers[2], self._centers[1],
                                     self._centers[0], indexing="ij")
            self._np_coords = (xs, ys, zs)
        xs, ys, zs = self._np_coords
        emitters = []
        for emitter, cells in zip(self.emitters, self._emitter_cells):
            if cells:
                emitters.append((emitter,
                                 np.array([c[0] for c in cells]),
                                 np.array([c[1] for c in cells])))
        wx, wy, wz = self.wind
        buoy, turb, ambient = self.buoyancy, self.turbulence, self.ambient
        closed = self.boundary == "closed"
        p = self._phases
        h_min = min(self.cell)
        blend = min(0.9, 6.0 * self.diffusion * dt / (h_min * h_min)) \
            if self.diffusion else 0.0
        fade = math.exp(-self.dissipation * dt)
        cool = math.exp(-self.cooling * dt)
        for _ in range(substeps):
            if wx or wy or wz or buoy or turb:
                t = self.time
                vx = np.full(shape, wx)
                vy = np.full(shape, wy)
                vz = np.full(shape, wz)
                if buoy:
                    hot = temp.copy()
                    hot[1:] = np.maximum(hot[1:], temp[:-1])
                    hot[2:] = np.maximum(hot[2:], temp[:-2])
                    present = dens.copy()
                    present[1:] = np.maximum(present[1:], dens[:-1])
                    vz = vz + buoy * np.minimum(1.2, (hot - ambient) / ambient) \
                        * np.minimum(1.0, present + 0.25)
                if turb:
                    vx = vx + turb * np.sin(1.6 * ys + 0.9 * zs + p[0] + 1.3 * t)
                    vy = vy + turb * np.sin(1.6 * zs + 0.9 * xs + p[1] + 1.1 * t)
                    vz = vz + 0.6 * turb * np.sin(
                        1.6 * xs + 0.9 * ys + p[2] + 1.7 * t)
                gx = (xs - vx * dt - self.origin[0]) / self.cell[0] - 0.5
                gy = (ys - vy * dt - self.origin[1]) / self.cell[1] - 0.5
                gz = (zs - vz * dt - self.origin[2]) / self.cell[2] - 0.5
                if closed:
                    gx = np.clip(gx, 0.0, nx - 1.0)
                    gy = np.clip(gy, 0.0, ny - 1.0)
                    gz = np.clip(gz, 0.0, nz - 1.0)
                    inside = None
                else:
                    inside = ((-0.5 <= gx) & (gx <= nx - 0.5)
                              & (-0.5 <= gy) & (gy <= ny - 0.5)
                              & (-0.5 <= gz) & (gz <= nz - 0.5))
                i0 = np.clip(np.floor(gx).astype(np.int64), 0, nx - 2)
                j0 = np.clip(np.floor(gy).astype(np.int64), 0, ny - 2)
                k0 = np.clip(np.floor(gz).astype(np.int64), 0, nz - 2)
                fx = np.clip(gx - i0, 0.0, 1.0)
                fy = np.clip(gy - j0, 0.0, 1.0)
                fz = np.clip(gz - k0, 0.0, 1.0)
                new_d = np.zeros(shape)
                new_t = np.zeros(shape)
                for dk in (0, 1):
                    wz_ = fz if dk else 1.0 - fz
                    for dj in (0, 1):
                        wy_ = (fy if dj else 1.0 - fy) * wz_
                        for di in (0, 1):
                            w = wy_ * (fx if di else 1.0 - fx)
                            new_d += w * dens[k0 + dk, j0 + dj, i0 + di]
                            new_t += w * temp[k0 + dk, j0 + dj, i0 + di]
                if inside is not None:
                    new_d = np.where(inside, new_d, 0.0)
                    new_t = np.where(inside, new_t, ambient)
                dens, temp = new_d, new_t
            flat_d, flat_t = dens.ravel(), temp.ravel()
            for emitter, idx, weights in emitters:
                add = emitter.rate * dt * weights
                old = flat_d[idx]
                new = old + add
                flat_d[idx] = np.minimum(self.max_density, new)
                flat_t[idx] = np.where(
                    new > 1e-9,
                    (flat_t[idx] * old + emitter.temperature * add)
                    / np.maximum(new, 1e-12),
                    flat_t[idx])
            if blend:
                if closed:
                    pd = np.pad(dens, 1, mode="edge")
                    pt = np.pad(temp, 1, mode="edge")
                else:
                    pd = np.pad(dens, 1, mode="constant")
                    pt = np.pad(temp, 1, mode="constant",
                                constant_values=ambient)
                nd = (pd[1:-1, 1:-1, :-2] + pd[1:-1, 1:-1, 2:]
                      + pd[1:-1, :-2, 1:-1] + pd[1:-1, 2:, 1:-1]
                      + pd[:-2, 1:-1, 1:-1] + pd[2:, 1:-1, 1:-1])
                nt = (pt[1:-1, 1:-1, :-2] + pt[1:-1, 1:-1, 2:]
                      + pt[1:-1, :-2, 1:-1] + pt[1:-1, 2:, 1:-1]
                      + pt[:-2, 1:-1, 1:-1] + pt[2:, 1:-1, 1:-1])
                dens = dens + blend * (nd / 6.0 - dens)
                temp = temp + blend * (nt / 6.0 - temp)
            dens = np.clip(dens * fade, 0.0, self.max_density)
            temp = ambient + (temp - ambient) * cool
            self.time += dt
        self.density = dens.ravel().tolist()
        self.temperature = temp.ravel().tolist()

    def prewarm(self, seconds, fps=24):
        """Simulate ahead so frame one already has developed smoke/fire."""
        seconds = _num(seconds, "seconds", lo=0.0)
        fps = _num(fps, "fps", lo=1e-6)
        for _ in range(int(round(seconds * fps))):
            self.step(1.0 / fps)
        return self

    def _emit(self, dt):
        for emitter, cells in zip(self.emitters, self._emitter_cells):
            add_rate = emitter.rate * dt
            for idx, w in cells:
                add = add_rate * w
                old = self.density[idx]
                new = old + add
                self.density[idx] = min(self.max_density, new)
                if new > 1e-9:
                    self.temperature[idx] = (
                        (self.temperature[idx] * old
                         + emitter.temperature * add) / new)

    def _advect(self, dt):
        wx, wy, wz = self.wind
        buoy, turb = self.buoyancy, self.turbulence
        if wx == wy == wz == 0.0 and buoy == 0.0 and turb == 0.0:
            return
        nx, ny, nz = self.resolution
        ox, oy, oz = self.origin
        inv = (1.0 / self.cell[0], 1.0 / self.cell[1], 1.0 / self.cell[2])
        dens, temp = self.density, self.temperature
        out_d, out_t = self._density2, self._temperature2
        ambient, closed = self.ambient, self.boundary == "closed"
        p, t = self._phases, self.time
        xs, ys, zs = self._centers
        for k in range(nz):
            z = zs[k]
            for j in range(ny):
                y = ys[j]
                base = (k * ny + j) * nx
                for i in range(nx):
                    idx = base + i
                    x = xs[i]
                    vx, vy, vz = wx, wy, wz
                    if buoy:
                        # Hot gas rises; read heat from below too, or the
                        # cold cell above a plume never pulls smoke up.
                        plane = nx * ny
                        hot = temp[idx]
                        present = dens[idx]
                        if k > 0:
                            hot = max(hot, temp[idx - plane])
                            present = max(present, dens[idx - plane])
                        if k > 1:
                            hot = max(hot, temp[idx - 2 * plane])
                        lift = min(1.2, (hot - ambient) / ambient)
                        vz += buoy * lift * min(1.0, present + 0.25)
                    if turb:
                        vx += turb * math.sin(1.6 * y + 0.9 * z + p[0] + 1.3 * t)
                        vy += turb * math.sin(1.6 * z + 0.9 * x + p[1] + 1.1 * t)
                        vz += 0.6 * turb * math.sin(1.6 * x + 0.9 * y + p[2] + 1.7 * t)
                    # Semi-Lagrangian backtrace, in cell-centre coordinates.
                    gx = (x - vx * dt - ox) * inv[0] - 0.5
                    gy = (y - vy * dt - oy) * inv[1] - 0.5
                    gz = (z - vz * dt - oz) * inv[2] - 0.5
                    if closed:
                        gx = _clamp(gx, 0.0, nx - 1.0)
                        gy = _clamp(gy, 0.0, ny - 1.0)
                        gz = _clamp(gz, 0.0, nz - 1.0)
                    elif not (-0.5 <= gx <= nx - 0.5 and -0.5 <= gy <= ny - 0.5
                              and -0.5 <= gz <= nz - 0.5):
                        out_d[idx] = 0.0
                        out_t[idx] = ambient
                        continue
                    i0 = int(math.floor(gx)); j0 = int(math.floor(gy))
                    k0 = int(math.floor(gz))
                    fx = gx - i0; fy = gy - j0; fz = gz - k0
                    # Clamp the stencil; weights still fade to the edge.
                    i0c = _clamp(i0, 0, nx - 2) if nx > 1 else 0
                    j0c = _clamp(j0, 0, ny - 2) if ny > 1 else 0
                    k0c = _clamp(k0, 0, nz - 2) if nz > 1 else 0
                    if i0 != i0c:
                        fx = _clamp(gx - i0c, 0.0, 1.0)
                    if j0 != j0c:
                        fy = _clamp(gy - j0c, 0.0, 1.0)
                    if k0 != k0c:
                        fz = _clamp(gz - k0c, 0.0, 1.0)
                    d_val = 0.0
                    t_val = 0.0
                    for dk in (0, 1):
                        wz_ = fz if dk else 1.0 - fz
                        if wz_ == 0.0:
                            continue
                        for dj in (0, 1):
                            wy_ = (fy if dj else 1.0 - fy) * wz_
                            if wy_ == 0.0:
                                continue
                            row = ((k0c + dk) * ny + (j0c + dj)) * nx + i0c
                            w0 = wy_ * (1.0 - fx)
                            w1 = wy_ * fx
                            d_val += dens[row] * w0 + dens[row + 1] * w1
                            t_val += temp[row] * w0 + temp[row + 1] * w1
                    out_d[idx] = d_val
                    out_t[idx] = t_val
        self.density, self._density2 = out_d, dens
        self.temperature, self._temperature2 = out_t, temp

    def _diffuse_and_decay(self, dt):
        nx, ny, nz = self.resolution
        h = min(self.cell)
        # Blend factor toward the 6-neighbour average; capped < 1 so the
        # explicit step is a convex mix (stable, never negative).
        blend = min(0.9, 6.0 * self.diffusion * dt / (h * h)) \
            if self.diffusion else 0.0
        fade = math.exp(-self.dissipation * dt)
        cool = math.exp(-self.cooling * dt)
        ambient, closed = self.ambient, self.boundary == "closed"
        dens, temp = self.density, self.temperature
        out_d, out_t = self._density2, self._temperature2
        max_d = self.max_density
        plane = nx * ny
        for k in range(nz):
            for j in range(ny):
                base = (k * ny + j) * nx
                for i in range(nx):
                    idx = base + i
                    d = dens[idx]
                    tv = temp[idx]
                    if blend:
                        # Neighbour sum; outside is 0 (open) or self (closed).
                        nd = nt = 0.0
                        if i > 0:
                            nd += dens[idx - 1]; nt += temp[idx - 1]
                        elif closed:
                            nd += d; nt += tv
                        else:
                            nt += ambient
                        if i < nx - 1:
                            nd += dens[idx + 1]; nt += temp[idx + 1]
                        elif closed:
                            nd += d; nt += tv
                        else:
                            nt += ambient
                        if j > 0:
                            nd += dens[idx - nx]; nt += temp[idx - nx]
                        elif closed:
                            nd += d; nt += tv
                        else:
                            nt += ambient
                        if j < ny - 1:
                            nd += dens[idx + nx]; nt += temp[idx + nx]
                        elif closed:
                            nd += d; nt += tv
                        else:
                            nt += ambient
                        if k > 0:
                            nd += dens[idx - plane]; nt += temp[idx - plane]
                        elif closed:
                            nd += d; nt += tv
                        else:
                            nt += ambient
                        if k < nz - 1:
                            nd += dens[idx + plane]; nt += temp[idx + plane]
                        elif closed:
                            nd += d; nt += tv
                        else:
                            nt += ambient
                        d += blend * (nd / 6.0 - d)
                        tv += blend * (nt / 6.0 - tv)
                    out_d[idx] = _clamp(d * fade, 0.0, max_d)
                    out_t[idx] = ambient + (tv - ambient) * cool
        self.density, self._density2 = out_d, dens
        self.temperature, self._temperature2 = out_t, temp

    # -- sampling / output --------------------------------------------------
    def _sample_field(self, field, position, outside):
        gx = (position[0] - self.origin[0]) / self.cell[0] - 0.5
        gy = (position[1] - self.origin[1]) / self.cell[1] - 0.5
        gz = (position[2] - self.origin[2]) / self.cell[2] - 0.5
        nx, ny, nz = self.resolution
        if self.boundary == "closed":
            gx = _clamp(gx, 0.0, nx - 1.0)
            gy = _clamp(gy, 0.0, ny - 1.0)
            gz = _clamp(gz, 0.0, nz - 1.0)
        elif not (-0.5 <= gx <= nx - 0.5 and -0.5 <= gy <= ny - 0.5
                  and -0.5 <= gz <= nz - 0.5):
            return outside
        i0 = _clamp(int(math.floor(gx)), 0, nx - 2)
        j0 = _clamp(int(math.floor(gy)), 0, ny - 2)
        k0 = _clamp(int(math.floor(gz)), 0, nz - 2)
        fx = _clamp(gx - i0, 0.0, 1.0)
        fy = _clamp(gy - j0, 0.0, 1.0)
        fz = _clamp(gz - k0, 0.0, 1.0)
        total = 0.0
        for dk in (0, 1):
            wz = fz if dk else 1.0 - fz
            for dj in (0, 1):
                wy = (fy if dj else 1.0 - fy) * wz
                row = ((k0 + dk) * ny + (j0 + dj)) * nx + i0
                total += wy * (field[row] * (1.0 - fx) + field[row + 1] * fx)
        return total

    def sample(self, position):
        """Trilinear density at a world position (0 outside an open box)."""
        return self._sample_field(self.density, _vec(position, "position"), 0.0)

    def sample_temperature(self, position):
        return self._sample_field(self.temperature,
                                  _vec(position, "position"), self.ambient)

    def color_at(self, position):
        pos = _vec(position, "position")
        return shade(self.sample(pos), self.sample_temperature(pos),
                     self.tint, self.ambient)

    def gradient(self, position):
        """Density gradient (per metre) -- point a sprite normal with it."""
        pos = _vec(position, "position")
        eps = min(self.cell) * 0.5
        out = []
        for axis in range(3):
            hi = list(pos); hi[axis] += eps
            lo = list(pos); lo[axis] -= eps
            out.append((self.sample(hi) - self.sample(lo)) / (2.0 * eps))
        return tuple(out)

    def stats(self):
        total = sum(self.density)
        filled = sum(1 for d in self.density if d > 0.01)
        if total > 1e-12:
            nx, ny, nz = self.resolution
            cx = cy = cz = 0.0
            idx = 0
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        d = self.density[idx]
                        if d:
                            cx += d * self._centers[0][i]
                            cy += d * self._centers[1][j]
                            cz += d * self._centers[2][k]
                        idx += 1
            centroid = (cx / total, cy / total, cz / total)
        else:
            centroid = tuple(self.origin[a] + self.size[a] / 2 for a in range(3))
        return Stats(cells=len(self.density), filled=filled,
                     total_density=total,
                     mean_density=total / len(self.density),
                     max_density=max(self.density) if self.density else 0.0,
                     max_temperature=max(self.temperature),
                     centroid=centroid)

    def points(self, threshold=0.05, max_points=2000):
        """[(x, y, z, density, temperature)] for cells above ``threshold``.

        Strided down deterministically if there are more than
        ``max_points`` -- feed these to instanced sprites/points.
        """
        threshold = _num(threshold, "threshold", lo=0.0)
        max_points = int(max_points)
        if max_points < 1:
            raise ValueError("max_points must be >= 1")
        nx, ny, nz = self.resolution
        hits = []
        idx = 0
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    d = self.density[idx]
                    if d > threshold:
                        hits.append((self._centers[0][i], self._centers[1][j],
                                     self._centers[2][k], d,
                                     self.temperature[idx]))
                    idx += 1
        if len(hits) > max_points:
            stride = len(hits) / max_points
            hits = [hits[int(n * stride)] for n in range(max_points)]
        return hits

    def sprites(self, threshold=0.05, max_points=2000):
        """Renderer-ready billboards: position/scale/color/alpha dicts."""
        base_scale = sum(self.cell) / 3.0
        out = []
        for x, y, z, d, temp in self.points(threshold, max_points):
            out.append({
                "position": (x, y, z),
                "scale": base_scale * (1.2 + min(d, 1.5)),
                "color": shade(d, temp, self.tint, self.ambient),
                "alpha": _clamp(1.0 - math.exp(-self.extinction * d
                                               * base_scale), 0.0, 1.0),
                "density": d,
                "temperature": temp,
            })
        return out

    def march(self, origin, direction, max_distance=None, step=None):
        """Integrate opacity/emission along a ray through the box.

        Returns :class:`MarchResult`; composite as
        ``background * transmittance + color``.
        """
        origin = _vec(origin, "origin")
        direction = _vec(direction, "direction")
        length = math.sqrt(sum(c * c for c in direction))
        if length < 1e-12:
            raise ValueError("direction must have nonzero length")
        direction = tuple(c / length for c in direction)
        # Slab intersection with the box.
        t_lo, t_hi = 0.0, math.inf
        for axis in range(3):
            lo = self.origin[axis]
            hi = lo + self.size[axis]
            if abs(direction[axis]) < 1e-12:
                if not lo <= origin[axis] <= hi:
                    return MarchResult(0.0, 1.0, (0.0, 0.0, 0.0), 0.0)
            else:
                t1 = (lo - origin[axis]) / direction[axis]
                t2 = (hi - origin[axis]) / direction[axis]
                t_lo = max(t_lo, min(t1, t2))
                t_hi = min(t_hi, max(t1, t2))
        if max_distance is not None:
            t_hi = min(t_hi, _num(max_distance, "max_distance", lo=0.0))
        if t_hi <= t_lo:
            return MarchResult(0.0, 1.0, (0.0, 0.0, 0.0), 0.0)
        step = min(self.cell) * 0.5 if step is None else _num(step, "step", lo=1e-6)
        transmittance = 1.0
        color = [0.0, 0.0, 0.0]
        t = t_lo + step * 0.5
        while t < t_hi and transmittance > 0.003:
            pos = tuple(origin[a] + direction[a] * t for a in range(3))
            d = self.sample(pos)
            if d > 1e-6:
                sigma = self.extinction * d
                absorb = 1.0 - math.exp(-sigma * step)
                rgb = shade(d, self.sample_temperature(pos),
                            self.tint, self.ambient)
                # Hot cells emit; cold cells scatter a dim version of tint.
                emit = _clamp((self.sample_temperature(pos) - 650.0) / 500.0,
                              0.0, 1.0)
                gain = transmittance * absorb * (0.25 + 1.6 * emit)
                for c in range(3):
                    color[c] += rgb[c] * gain
                transmittance *= 1.0 - absorb
            t += step
        return MarchResult(opacity=1.0 - transmittance,
                           transmittance=transmittance,
                           color=tuple(color), distance=t_hi - t_lo)

    def slice_z(self, z):
        """Density rows (y) of columns (x) at the layer nearest world ``z``."""
        z = _num(z, "z")
        nx, ny, nz = self.resolution
        k = _clamp(int((z - self.origin[2]) / self.cell[2]), 0, nz - 1)
        return [[self.density[(k * ny + j) * nx + i] for i in range(nx)]
                for j in range(ny)]

    def ascii_slice(self, z=None):
        """Quick text preview of a horizontal layer (top row = max y)."""
        if z is None:
            z = self.stats().centroid[2]
        chars = " .:-=+*#%@"
        rows = self.slice_z(z)
        peak = max((max(row) for row in rows), default=0.0) or 1.0
        return "\n".join(
            "".join(chars[min(len(chars) - 1, int(v / peak * len(chars)))]
                    for v in row)
            for row in reversed(rows))

    # -- grid editing (Blender Volume: crop / merge / projection) --------
    def content_bounds(self, threshold=0.05):
        """Tight cell bounds of density > threshold, or None if empty.

        Returns dict with ``min_cell``/``max_cell`` (inclusive),
        ``min_world``/``max_world`` (box corners) and ``cells`` count.
        Use it to shrink a sim cache / sprite export to what is visible.
        """
        threshold = _num(threshold, "threshold", lo=0.0)
        nx, ny, nz = self.resolution
        lo, hi, count = [nx, ny, nz], [-1, -1, -1], 0
        for k in range(nz):
            for j in range(ny):
                base = (k * ny + j) * nx
                for i in range(nx):
                    if self.density[base + i] > threshold:
                        count += 1
                        for a, v in enumerate((i, j, k)):
                            lo[a] = min(lo[a], v)
                            hi[a] = max(hi[a], v)
        if not count:
            return None
        return {"min_cell": tuple(lo), "max_cell": tuple(hi),
                "min_world": tuple(self.origin[a] + lo[a] * self.cell[a]
                                   for a in range(3)),
                "max_world": tuple(self.origin[a] + (hi[a] + 1) * self.cell[a]
                                   for a in range(3)),
                "cells": count, "threshold": threshold}

    def crop_to_content(self, threshold=0.05, margin_cells=1):
        """New smaller Volume holding only content (+margin); self intact.

        Cell size is preserved, origin/size shrink to the cropped box.
        Emitters inside the crop are carried over. Empty volume raises.
        """
        if not isinstance(margin_cells, int) or margin_cells < 0:
            raise ValueError(f"margin_cells must be int >= 0, got {margin_cells!r}")
        bounds = self.content_bounds(threshold)
        if bounds is None:
            raise ValueError("crop_to_content: no density above threshold")
        lo = tuple(max(0, bounds["min_cell"][a] - margin_cells) for a in range(3))
        hi = tuple(min(self.resolution[a] - 1,
                       bounds["max_cell"][a] + margin_cells) for a in range(3))
        res = tuple(max(2, hi[a] - lo[a] + 1) for a in range(3))
        origin = tuple(self.origin[a] + lo[a] * self.cell[a] for a in range(3))
        size = tuple(res[a] * self.cell[a] for a in range(3))
        out = Volume(size=size, resolution=res, origin=origin, tint=self.tint,
                     diffusion=self.diffusion, dissipation=self.dissipation,
                     cooling=self.cooling, buoyancy=self.buoyancy,
                     wind=self.wind, turbulence=self.turbulence,
                     extinction=self.extinction, ambient=self.ambient,
                     max_density=self.max_density, boundary=self.boundary,
                     seed=self.seed)
        out.time = self.time
        for k in range(res[2]):
            for j in range(res[1]):
                for i in range(res[0]):
                    src = self.index(min(lo[0] + i, hi[0]),
                                     min(lo[1] + j, hi[1]),
                                     min(lo[2] + k, hi[2]))
                    dst = out.index(i, j, k)
                    out.density[dst] = self.density[src]
                    out.temperature[dst] = self.temperature[src]
        top = tuple(origin[a] + size[a] for a in range(3))
        for e in self.emitters:
            if all(origin[a] <= e.position[a] <= top[a] for a in range(3)):
                out.add_emitter(e.position, e.radius, e.rate, e.temperature)
        return out

    def merge(self, other, mode="max", weight=0.5):
        """Combine another same-grid Volume into a new one (self intact).

        ``mode``: ``max`` (union), ``add`` (clamped to max_density),
        ``average`` (``weight`` of self + ``1-weight`` of other), or
        ``subtract`` (carve other out of self, floored at 0).
        Temperature follows whichever side wins / the same blend.
        """
        if not isinstance(other, Volume):
            raise TypeError(f"merge needs a Volume, got {type(other).__name__}")
        if other.resolution != self.resolution:
            raise ValueError(f"merge needs equal resolution, got "
                             f"{self.resolution} vs {other.resolution}")
        if mode not in ("max", "add", "average", "subtract"):
            raise ValueError(f"mode must be max/add/average/subtract, got {mode!r}")
        weight = _num(weight, "weight", lo=0.0, hi=1.0)
        out = Volume.from_dict(self.to_dict(include_data=False))
        out.time = max(self.time, other.time)
        for idx, (a, b) in enumerate(zip(self.density, other.density)):
            ta, tb = self.temperature[idx], other.temperature[idx]
            if mode == "max":
                d, t = (a, ta) if a >= b else (b, tb)
            elif mode == "add":
                d = min(self.max_density, a + b)
                t = (ta * a + tb * b) / (a + b) if a + b > 0 else ta
            elif mode == "average":
                d = weight * a + (1.0 - weight) * b
                t = weight * ta + (1.0 - weight) * tb
            else:
                d, t = max(0.0, a - b), ta
            out.density[idx], out.temperature[idx] = d, t
        return out

    def boolean(self, other, op="union"):
        """Volume boolean -> new Volume (self/other intact).

        Density semantics (fuzzy-set, exact on 0/1 fields):
        ``union``=max, ``intersection``=min,
        ``difference``=max(0, a-b) (carve other out of self),
        ``xor``=|a-b|.  Temperature follows the winning side
        (union/difference/xor: denser side; intersection: the
        limiting side), so a carved-away hot region leaves no heat.
        Same resolution required (resample/crop first if needed)."""
        if op not in ("union", "intersection", "difference", "xor"):
            raise ValueError(
                f"op must be union/intersection/difference/xor, got {op!r}")
        if not isinstance(other, Volume):
            raise TypeError(
                f"boolean needs a Volume, got {type(other).__name__}")
        if other.resolution != self.resolution:
            raise ValueError(
                f"boolean needs equal resolution, got "
                f"{self.resolution} vs {other.resolution}")
        out = Volume.from_dict(self.to_dict(include_data=False))
        out.time = max(self.time, other.time)
        for idx, (a, b) in enumerate(zip(self.density, other.density)):
            ta, tb = self.temperature[idx], other.temperature[idx]
            if op == "union":
                d, t = (a, ta) if a >= b else (b, tb)
            elif op == "intersection":
                d, t = (a, ta) if a <= b else (b, tb)
            elif op == "difference":
                d, t = max(0.0, a - b), ta
            else:  # xor
                d, t = abs(a - b), (ta if a >= b else tb)
            out.density[idx] = d
            out.temperature[idx] = t if d > 0 else out.ambient
        return out

    def to_mesh(self, iso=0.5, smooth=0):
        """Marching-cubes isosurface mesh of the density field.

        Returns a liquid_surface.Mesh (watertight when the iso
        surface does not touch the box; the field is zero-padded so
        it closes at the walls).  ``smooth`` = Taubin smoothing
        iterations (topology/watertightness preserved)."""
        return marching_cubes(self, iso=iso, smooth=smooth)

    def save_vdb(self, path, compression="zip+active_mask",
                 threshold=0.01):
        """Write density+temperature grids to one .vdb (vdb_io)."""
        from vdb_io import save_volume_vdb
        return save_volume_vdb(path, self, compression=compression,
                               threshold=threshold)

    @classmethod
    def load_vdb(cls, path):
        """Load a density[/temperature] .vdb back into a Volume."""
        from vdb_io import load_volume_vdb
        return load_volume_vdb(path)

    def slice_axis(self, axis="z", index=None):
        """Density plane perpendicular to axis 'x'/'y'/'z' (rows x cols).

        ``index`` is a cell index along that axis (default: middle).
        Generalises :meth:`slice_z` for side/front previews.
        """
        if axis not in ("x", "y", "z"):
            raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
        a = "xyz".index(axis)
        n = self.resolution[a]
        idx = n // 2 if index is None else int(index)
        if not 0 <= idx < n:
            raise IndexError(f"index {idx} outside axis {axis} size {n}")
        others = [b for b in range(3) if b != a]
        rows = []
        for r in range(self.resolution[others[1]]):
            row = []
            for c in range(self.resolution[others[0]]):
                cell = [0, 0, 0]
                cell[a], cell[others[0]], cell[others[1]] = idx, c, r
                row.append(self.density[self.index(*cell)])
            rows.append(row)
        return rows

    def projection(self, axis="z", mode="max"):
        """Collapse density along an axis: max (MIP) / mean / sum plane.

        The quick silhouette an agent checks before a full march/render:
        ``projection('y')`` is the side view, ``projection('z')`` top-down.
        """
        if axis not in ("x", "y", "z"):
            raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
        if mode not in ("max", "mean", "sum"):
            raise ValueError(f"mode must be max/mean/sum, got {mode!r}")
        a = "xyz".index(axis)
        planes = [self.slice_axis(axis, i) for i in range(self.resolution[a])]
        rows = []
        for r in range(len(planes[0])):
            row = []
            for c in range(len(planes[0][0])):
                vals = [p[r][c] for p in planes]
                row.append(max(vals) if mode == "max" else
                           sum(vals) if mode == "sum" else
                           sum(vals) / len(vals))
            rows.append(row)
        return rows

    def bake(self, duration, fps=24, threshold=0.05, max_points=1000):
        """Step and record sprite frames: [{time, sprites, stats}, ...]."""
        duration = _num(duration, "duration", lo=0.0)
        fps = _num(fps, "fps", lo=1e-6)
        frames = []
        for frame in range(int(round(duration * fps)) + 1):
            if frame:
                self.step(1.0 / fps)
            frames.append({"time": self.time,
                           "sprites": self.sprites(threshold, max_points),
                           "stats": self.stats()})
        return frames

    # -- serialisation ------------------------------------------------------
    def to_dict(self, include_data=True):
        data = {
            "size": list(self.size), "resolution": list(self.resolution),
            "origin": list(self.origin), "tint": list(self.tint),
            "diffusion": self.diffusion, "dissipation": self.dissipation,
            "cooling": self.cooling, "buoyancy": self.buoyancy,
            "wind": list(self.wind), "turbulence": self.turbulence,
            "extinction": self.extinction, "ambient": self.ambient,
            "max_density": self.max_density, "boundary": self.boundary,
            "seed": self.seed, "time": self.time,
            "emitters": [{"position": list(e.position), "radius": e.radius,
                          "rate": e.rate, "temperature": e.temperature}
                         for e in self.emitters],
        }
        if include_data:
            data["density"] = [round(d, 5) for d in self.density]
            data["temperature"] = [round(t, 2) for t in self.temperature]
        return data

    @classmethod
    def from_dict(cls, data):
        vol = cls(size=data["size"], resolution=data["resolution"],
                  origin=data["origin"], tint=data["tint"],
                  diffusion=data["diffusion"],
                  dissipation=data["dissipation"], cooling=data["cooling"],
                  buoyancy=data["buoyancy"], wind=data["wind"],
                  turbulence=data["turbulence"],
                  extinction=data["extinction"], ambient=data["ambient"],
                  max_density=data["max_density"], boundary=data["boundary"],
                  seed=data["seed"])
        vol.time = float(data.get("time", 0.0))
        for e in data.get("emitters", []):
            vol.add_emitter(e["position"], e["radius"], e["rate"],
                            e["temperature"])
        if "density" in data:
            if len(data["density"]) != len(vol.density):
                raise ValueError("density data does not match resolution")
            vol.density = [float(d) for d in data["density"]]
            vol.temperature = [float(t) for t in data["temperature"]]
        return vol


DensityField = Volume  # alias: it is a density field, after all


def volume_boolean(a, b, op="union"):
    """``a.boolean(b, op)`` as a free function (union/intersection/
    difference/xor)."""
    if not isinstance(a, Volume):
        raise TypeError(f"volume_boolean needs Volumes, got {type(a).__name__}")
    return a.boolean(b, op)


def smooth_mesh(mesh, iterations=2):
    """Taubin-smooth a marching-cubes mesh in place; returns it.

    Topology is untouched, so watertightness is preserved; volume
    change is measurable via mesh.volume() before/after."""
    iterations = int(iterations)
    if iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    if iterations:
        return mesh.smooth(iterations=iterations)
    return mesh


def marching_cubes(source, iso=0.5, smooth=0, origin=None, spacing=None):
    """Marching-cubes truth, wired: polygonise a Volume's density
    (or a raw (nz, ny, nx) field) at ``iso``.

    Delegates to liquid_surface.marching_cubes (the tested
    implementation: shared edge vertices, watertight, analytic
    sphere volume checked in tests) -- not a second copy.  For a
    Volume, node positions are cell centres and the field is
    zero-padded one cell so the surface closes at the box walls.
    ``smooth`` applies Taubin smoothing iterations after."""
    from liquid_surface import marching_cubes as _mc
    if isinstance(source, Volume):
        nx, ny, nz = source.resolution
        if _np is None:  # pragma: no cover - numpy is a core dep
            raise RuntimeError("marching_cubes needs numpy")
        field = _np.zeros((nz + 2, ny + 2, nx + 2), dtype=float)
        field[1:-1, 1:-1, 1:-1] = _np.asarray(
            source.density, dtype=float).reshape(nz, ny, nx)
        org = tuple(source.origin[a] - source.cell[a] / 2
                    for a in range(3)) if origin is None else origin
        spc = source.cell if spacing is None else spacing
        mesh = _mc(field, iso=float(iso), origin=org, spacing=spc)
    else:
        mesh = _mc(source, iso=float(iso),
                   origin=(0.0, 0.0, 0.0) if origin is None else origin,
                   spacing=(1.0, 1.0, 1.0) if spacing is None else spacing)
    return smooth_mesh(mesh, smooth)


# ---------------------------------------------------------------- presets
def fog(size=(40.0, 40.0, 8.0), resolution=(32, 32, 12), density=0.55,
        height=2.0, wind=(0.35, 0.0, 0.0), seed=0, **kw):
    """Drifting ground fog filling the box (closed boundary, barely fades)."""
    vol = Volume(size=size, resolution=resolution, tint=(0.82, 0.86, 0.9),
                 diffusion=0.06, dissipation=0.002, cooling=1.0, buoyancy=0.0,
                 wind=wind, turbulence=0.12, extinction=0.22,
                 boundary="closed", seed=seed, **kw)
    vol.fill_fog(density=density, height=height,
                 falloff=max(0.3, height * 0.45))
    return vol


def mist(**kw):
    """Thinner, higher fog -- morning haze rather than a pea-souper."""
    kw.setdefault("density", 0.28)
    kw.setdefault("height", 3.5)
    return fog(**kw)


def ground_fog(**kw):
    """Dense fog hugging the ground, clear above head height."""
    kw.setdefault("density", 0.9)
    kw.setdefault("height", 1.1)
    return fog(**kw)


def smoke(size=(5.0, 5.0, 7.0), resolution=(22, 22, 28),
          position=(0.0, 0.0, 0.4), radius=0.45, rate=3.6,
          temperature=620.0, wind=(0.25, 0.0, 0.0), seed=0, **kw):
    """A rising smoke column (warm at the source, cooling to grey)."""
    vol = Volume(size=size, resolution=resolution, tint=(0.32, 0.32, 0.34),
                 diffusion=0.006, dissipation=0.05, cooling=0.35,
                 buoyancy=5.0, wind=wind, turbulence=0.22, extinction=2.2,
                 boundary="open", seed=seed, **kw)
    vol.add_emitter(position, radius=radius, rate=rate, temperature=temperature)
    return vol


def chimney_smoke(**kw):
    """Taller, wind-bent, paler smoke for a rooftop chimney."""
    kw.setdefault("size", (7.0, 7.0, 10.0))
    kw.setdefault("resolution", (24, 24, 30))
    kw.setdefault("position", (0.0, 0.0, 0.3))
    kw.setdefault("radius", 0.35)
    kw.setdefault("rate", 2.8)
    kw.setdefault("temperature", 540.0)
    kw.setdefault("wind", (0.9, 0.15, 0.0))
    vol = smoke(**kw)
    vol.tint = (0.55, 0.56, 0.58)
    return vol


def fire(size=(3.2, 3.2, 4.5), resolution=(24, 24, 30),
         position=(0.0, 0.0, 0.35), radius=0.55, rate=6.0,
         temperature=1350.0, wind=(0.0, 0.0, 0.0), seed=0, **kw):
    """Flame at the base cooling into smoke as it rises (one field)."""
    vol = Volume(size=size, resolution=resolution, tint=(0.22, 0.2, 0.2),
                 diffusion=0.008, dissipation=0.28, cooling=0.9,
                 buoyancy=2.3, wind=wind, turbulence=0.3, extinction=2.6,
                 boundary="open", seed=seed, **kw)
    vol.add_emitter(position, radius=radius, rate=rate, temperature=temperature)
    return vol


def campfire(**kw):
    """Wider, lazier fire with a smoke emitter above the flames."""
    kw.setdefault("size", (4.0, 4.0, 5.5))
    kw.setdefault("position", (0.0, 0.0, 0.3))
    kw.setdefault("radius", 0.7)
    kw.setdefault("rate", 5.0)
    kw.setdefault("temperature", 1250.0)
    kw.setdefault("wind", (0.18, 0.0, 0.0))
    vol = fire(**kw)
    x, y, z = vol.emitters[0].position
    vol.add_emitter((x, y, z + 0.9), radius=0.55, rate=0.7, temperature=480.0)
    return vol


def explosion(size=(6.0, 6.0, 6.0), resolution=(26, 26, 26),
              position=(0.0, 0.0, 1.2), radius=1.1, density=2.2,
              temperature=1600.0, seed=0, **kw):
    """One hot blast puff, no emitter: expands, cools, fades to smoke."""
    vol = Volume(size=size, resolution=resolution, tint=(0.28, 0.26, 0.25),
                 diffusion=0.015, dissipation=0.08, cooling=1.1,
                 buoyancy=1.9, wind=(0.0, 0.0, 0.0), turbulence=0.45,
                 extinction=2.4, boundary="open", seed=seed, **kw)
    vol.puff(position, radius=radius, density=density, temperature=temperature)
    return vol


PRESETS = {
    "fog": fog, "mist": mist, "ground_fog": ground_fog,
    "smoke": smoke, "chimney_smoke": chimney_smoke,
    "fire": fire, "campfire": campfire, "explosion": explosion,
}


def _make_volume_from_preset(preset="smoke", **kw):
    """Preset by name, kwargs pass through (unvalidated; the public
    ``make_volume`` below is the validated wave27 wrapper)."""
    try:
        factory = PRESETS[preset]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown volume preset {preset!r}; choose from {sorted(PRESETS)}"
        ) from None
    return factory(**kw)


# ================================================================ wave26
# Area 12 remaining rows: explicit density/temperature sampling names
# and the unified sim cache (bake frames dict, dict roundtrip,
# clear/reset, deterministic seed, large-step cap, compression).
Volume.density_at = Volume.sample
"""Trilinear fog/smoke density at a world position (alias of sample)."""
Volume.temperature_at = Volume.sample_temperature
"""Trilinear temperature (K) at a world position."""


class SimCache:
    """Unified bake cache for a :class:`Volume` sim.

    One object for the whole cache workflow::

        cache = SimCache(smoke(seed=3))
        frames = cache.bake_frames(1.0, fps=12)   # {frame: {...}}
        vol_at_6 = cache.frame_volume(6)          # Volume snapshot
        blob = cache.compress()                   # zlib bytes
        cache2 = SimCache.decompress(blob)        # identical frames
        cache.clear()                             # frames + field reset

    Frames store the full volume dict (fields + params + emitters),
    so any frame reconstructs exactly via ``Volume.from_dict`` and
    the whole cache round-trips through ``to_dict``/``from_dict``
    (JSON-safe) or compressed bytes.  Same seed + same bake calls
    => identical frames (the underlying sim is deterministic).
    """

    def __init__(self, volume, max_step=1.0):
        if not isinstance(volume, Volume):
            raise TypeError(f"SimCache needs a Volume, got "
                            f"{type(volume).__name__}")
        self.volume = volume
        self.seed = volume.seed
        self.max_step = _num(max_step, "max_step", lo=1e-6)
        self.frames = {}

    def _snapshot(self):
        stats = self.volume.stats()
        return {"time": self.volume.time,
                "volume": self.volume.to_dict(),
                "stats": {"filled": stats.filled,
                          "total_density": stats.total_density,
                          "max_density": stats.max_density,
                          "max_temperature": stats.max_temperature,
                          "centroid": list(stats.centroid)}}

    def bake_frames(self, duration, fps=12):
        """Step the sim and record frames; returns the frames dict
        ``{frame_index: {time, volume, stats}}`` (frame 0 = state
        before stepping, then one frame per 1/fps)."""
        duration = _num(duration, "duration", lo=0.0)
        fps = _num(fps, "fps", lo=1e-6)
        self.frames = {0: self._snapshot()}
        for frame in range(1, int(round(duration * fps)) + 1):
            self.volume.step(1.0 / fps)
            self.frames[frame] = self._snapshot()
        return self.frames

    def frame_volume(self, frame):
        """Reconstruct the Volume exactly as baked at ``frame``."""
        import copy
        return Volume.from_dict(copy.deepcopy(self.frames[int(frame)]
                                              ["volume"]))

    def step(self, dt):
        """Advance with a hard cap: at most ``max_step`` seconds per
        call, substepped so no substep exceeds 1/20 s -- a huge
        ``dt`` stays stable and capped instead of exploding or
        silently simulating minutes.  Returns what actually ran."""
        dt = _num(dt, "dt", lo=0.0)
        simulated = min(dt, self.max_step)
        substeps = max(1, math.ceil(simulated / 0.05)) if simulated else 0
        if simulated:
            self.volume.step(simulated, substeps=substeps)
        stats = self.volume.stats()
        return {"requested_dt": dt, "simulated_dt": simulated,
                "capped": simulated < dt, "substeps": substeps,
                "max_density": stats.max_density,
                "max_temperature": stats.max_temperature,
                "finite": all(math.isfinite(d)
                              for d in self.volume.density)}

    def clear(self):
        """Drop all baked frames and reset the field + clock."""
        self.frames = {}
        self.volume.reset()
        return self

    reset = clear

    def to_dict(self):
        return {"seed": self.seed, "max_step": self.max_step,
                "volume": self.volume.to_dict(),
                "frames": {str(i): f for i, f in self.frames.items()}}

    @classmethod
    def from_dict(cls, data):
        cache = cls(Volume.from_dict(data["volume"]),
                    max_step=data.get("max_step", 1.0))
        cache.frames = {int(i): f
                        for i, f in data.get("frames", {}).items()}
        return cache

    def compress(self, level=9):
        """Whole cache as zlib-compressed JSON bytes.  Density /
        temperature fields are already rounded in ``to_dict``, and
        empty space compresses hard, so a baked cache is far
        smaller than its raw JSON."""
        import json
        import zlib
        raw = json.dumps(self.to_dict(), separators=(",", ":")).encode()
        return zlib.compress(raw, int(level))

    @classmethod
    def decompress(cls, blob):
        import json
        import zlib
        return cls.from_dict(json.loads(zlib.decompress(blob).decode()))

    def compression_stats(self):
        import json
        raw = json.dumps(self.to_dict(), separators=(",", ":")).encode()
        blob = self.compress()
        return {"raw_bytes": len(raw), "compressed_bytes": len(blob),
                "ratio": len(blob) / len(raw) if raw else 1.0,
                "frames": len(self.frames)}


__all__ += ["SimCache"]


# ================================================================ wave27
# Area 13 remaining rows: public advection step, preset params +
# preset validation (make_volume now validates through these).
def _volume_advect(self, dt):
    """Advection only: semi-Lagrangian transport by wind + buoyancy +
    turbulence for ``dt`` seconds (no emission, diffusion or decay).

    This is the transport stage of :meth:`Volume.step` exposed on its
    own, so a caller can advect a baked field without also fading or
    spreading it.  Substeps cap each transport at 0.05 s, matching
    ``step``; the clock advances.  Returns ``self``.
    """
    dt = _num(dt, "dt", lo=0.0)
    if dt == 0.0:
        return self
    substeps = min(60, max(1, math.ceil(dt / 0.05)))
    h = dt / substeps
    for _ in range(substeps):
        self._advect(h)
        self.time += h
    return self


Volume.advect = _volume_advect
Volume.sample_density = Volume.sample
"""Trilinear density at a world position (explicit name for sample)."""

_PRESET_ALIASES = {"ground-fog": "ground_fog", "chimney": "chimney_smoke"}
# kwargs a preset factory accepts directly or forwards to Volume(**kw)
_VOLUME_KW = {"size", "resolution", "origin", "tint", "diffusion",
              "dissipation", "cooling", "buoyancy", "wind", "turbulence",
              "extinction", "ambient", "max_density", "boundary", "seed"}
_PRESET_EXTRA_KW = {"density", "height", "position", "radius", "rate",
                    "temperature"}
_NONNEG_KW = {"density", "rate", "temperature", "diffusion",
              "dissipation", "cooling", "turbulence", "extinction",
              "ambient"}
_POSITIVE_KW = {"radius", "max_density"}


def _preset_name(preset):
    if not isinstance(preset, str):
        raise ValueError(
            f"unknown volume preset {preset!r}; choose from {sorted(PRESETS)}")
    key = preset.strip().lower().replace(" ", "_")
    key = _PRESET_ALIASES.get(key, key)
    if key not in PRESETS:
        raise ValueError(
            f"unknown volume preset {preset!r}; choose from {sorted(PRESETS)}")
    return key


def validate_preset(preset="smoke", **kw):
    """Validate a preset name + params without building the volume.

    Returns ``{"ok": True, "preset": name, "params": {...}}`` (params
    JSON-serialisable).  Raises ValueError naming every problem: unknown
    preset, unknown param (with the valid list), negative density/rate/
    temperature, non-positive radius/size, resolution outside 2..96 or
    over the cell cap, bad boundary, non-integer seed.
    """
    name = _preset_name(preset)
    valid = _VOLUME_KW | _PRESET_EXTRA_KW
    errors = []
    bad = sorted(set(kw) - valid)
    if bad:
        errors.append(f"unknown param(s) {bad} for preset {name!r}; "
                      f"valid params: {sorted(valid)}")
    for key in sorted(set(kw) & _NONNEG_KW):
        try:
            _num(kw[key], key, lo=0.0)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    for key in sorted(set(kw) & _POSITIVE_KW):
        try:
            _num(kw[key], key, lo=1e-6)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    if "size" in kw:
        try:
            size = _vec(kw["size"], "size")
            if any(s <= 0 for s in size):
                errors.append(f"size must be positive, got {kw['size']!r}")
        except ValueError as exc:
            errors.append(str(exc))
    if "resolution" in kw:
        try:
            res = tuple(int(r) for r in kw["resolution"])
            if len(res) != 3 or any(r < 2 or r > 96 for r in res):
                errors.append(
                    f"resolution axes must be 2..96, got {kw['resolution']!r}")
            elif res[0] * res[1] * res[2] > _MAX_CELLS:
                errors.append(
                    f"resolution {res} exceeds {_MAX_CELLS} cells (low RAM)")
        except (TypeError, ValueError):
            errors.append(
                f"resolution must be three ints, got {kw['resolution']!r}")
    if "boundary" in kw and kw["boundary"] not in ("open", "closed"):
        errors.append(
            f"boundary must be 'open' or 'closed', got {kw['boundary']!r}")
    if "seed" in kw and (isinstance(kw["seed"], bool)
                         or not isinstance(kw["seed"], int)):
        errors.append(f"seed must be an int, got {kw['seed']!r}")
    if errors:
        raise ValueError(f"invalid volume preset {name!r}: "
                         + "; ".join(errors))
    params = {k: (list(v) if isinstance(v, tuple) else v)
              for k, v in sorted(kw.items())}
    return {"ok": True, "preset": name, "params": params}


def preset_params(preset=None):
    """Default params of one preset (or all): signature defaults plus
    the actual built volume's size/resolution/physics/emitters, so
    **kw-only presets (mist, campfire, ...) still report real values.
    JSON-serialisable; unknown preset raises like make_volume."""
    import inspect

    def one(name):
        factory = PRESETS[name]
        defaults = {}
        for pname, param in inspect.signature(factory).parameters.items():
            if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                continue
            if param.default is not inspect.Parameter.empty:
                value = param.default
                defaults[pname] = (list(value) if isinstance(value, tuple)
                                   else value)
        vol = factory()
        return {
            "preset": name,
            "defaults": defaults,
            "volume": {
                "size": list(vol.size), "resolution": list(vol.resolution),
                "tint": list(vol.tint), "diffusion": vol.diffusion,
                "dissipation": vol.dissipation, "cooling": vol.cooling,
                "buoyancy": vol.buoyancy, "wind": list(vol.wind),
                "turbulence": vol.turbulence,
                "extinction": vol.extinction, "boundary": vol.boundary,
            },
            "emitters": [{"position": list(e.position),
                          "radius": e.radius, "rate": e.rate,
                          "temperature": e.temperature}
                         for e in vol.emitters],
            "initial_max_density": vol.stats().max_density,
            "initial_max_temperature": vol.stats().max_temperature,
        }

    if preset is None:
        return {name: one(name) for name in sorted(PRESETS)}
    return one(_preset_name(preset))


def _make_volume_validated(preset="smoke", **kw):
    """make_volume with preset validation (wave27): name normalised
    (case/space/alias), params validated before building."""
    checked = validate_preset(preset, **kw)
    return _make_volume_from_preset(checked["preset"], **kw)


make_volume = _make_volume_validated
__all__ += ["preset_params", "validate_preset"]
