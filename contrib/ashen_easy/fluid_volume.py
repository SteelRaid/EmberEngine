"""Pressure-projected smoke/fire fluid for Ashen (Z-up, MAC grid).

The real solver behind ``volumes.py``'s analytic shot-dressing field:
staggered MAC velocities (u/v/w on cell faces), semi-Lagrangian
advection of velocity + density + temperature, buoyancy from
temperature, dissipation/cooling, emitters, and a pressure projection
that makes the velocity field divergence-free (incompressible) every
step.  The Poisson solve is geometric multigrid (weighted-Jacobi
smoothing, full-weighting-style block-average restriction, trilinear
prolongation, Neumann pressure at the closed box walls) in pure numpy
-- no scipy/OpenVDB dependency::

    from fluid_volume import PressureFluid, production_smoke

    sim = production_smoke()            # 128^3, emitter included
    for _ in range(48):                 # 2 s at 24 fps
        stats = sim.step(1 / 24)
        print(stats["divergence_max_after"])   # ~1e-5, not ~1
    field = sim.to_grid_field()         # volumetrics.GridField for render

``step()`` returns measured divergence before/after projection, the
Poisson residual and multigrid cycles used -- the numbers are computed
from the actual face velocities, never asserted.  ``project=False``
skips projection (ablation / comparison); the field then stays
compressible and divergence stays large, which is the point.

Honest limits: closed box only (no-through walls, Neumann pressure;
smoke that reaches a wall slides along it instead of leaving), uniform
cubic cells, semi-Lagrangian advection is dissipative (fine detail
softens over seconds), no vorticity confinement, no colliders inside
the box, one density + one temperature field (no fuel chemistry).
Float32 fields; the Poisson solve runs in float64 on the residual.
Grids up to 160^3 are accepted; 128^3 = 2,097,152 cells is the
production preset (see ``estimate_memory_bytes``).
"""
from __future__ import annotations

import math
import time

try:
    import numpy as _np
except ImportError as exc:  # pragma: no cover
    raise ImportError("fluid_volume needs numpy (Ashen Core pins it)") from exc

__all__ = ["PressureFluid", "production_smoke", "production_fire",
           "estimate_memory_bytes"]

_AMBIENT = 293.15
_MAX_CELLS = 160 ** 3


def estimate_memory_bytes(resolution):
    """Rough peak bytes for fields + advection temporaries at ``resolution``.

    Counts density/temperature/pressure (float32), three face-velocity
    fields, centre velocities, backtrace indices/weights and gather
    temporaries.  Measured RSS in the wave26 proof is the authority;
    this is the predeclared-budget estimator."""
    nx, ny, nz = (int(r) for r in resolution)
    n = nx * ny * nz
    fields = n * 4 * 9          # dens, temp, press, u, v, w, uc, vc, wc
    temporaries = n * (4 * 6 + 8 * 2)  # indices/weights + float64 residual
    return int(fields + temporaries)


_INDEX_GRIDS = {}


def _index_grids(shape):
    if shape not in _INDEX_GRIDS:
        nz, ny, nx = shape
        _INDEX_GRIDS[shape] = _np.meshgrid(
            _np.arange(nz, dtype=_np.float32),
            _np.arange(ny, dtype=_np.float32),
            _np.arange(nx, dtype=_np.float32), indexing="ij")
    return _INDEX_GRIDS[shape]


def _sample(field, gx, gy, gz):
    """Trilinear sample of ``field`` (nz,ny,nx) at index-space coords.

    ``gx/gy/gz`` are float arrays in cell-index units of that field's
    own lattice; coordinates clamp to the edge (closed box)."""
    return _sample_multi((field,), gx, gy, gz)[0]


def _sample_multi(fields, gx, gy, gz):
    """Sample several same-shape fields sharing indices/weights."""
    np = _np
    nz, ny, nx = fields[0].shape
    gx = np.clip(gx, 0.0, nx - 1.0)
    gy = np.clip(gy, 0.0, ny - 1.0)
    gz = np.clip(gz, 0.0, nz - 1.0)
    i0 = np.minimum(np.floor(gx).astype(np.int32), nx - 2)
    j0 = np.minimum(np.floor(gy).astype(np.int32), ny - 2)
    k0 = np.minimum(np.floor(gz).astype(np.int32), nz - 2)
    fx = (gx - i0).astype(np.float32)
    fy = (gy - j0).astype(np.float32)
    fz = (gz - k0).astype(np.float32)
    idx = (k0 * ny + j0) * nx + i0
    plane = nx * ny
    corners = ((0, (1 - fx) * (1 - fy) * (1 - fz)),
               (1, fx * (1 - fy) * (1 - fz)),
               (nx, (1 - fx) * fy * (1 - fz)),
               (nx + 1, fx * fy * (1 - fz)),
               (plane, (1 - fx) * (1 - fy) * fz),
               (plane + 1, fx * (1 - fy) * fz),
               (plane + nx, (1 - fx) * fy * fz),
               (plane + nx + 1, fx * fy * fz))
    outs = []
    for field in fields:
        flat = field.ravel()
        out = np.zeros(gx.shape, dtype=np.float32)
        for offset, weight in corners:
            out += weight * np.take(flat, idx + offset)
        outs.append(out)
    return outs


class _Multigrid:
    """Geometric multigrid for -Laplacian with Neumann walls.

    A(p) = (diag*p - sum of existing neighbours) / h^2 where diag is
    the existing-neighbour count (3 at corners .. 6 inside), which is
    exactly the operator whose gradient subtraction zeroes MAC
    divergence with fixed boundary faces."""

    def __init__(self, shape, h):
        self.h = float(h)
        self.levels = [tuple(shape)]
        while all(s % 2 == 0 and s >= 16 for s in self.levels[-1]):
            self.levels.append(tuple(s // 2 for s in self.levels[-1]))
        self._diag = [self._diag_for(s) for s in self.levels]

    @staticmethod
    def _diag_for(shape):
        np = _np
        diag = np.full(shape, 6.0, dtype=np.float64)
        for axis in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis] = 0
            hi[axis] = -1
            diag[tuple(lo)] -= 1.0
            diag[tuple(hi)] -= 1.0
        return diag

    def apply(self, p, level=0):
        np = _np
        h = self.h * (2 ** level)
        # Neumann: missing neighbours contribute p itself, so the
        # operator is (existing_count*p - sum_existing) / h^2.
        out = self._diag[level] * p
        out[:, :, 1:] -= p[:, :, :-1]
        out[:, :, :-1] -= p[:, :, 1:]
        out[:, 1:, :] -= p[:, :-1, :]
        out[:, :-1, :] -= p[:, 1:, :]
        out[1:, :, :] -= p[:-1, :, :]
        out[:-1, :, :] -= p[1:, :, :]
        return out / (h * h)

    def _smooth(self, p, rhs, level, sweeps):
        h = self.h * (2 ** level)
        diag = 6.0 / (h * h)
        for _ in range(sweeps):
            p += 0.8 * (rhs - self.apply(p, level)) / diag
        return p

    @staticmethod
    def _restrict(r):
        nz, ny, nx = r.shape
        return r.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(
            axis=(1, 3, 5))

    @staticmethod
    def _prolong(e, shape):
        # Cell-centred trilinear prolongation, separable per axis:
        # even fine cell = 3/4 coarse[i] + 1/4 coarse[i-1], odd =
        # 3/4 coarse[i] + 1/4 coarse[i+1] (edges clamped).
        np = _np
        out = e
        for axis in range(3):
            n = out.shape[axis]
            lo = np.take(out, np.maximum(np.arange(n) - 1, 0), axis=axis)
            hi = np.take(out, np.minimum(np.arange(n) + 1, n - 1),
                         axis=axis)
            even = 0.75 * out + 0.25 * lo
            odd = 0.75 * out + 0.25 * hi
            stacked = np.stack([even, odd], axis=axis + 1)
            new_shape = list(out.shape)
            new_shape[axis] = 2 * n
            out = stacked.reshape(new_shape)
        return out

    def _vcycle(self, p, rhs, level):
        if level == len(self.levels) - 1:
            return self._smooth(p, rhs, level, 40)
        p = self._smooth(p, rhs, level, 2)
        residual = rhs - self.apply(p, level)
        coarse_rhs = self._restrict(residual)
        coarse_e = _np.zeros_like(coarse_rhs)
        coarse_e = self._vcycle(coarse_e, coarse_rhs, level + 1)
        p = p + self._prolong(coarse_e, p.shape)
        return self._smooth(p, rhs, level, 2)

    def solve(self, rhs, p0=None, tol=1e-6, max_cycles=40):
        """Solve A(p)=rhs; returns (p, cycles, relative_residual)."""
        np = _np
        rhs = rhs - rhs.mean()  # Neumann: rhs must be mean-free
        p = np.zeros_like(rhs) if p0 is None else p0.astype(np.float64).copy()
        norm = float(np.sqrt((rhs * rhs).mean())) or 1.0
        rel = float(np.sqrt(((rhs - self.apply(p)) ** 2).mean())) / norm
        cycles = 0
        while rel > tol and cycles < max_cycles:
            p = self._vcycle(p, rhs, 0)
            p -= p.mean()
            cycles += 1
            rel = float(np.sqrt(((rhs - self.apply(p)) ** 2).mean())) / norm
        return p, cycles, rel


class PressureFluid:
    """MAC smoke/fire sim in a closed box. Z-up, metres/seconds/kelvin.

    ``resolution`` is (nx, ny, nz) cells; ``size`` the box extent
    (cells must be cubic: size/resolution equal on all axes, within
    1%).  ``origin`` is the minimum corner (default centred x/y on
    z=0).  Parameters: ``buoyancy`` upward acceleration scale for hot
    cells, ``dissipation`` density fade /s, ``cooling`` temperature
    relaxation /s, ``diffusion`` explicit density/heat diffusion
    (m^2/s, small), ``wind`` interior drift the velocity relaxes
    toward (m/s), ``ambient`` kelvin."""

    def __init__(self, resolution=(64, 64, 64), size=(4.0, 4.0, 4.0),
                 origin=None, *, buoyancy=3.0, dissipation=0.04,
                 cooling=0.35, diffusion=0.0, wind=(0.0, 0.0, 0.0),
                 ambient=_AMBIENT, max_density=3.0, seed=0,
                 vorticity=0.0):
        np = _np
        res = tuple(int(r) for r in resolution)
        if len(res) != 3 or any(r < 8 or r > 160 for r in res):
            raise ValueError(f"resolution axes must be 8..160, got {res}")
        if res[0] * res[1] * res[2] > _MAX_CELLS:
            raise ValueError(f"resolution {res} over {_MAX_CELLS} cells")
        size = tuple(float(s) for s in size)
        if len(size) != 3 or any(s <= 0 for s in size):
            raise ValueError(f"size must be three positives, got {size}")
        cell = tuple(size[a] / res[a] for a in range(3))
        if max(cell) / min(cell) > 1.01:
            raise ValueError(
                f"cells must be cubic, got cell {cell} from size {size} "
                f"resolution {res}")
        self.resolution = res
        self.size = size
        self.h = cell[0]
        self.origin = (tuple(float(o) for o in origin) if origin is not None
                       else (-size[0] / 2, -size[1] / 2, 0.0))
        self.buoyancy = float(buoyancy)
        self.dissipation = float(dissipation)
        self.cooling = float(cooling)
        self.diffusion = float(diffusion)
        self.wind = tuple(float(w) for w in wind)
        self.ambient = float(ambient)
        self.max_density = float(max_density)
        self.seed = int(seed)
        self.vorticity = float(vorticity)
        nx, ny, nz = res
        self.density = np.zeros((nz, ny, nx), dtype=np.float32)
        self.temperature = np.full((nz, ny, nx), self.ambient,
                                   dtype=np.float32)
        self.u = np.zeros((nz, ny, nx + 1), dtype=np.float32)
        self.v = np.zeros((nz, ny + 1, nx), dtype=np.float32)
        self.w = np.zeros((nz + 1, ny, nx), dtype=np.float32)
        self.pressure = np.zeros((nz, ny, nx), dtype=np.float64)
        self.emitters = []
        self.time = 0.0
        self._mg = _Multigrid((nz, ny, nx), self.h)
        rng = np.random.default_rng(self.seed)
        self._noise = rng.standard_normal((nz, ny, nx)).astype(np.float32)

    # -- sources ------------------------------------------------------
    def _sphere_mask(self, position, radius):
        np = _np
        nx, ny, nz = self.resolution
        axes = []
        for a, n in enumerate((nx, ny, nz)):
            centres = self.origin[a] + (np.arange(n) + 0.5) * self.h
            axes.append(centres)
        zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        d = np.sqrt((xx - position[0]) ** 2 + (yy - position[1]) ** 2
                    + (zz - position[2]) ** 2) / radius
        weight = np.clip(1.0 - d, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        return weight.astype(np.float32)

    def add_emitter(self, position, radius=0.35, rate=2.5,
                    temperature=900.0, velocity=(0.0, 0.0, 0.6),
                    noise=0.35):
        """Persistent source; ``noise`` breaks the inflow up (seeded)."""
        np = _np
        mask = self._sphere_mask(position, radius)
        if noise:
            mask = mask * np.clip(1.0 + noise * self._noise, 0.1, None)
        self.emitters.append({
            "position": tuple(float(p) for p in position),
            "radius": float(radius), "rate": float(rate),
            "temperature": float(temperature),
            "velocity": tuple(float(v) for v in velocity),
            "mask": mask})
        return self.emitters[-1]

    def puff(self, position, radius=0.6, density=1.2, temperature=900.0):
        np = _np
        mask = self._sphere_mask(position, radius)
        add = density * mask
        old = self.density
        self.temperature = np.where(
            old + add > 1e-9,
            (self.temperature * old + temperature * add)
            / np.maximum(old + add, 1e-12), self.temperature)
        self.density = np.minimum(self.max_density, old + add)
        return self

    def set_velocity(self, u=None, v=None, w=None):
        """Overwrite face velocities (arrays or callables of index grids).

        Used to set up analytic test fields (e.g. a pure source flow
        with known divergence) before calling :meth:`project`."""
        np = _np
        for name, value, shape in (("u", u, self.u.shape),
                                   ("v", v, self.v.shape),
                                   ("w", w, self.w.shape)):
            if value is None:
                continue
            arr = np.asarray(value, dtype=np.float32)
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} != {shape}")
            setattr(self, name, arr.copy())
        self._apply_boundary()
        return self

    def _apply_boundary(self):
        self.u[:, :, 0] = 0.0
        self.u[:, :, -1] = 0.0
        self.v[:, 0, :] = 0.0
        self.v[:, -1, :] = 0.0
        self.w[0, :, :] = 0.0
        self.w[-1, :, :] = 0.0

    # -- diagnostics ----------------------------------------------------
    def divergence(self):
        """Cell divergence (1/s) from face velocities."""
        return ((self.u[:, :, 1:] - self.u[:, :, :-1])
                + (self.v[:, 1:, :] - self.v[:, :-1, :])
                + (self.w[1:, :, :] - self.w[:-1, :, :])) / self.h

    def divergence_stats(self):
        div = self.divergence().astype(_np.float64)
        return {"max": float(_np.abs(div).max()),
                "rms": float(_np.sqrt((div * div).mean())),
                "mean": float(div.mean())}

    def stats(self):
        speed2 = None  # face-max below is the reported speed scale
        return {
            "resolution": list(self.resolution),
            "cells": int(self.density.size),
            "time_s": round(self.time, 4),
            "density_sum": float(self.density.sum()),
            "density_max": float(self.density.max()),
            "filled_gt_0.01": int((self.density > 0.01).sum()),
            "temperature_max_k": float(self.temperature.max()),
            "speed_max": float(max(abs(self.u).max(), abs(self.v).max(),
                                   abs(self.w).max())),
            "divergence": self.divergence_stats(),
        }

    # -- projection -----------------------------------------------------
    def project(self, dt, tol=1e-6):
        """Pressure-project face velocities to divergence-free.

        Solves (-Laplacian) p = -div/dt with Neumann walls via
        multigrid, then u -= dt * grad(p) on interior faces.
        Returns measured divergence before/after + solver numbers."""
        np = _np
        before = self.divergence_stats()
        div = self.divergence().astype(np.float64)
        rhs = -div / float(dt)
        p, cycles, rel = self._mg.solve(rhs, p0=self.pressure, tol=tol)
        self.pressure = p
        grad_scale = float(dt) / self.h
        self.u[:, :, 1:-1] -= (grad_scale
                               * (p[:, :, 1:] - p[:, :, :-1])).astype(
                                   np.float32)
        self.v[:, 1:-1, :] -= (grad_scale
                               * (p[:, 1:, :] - p[:, :-1, :])).astype(
                                   np.float32)
        self.w[1:-1, :, :] -= (grad_scale
                               * (p[1:, :, :] - p[:-1, :, :])).astype(
                                   np.float32)
        self._apply_boundary()
        after = self.divergence_stats()
        return {"divergence_max_before": before["max"],
                "divergence_rms_before": before["rms"],
                "divergence_max_after": after["max"],
                "divergence_rms_after": after["rms"],
                "poisson_rel_residual": rel,
                "multigrid_cycles": cycles,
                "multigrid_levels": len(self._mg.levels),
                "pressure_min": float(p.min()),
                "pressure_max": float(p.max())}

    # -- stepping ---------------------------------------------------------
    def _centre_velocity(self):
        uc = 0.5 * (self.u[:, :, 1:] + self.u[:, :, :-1])
        vc = 0.5 * (self.v[:, 1:, :] + self.v[:, :-1, :])
        wc = 0.5 * (self.w[1:, :, :] + self.w[:-1, :, :])
        return uc, vc, wc

    def _advect_field(self, field, vel, offset, dt):
        """Semi-Lagrangian advect ``field``; ``vel`` is (u,v,w) sampled
        at this field's lattice points, ``offset`` its lattice origin
        in cell units relative to cell centres (face offsets)."""
        zz, yy, xx = _index_grids(field.shape)
        # Backtrace in index units; velocity is m/s, h metres/cell.
        scale = dt / self.h
        return _sample(field, xx - vel[0] * scale,
                       yy - vel[1] * scale, zz - vel[2] * scale)

    def _advect_velocity(self, dt):
        np = _np
        # Velocity vector at each face lattice, by averaging the
        # staggered components onto it (standard MAC interpolation).
        u, v, w = self.u, self.v, self.w
        # At u-faces (nz, ny, nx+1): v,w averaged from neighbours.
        v_at_u = np.zeros_like(u)
        v_at_u[:, :, 1:-1] = 0.25 * (v[:, :-1, :-1] + v[:, 1:, :-1]
                                     + v[:, :-1, 1:] + v[:, 1:, 1:])
        w_at_u = np.zeros_like(u)
        w_at_u[:, :, 1:-1] = 0.25 * (w[:-1, :, :-1] + w[1:, :, :-1]
                                     + w[:-1, :, 1:] + w[1:, :, 1:])
        v_at_v = np.zeros_like(v)
        u_at_v = np.zeros_like(v)
        u_at_v[:, 1:-1, :] = 0.25 * (u[:, :-1, :-1] + u[:, :-1, 1:]
                                     + u[:, 1:, :-1] + u[:, 1:, 1:])
        w_at_v = np.zeros_like(v)
        w_at_v[:, 1:-1, :] = 0.25 * (w[:-1, :-1, :] + w[1:, :-1, :]
                                     + w[:-1, 1:, :] + w[1:, 1:, :])
        u_at_w = np.zeros_like(w)
        u_at_w[1:-1, :, :] = 0.25 * (u[:-1, :, :-1] + u[:-1, :, 1:]
                                     + u[1:, :, :-1] + u[1:, :, 1:])
        v_at_w = np.zeros_like(w)
        v_at_w[1:-1, :, :] = 0.25 * (v[:-1, :-1, :] + v[:-1, 1:, :]
                                     + v[1:, :-1, :] + v[1:, 1:, :])
        self.u = self._advect_field(u, (u, v_at_u, w_at_u), None, dt)
        self.v = self._advect_field(v, (u_at_v, v, w_at_v), None, dt)
        self.w = self._advect_field(w, (u_at_w, v_at_w, w), None, dt)
        self._apply_boundary()

    def _vorticity_confinement(self, dt):
        """Fedkiw-style confinement: force eps*h*(N x curl) at centres,
        averaged onto faces. Restores roll-up that semi-Lagrangian
        advection dissipates; projection afterwards keeps it
        divergence-free."""
        np = _np
        uc, vc, wc = self._centre_velocity()
        inv2h = 0.5 / self.h
        def grad(f):
            padded = np.pad(f, 1, mode="edge")
            return ((padded[1:-1, 1:-1, 2:] - padded[1:-1, 1:-1, :-2])
                    * inv2h,
                    (padded[1:-1, 2:, 1:-1] - padded[1:-1, :-2, 1:-1])
                    * inv2h,
                    (padded[2:, 1:-1, 1:-1] - padded[:-2, 1:-1, 1:-1])
                    * inv2h)
        _, dvc_dz, _ = grad(vc)
        _, _, dwc_dy = grad(wc)
        dwc_dx, _, _ = grad(wc)
        _, _, duc_dz = grad(uc)
        _, dvc_dx, _ = grad(vc)
        duc_dy, _, _ = grad(uc)
        curl_x = dwc_dy - dvc_dz
        curl_y = duc_dz - dwc_dx
        curl_z = dvc_dx - duc_dy
        mag = np.sqrt(curl_x ** 2 + curl_y ** 2 + curl_z ** 2) + 1e-6
        gx, gy, gz = grad(mag)
        glen = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2) + 1e-6
        nx_, ny_, nz_ = gx / glen, gy / glen, gz / glen
        scale = self.vorticity * self.h * dt
        fx = scale * (ny_ * curl_z - nz_ * curl_y)
        fy = scale * (nz_ * curl_x - nx_ * curl_z)
        fz = scale * (nx_ * curl_y - ny_ * curl_x)
        self.u[:, :, 1:-1] += 0.5 * (fx[:, :, 1:] + fx[:, :, :-1])
        self.v[:, 1:-1, :] += 0.5 * (fy[:, 1:, :] + fy[:, :-1, :])
        self.w[1:-1, :, :] += 0.5 * (fz[1:, :, :] + fz[:-1, :, :])
        self._apply_boundary()

    def _emit(self, dt):
        np = _np
        for e in self.emitters:
            add = e["rate"] * dt * e["mask"]
            old = self.density
            self.temperature = np.where(
                add > 1e-9,
                (self.temperature * old + e["temperature"] * add)
                / np.maximum(old + add, 1e-12), self.temperature)
            self.density = np.minimum(self.max_density, old + add)
            vx, vy, vz = e["velocity"]
            if vz:
                # Upward inflow on w-faces inside the emitter mask.
                face_mask = np.zeros_like(self.w)
                face_mask[1:-1] = 0.5 * (e["mask"][1:] + e["mask"][:-1])
                self.w += (vz * face_mask).astype(np.float32) * min(
                    1.0, dt * 24.0) * 0.25
            if vx:
                face_mask = np.zeros_like(self.u)
                face_mask[:, :, 1:-1] = 0.5 * (e["mask"][:, :, 1:]
                                               + e["mask"][:, :, :-1])
                self.u += (vx * face_mask).astype(np.float32) * 0.1
            if vy:
                face_mask = np.zeros_like(self.v)
                face_mask[:, 1:-1, :] = 0.5 * (e["mask"][:, 1:, :]
                                               + e["mask"][:, :-1, :])
                self.v += (vy * face_mask).astype(np.float32) * 0.1
        self._apply_boundary()

    def step(self, dt, project=True, tol=1e-6):
        """Advance ``dt`` s: emit, buoyancy, advect, project.

        Returns a dict with measured divergence before/after (after =
        before when ``project=False``), solver numbers, wall time and
        field stats.  Large dt is substepped to <=1/20 s."""
        dt = float(dt)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        substeps = max(1, math.ceil(dt / 0.05))
        h = dt / substeps
        started = time.perf_counter()
        result = {}
        for _ in range(substeps):
            result = self._step_once(h, project=project, tol=tol)
        result["substeps"] = substeps
        result["wall_s"] = time.perf_counter() - started
        result.update({k: v for k, v in self.stats().items()
                       if k != "divergence"})
        return result

    def _step_once(self, dt, project=True, tol=1e-6):
        np = _np
        self._emit(dt)
        # Buoyancy: hot cells accelerate the w-faces around them.
        if self.buoyancy:
            temp_face = 0.5 * (self.temperature[1:] + self.temperature[:-1])
            dens_face = 0.5 * (self.density[1:] + self.density[:-1])
            lift = (self.buoyancy * dt
                    * np.clip((temp_face - self.ambient) / self.ambient,
                              -0.5, 2.0)
                    * np.minimum(1.0, dens_face + 0.15))
            self.w[1:-1] += lift.astype(np.float32)
        if any(self.wind):
            relax = min(1.0, dt * 0.8)
            self.u[:, :, 1:-1] += relax * (self.wind[0]
                                           - self.u[:, :, 1:-1]) * 0.05
            self.v[:, 1:-1, :] += relax * (self.wind[1]
                                           - self.v[:, 1:-1, :]) * 0.05
        self._apply_boundary()
        if self.vorticity:
            self._vorticity_confinement(dt)
        self._advect_velocity(dt)
        uc, vc, wc = self._centre_velocity()
        zz, yy, xx = _index_grids(self.density.shape)
        scale = dt / self.h
        self.density, self.temperature = _sample_multi(
            (self.density, self.temperature),
            xx - uc * scale, yy - vc * scale, zz - wc * scale)
        if self.diffusion:
            blend = min(0.4, 6.0 * self.diffusion * dt / (self.h ** 2))
            for name in ("density", "temperature"):
                f = getattr(self, name)
                padded = np.pad(f, 1, mode="edge")
                neigh = (padded[1:-1, 1:-1, :-2] + padded[1:-1, 1:-1, 2:]
                         + padded[1:-1, :-2, 1:-1] + padded[1:-1, 2:, 1:-1]
                         + padded[:-2, 1:-1, 1:-1]
                         + padded[2:, 1:-1, 1:-1]) / 6.0
                setattr(self, name, f + blend * (neigh - f))
        if self.dissipation:
            self.density = self.density * math.exp(-self.dissipation * dt)
        if self.cooling:
            self.temperature = (self.ambient + (self.temperature
                                                - self.ambient)
                                * math.exp(-self.cooling * dt))
        self.density = np.clip(self.density, 0.0, self.max_density)
        self.time += dt
        if project:
            return self.project(dt, tol=tol)
        stats = self.divergence_stats()
        return {"divergence_max_before": stats["max"],
                "divergence_rms_before": stats["rms"],
                "divergence_max_after": stats["max"],
                "divergence_rms_after": stats["rms"],
                "poisson_rel_residual": None,
                "multigrid_cycles": 0,
                "multigrid_levels": len(self._mg.levels)}

    def prewarm(self, seconds, fps=24, project=True):
        """Simulate ahead; returns the last step's stats dict."""
        result = {}
        for _ in range(int(round(seconds * fps))):
            result = self.step(1.0 / fps, project=project)
        return result

    # -- render / export --------------------------------------------------
    def bounds(self):
        return (self.origin,
                tuple(self.origin[a] + self.size[a] for a in range(3)))

    def to_grid_field(self):
        """volumetrics.GridField(density, temperature) for the renderer."""
        try:
            from volumetrics import GridField
        except ImportError:  # package import
            from .volumetrics import GridField
        return GridField(self.density.astype(_np.float64), self.bounds(),
                         self.temperature.astype(_np.float64))


def production_smoke(resolution=(128, 128, 128), size=(4.0, 4.0, 4.0),
                     seed=26):
    """Production-grid smoke: hot emitter at the base, gentle wind."""
    sim = PressureFluid(resolution=resolution, size=size, buoyancy=3.4,
                        dissipation=0.015, cooling=0.30, diffusion=0.0004,
                        wind=(0.12, 0.0, 0.0), seed=seed, vorticity=4.0)
    sim.add_emitter((0.0, 0.0, 0.35), radius=0.50, rate=5.0,
                    temperature=1000.0, velocity=(0.0, 0.0, 0.55), noise=0.85)
    return sim


def production_fire(resolution=(96, 96, 128), size=(3.0, 3.0, 4.0),
                    seed=26):
    """Production-grid fire: hotter, faster dissipation/cooling."""
    sim = PressureFluid(resolution=resolution, size=size, buoyancy=2.6,
                        dissipation=0.22, cooling=0.85, diffusion=0.0004,
                        seed=seed, vorticity=4.0)
    sim.add_emitter((0.0, 0.0, 0.30), radius=0.45, rate=6.0,
                    temperature=1450.0, velocity=(0.0, 0.0, 1.1))
    sim.add_emitter((0.0, 0.0, 1.15), radius=0.40, rate=0.8,
                    temperature=520.0, velocity=(0.0, 0.0, 0.7))
    return sim
