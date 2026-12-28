"""lightprobes: irradiance probe grids + reflection probes (baked GI).

Blender/EEVEE-style light probes for AI agents: bake once, then diffuse
global illumination is a trilinear lookup instead of path tracing.

    from lightprobes import ProbeGrid, bake_scene_grid, ReflectionProbe
    grid = bake_scene_grid(scene, bounds=((-3,-3,0),(3,3,3)),
                           resolution=(5,5,4), samples=256)
    rgb = grid.diffuse_gi(point=(0,0,1), normal=(0,0,1), albedo=(0.8,0.2,0.2))
    refl = ReflectionProbe.capture(scene, center=(0,0,1), size=64)
    spec = refl.sample(reflect_dir, roughness=0.3)

How it works:
  * Each irradiance probe stores L2 spherical harmonics (9 RGB coeffs)
    projected from radiance sampled over a Fibonacci sphere. Baking from
    a pathtrace Scene traces real rays, so colour bleeding, occlusion
    and emissive bounce are captured -- that is the GI.
  * Queries trilinearly interpolate the 8 surrounding probes, weighted
    by how well each probe's stored average direction agrees with the
    query normal (cuts light leaking through walls).
  * Reflection probes store 6 cubemap faces captured from the scene;
    mips are box-blur by default or a true GGX importance-sampled
    prefilter (prefilter_ggx / capture(ggx=True)). Box projection
    (parallax), influence blending of several probes
    (ReflectionProbeSet) and Fresnel specular() included.
  * Depth: DDGI-style Chebyshev visibility moments (bake with
    visibility=True) cut wall light-leaks; invalid (in-solid) probes
    are skipped and repaired by fill_invalid(); vectorised
    irradiance_batch/sample_batch for per-pixel queries; grid
    blend()/scale/update_probe() for dynamic light changes.
  * Analytic baking too: ProbeGrid.from_function(fn) where
    fn(point, direction) -> linear RGB, and SH.from_directional() for
    sun/sky-only setups. Grids save/load as .npz.

Conventions: metres, Z-up, linear RGB. numpy only.

Honest limits: baked, not real-time -- moving lights/objects need a
re-bake (or update_probe near the change). L2 SH is diffuse-only
(glossy comes from reflection probes). Probe spacing decides quality;
visibility moments reduce but do not erase thin-wall leaks. GGX
prefilter is split-sum (no BRDF LUT term; specular() uses Schlick
Fresnel only).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["SH", "ProbeGrid", "ReflectionProbe", "ReflectionProbeSet",
           "bake_scene_grid", "fibonacci_sphere", "sh_basis", "shade_point",
           "ReflectionPlane", "IrradianceVolume", "ProbeBakeSettings",
           "CubemapProbe"]

# L2 SH basis constants (real SH, Ramamoorthi & Hanrahan irradiance form).
_C = (0.282095, 0.488603, 1.092548, 0.315392, 0.546274)
# Cosine-lobe convolution factors per band: pi, 2pi/3, pi/4.
_A = (math.pi, 2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3,
      math.pi / 4, math.pi / 4, math.pi / 4, math.pi / 4, math.pi / 4)


def fibonacci_sphere(n):
    """n near-uniform unit directions, (n,3) float64."""
    if not isinstance(n, int) or n < 8:
        raise ValueError(f"samples must be an int >= 8, got {n!r}. "
                         "Example: samples=256.")
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def sh_basis(dirs):
    """L2 real SH basis for (...,3) unit dirs -> (...,9). Z-up order:
    [1, y, z, x, xy, yz, 3z^2-1, xz, x^2-y^2] scaled by _C."""
    d = np.asarray(dirs, dtype=np.float64)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([
        np.full_like(x, _C[0]), -_C[1] * y, _C[1] * z, -_C[1] * x,
        _C[2] * x * y, -_C[2] * y * z, _C[3] * (3 * z * z - 1),
        -_C[2] * x * z, _C[4] * (x * x - y * y)], axis=-1)


class SH:
    """L2 spherical-harmonics radiance: coeffs (9,3) linear RGB."""

    def __init__(self, coeffs):
        c = np.asarray(coeffs, dtype=np.float64)
        if c.shape != (9, 3):
            raise ValueError(f"SH coeffs must be (9,3), got {c.shape}.")
        self.coeffs = c

    @classmethod
    def zero(cls):
        return cls(np.zeros((9, 3)))

    @classmethod
    def from_samples(cls, dirs, radiance):
        """Project sampled radiance: dirs (n,3) unit, radiance (n,3)."""
        dirs = np.asarray(dirs, dtype=np.float64)
        rad = np.asarray(radiance, dtype=np.float64)
        if dirs.ndim != 2 or dirs.shape[1] != 3 or rad.shape != dirs.shape:
            raise ValueError(f"dirs/radiance must both be (n,3), got "
                             f"{dirs.shape} and {rad.shape}.")
        # Monte Carlo over sphere: integral ~= 4pi/n * sum.
        return cls(sh_basis(dirs).T @ rad * (4 * math.pi / len(dirs)))

    @classmethod
    def from_directional(cls, direction, colour, ambient=(0.0, 0.0, 0.0)):
        """Sun from `direction` (pointing FROM scene TO sun) + ambient."""
        d = np.asarray(direction, dtype=np.float64)
        d = d / np.linalg.norm(d)
        coeffs = np.outer(sh_basis(d), np.asarray(colour, float))
        coeffs[0] += np.asarray(ambient, float) / _C[0]
        return cls(coeffs)

    def radiance(self, direction):
        """Reconstructed radiance toward unit `direction` -> (3,)."""
        return sh_basis(np.asarray(direction, float)) @ self.coeffs

    def irradiance(self, normal):
        """Diffuse irradiance E(n) = integral L(w) max(n.w,0) dw -> (3,)."""
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        return (sh_basis(n) * np.array(_A)) @ self.coeffs

    def dominant_direction(self):
        """Average light direction from L1 band (unit vec, or zeros)."""
        # L1 coeffs are [-y, z, -x] * C1 * integral -> invert signs/order.
        v = np.array([-self.coeffs[3], -self.coeffs[1], self.coeffs[2]])
        v = v.sum(axis=1)
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-9 else np.zeros(3)

    def windowed(self, strength=1.0):
        """Ringing-suppressed copy (Sloan windowing): band l scaled by
        exp(-strength * l(l+1) / 8). DC (mean light) is preserved, the
        negative lobes a sharp sun leaves in L2 SH shrink. strength=0
        returns an identical copy; ~1 is a good default for sun probes."""
        if strength < 0:
            raise ValueError(f"strength must be >= 0, got {strength!r}.")
        bands = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2], float)
        w = np.exp(-float(strength) * bands * (bands + 1) / 8.0)
        return SH(self.coeffs * w[:, None])

    def rotated_z(self, angle_deg):
        """Environment rotated about Z by angle_deg (HDRI rotation):
        exact L2 coefficient rotation, no resampling."""
        a = math.radians(float(angle_deg))
        c, sn = math.cos(a), math.sin(a)
        c2, s2 = math.cos(2 * a), math.sin(2 * a)
        out = self.coeffs.copy()
        out[1] = self.coeffs[1] * c + self.coeffs[3] * sn
        out[3] = self.coeffs[3] * c - self.coeffs[1] * sn
        out[5] = self.coeffs[5] * c + self.coeffs[7] * sn
        out[7] = self.coeffs[7] * c - self.coeffs[5] * sn
        out[4] = self.coeffs[4] * c2 + self.coeffs[8] * s2
        out[8] = -self.coeffs[4] * s2 + self.coeffs[8] * c2
        return SH(out)

    def average_colour(self):
        """Mean radiance over the sphere (= DC term)."""
        return tuple(self.coeffs[0] * _C[0])

    def __add__(self, other):
        return SH(self.coeffs + other.coeffs)

    def __mul__(self, scale):
        return SH(self.coeffs * float(scale))

    __rmul__ = __mul__


class ProbeGrid:
    """Regular grid of SH irradiance probes over an axis-aligned box."""

    def __init__(self, bounds, resolution, coeffs, distance_coeffs=None,
                 validity=None):
        lo = np.asarray(bounds[0], dtype=np.float64)
        hi = np.asarray(bounds[1], dtype=np.float64)
        res = tuple(int(r) for r in resolution)
        if lo.shape != (3,) or hi.shape != (3,) or np.any(hi <= lo):
            raise ValueError(f"bounds must be ((x0,y0,z0),(x1,y1,z1)) with "
                             f"max > min, got {bounds!r}.")
        if len(res) != 3 or min(res) < 1:
            raise ValueError(f"resolution must be 3 ints >= 1, got "
                             f"{resolution!r}. Example: (5,5,4).")
        coeffs = np.asarray(coeffs, dtype=np.float64)
        if coeffs.shape != res + (9, 3):
            raise ValueError(f"coeffs shape {coeffs.shape} != "
                             f"{res + (9, 3)}.")
        self.lo, self.hi, self.resolution = lo, hi, res
        self.coeffs = coeffs
        # DDGI-style visibility: per-probe L2 SH of hit distance and
        # distance^2 (res + (9, 2)); None = no visibility weighting.
        if distance_coeffs is not None:
            distance_coeffs = np.asarray(distance_coeffs, dtype=np.float64)
            if distance_coeffs.shape != res + (9, 2):
                raise ValueError(
                    f"distance_coeffs shape {distance_coeffs.shape} != "
                    f"{res + (9, 2)}.")
        self.distance_coeffs = distance_coeffs
        # Probes baked inside solid geometry are invalid: queries skip
        # them (fill_invalid() repairs them from neighbours).
        if validity is None:
            validity = np.ones(res, dtype=bool)
        validity = np.asarray(validity, dtype=bool)
        if validity.shape != res:
            raise ValueError(f"validity shape {validity.shape} != {res}.")
        self.validity = validity
        # Per-probe dominant direction for leak-reducing query weights.
        self._dominant = np.stack([
            SH(coeffs[idx]).dominant_direction()
            for idx in np.ndindex(res)]).reshape(res + (3,))

    def probe_positions(self):
        """World position of every probe, array res + (3,)."""
        axes = [np.linspace(self.lo[a], self.hi[a], self.resolution[a])
                for a in range(3)]  # res==1 -> lo, matching from_function
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    @property
    def spacing(self):
        """Probe spacing per axis in metres (inf on single-probe axes)."""
        return tuple(float((self.hi[a] - self.lo[a]) /
                           (self.resolution[a] - 1))
                     if self.resolution[a] > 1 else math.inf
                     for a in range(3))

    def stats(self):
        """Counts an agent can log: probes, valid, spacing, memory."""
        nbytes = self.coeffs.nbytes + self.validity.nbytes + (
            self.distance_coeffs.nbytes
            if self.distance_coeffs is not None else 0)
        return {"resolution": self.resolution,
                "probes": int(np.prod(self.resolution)),
                "valid_probes": int(self.validity.sum()),
                "spacing_m": [round(v, 4) for v in self.spacing],
                "visibility": self.distance_coeffs is not None,
                "memory_bytes": int(nbytes)}

    # -- baking ---------------------------------------------------------
    @classmethod
    def from_function(cls, fn, bounds, resolution=(5, 5, 4), samples=256,
                      distance_fn=None, validity_fn=None):
        """Bake from fn(point_tuple, direction_tuple) -> linear RGB.

        distance_fn(point, direction) -> hit distance in metres adds
        DDGI-style visibility moments (leak reduction through walls);
        validity_fn(point) -> bool marks probes inside solid geometry.
        """
        lo = np.asarray(bounds[0], float)
        hi = np.asarray(bounds[1], float)
        res = tuple(int(r) for r in resolution)
        dirs = fibonacci_sphere(samples)
        basis = sh_basis(dirs)
        coeffs = np.zeros(res + (9, 3))
        dist_coeffs = np.zeros(res + (9, 2)) if distance_fn else None
        validity = np.ones(res, dtype=bool)
        for idx in np.ndindex(res):
            frac = np.array([idx[a] / max(res[a] - 1, 1) for a in range(3)])
            point = lo + frac * (hi - lo)
            rad = np.array([fn(tuple(point), tuple(d)) for d in dirs],
                           dtype=np.float64)
            coeffs[idx] = basis.T @ rad * (4 * math.pi / samples)
            if distance_fn is not None:
                dist = np.array([float(distance_fn(tuple(point), tuple(d)))
                                 for d in dirs])
                if np.any(dist < 0) or not np.all(np.isfinite(dist)):
                    raise ValueError("distance_fn must return finite "
                                     "distances >= 0 (cap misses at a "
                                     "max distance).")
                moments = np.stack([dist, dist * dist], axis=1)
                dist_coeffs[idx] = basis.T @ moments * (4 * math.pi
                                                         / samples)
            if validity_fn is not None:
                validity[idx] = bool(validity_fn(tuple(point)))
        return cls(bounds, res, coeffs, distance_coeffs=dist_coeffs,
                   validity=validity)

    # -- queries --------------------------------------------------------
    def _cell(self, point):
        p = np.clip(np.asarray(point, float), self.lo, self.hi)
        t = (p - self.lo) / (self.hi - self.lo) * \
            np.array([max(r - 1, 1) for r in self.resolution], float)
        base = np.minimum(np.floor(t).astype(int),
                          np.array(self.resolution) - 1)
        base = np.maximum(base, 0)
        frac = np.clip(t - base, 0, 1)
        # Single-probe axes: no interpolation along them.
        frac = np.where(np.array(self.resolution) > 1, frac, 0.0)
        return base, frac

    def _visibility_weight(self, idx, point):
        """Chebyshev visibility of probe idx from point (DDGI): ~1 when
        the point is nearer than the probe's mean hit distance in that
        direction, ->0 when a wall the probe saw is between them."""
        if self.distance_coeffs is None:
            return 1.0
        pos = np.array([self.lo[a] + (self.hi[a] - self.lo[a]) *
                        idx[a] / max(self.resolution[a] - 1, 1)
                        for a in range(3)])
        delta = np.asarray(point, float) - pos
        dist = float(np.linalg.norm(delta))
        if dist < 1e-9:
            return 1.0
        basis = sh_basis(delta / dist)
        mean = max(float(basis @ self.distance_coeffs[idx][:, 0]), 0.0)
        mean2 = float(basis @ self.distance_coeffs[idx][:, 1])
        if dist <= mean:
            return 1.0
        var = max(mean2 - mean * mean, 1e-4)
        return var / (var + (dist - mean) ** 2)

    def probe_sh(self, point, normal=None, visibility=True):
        """Interpolated SH at point (trilinear; normal-weighted if given,
        Chebyshev-visibility-weighted when baked with distances, invalid
        probes skipped; falls back to plain trilinear if every corner
        is invalid/occluded)."""
        base, frac = self._cell(point)
        n = None
        if normal is not None:
            n = np.asarray(normal, float)
            n = n / np.linalg.norm(n)
        corners = []
        for corner in np.ndindex(2, 2, 2):
            idx = tuple(min(base[a] + corner[a], self.resolution[a] - 1)
                        for a in range(3))
            w = 1.0
            for a in range(3):
                w *= frac[a] if corner[a] else (1.0 - frac[a])
            if w > 0.0:
                corners.append((idx, w))
        # Dedupe clamped corners (single-probe axes / grid edge).
        merged = {}
        for idx, w in corners:
            merged[idx] = merged.get(idx, 0.0) + w
        corners = list(merged.items())

        def accumulate(guarded):
            total, wsum = np.zeros((9, 3)), 0.0
            for idx, w in corners:
                if guarded:
                    if not self.validity[idx]:
                        continue
                    if n is not None:
                        agree = float(np.dot(self._dominant[idx], n))
                        w *= 0.25 + 0.75 * max(0.0, agree)
                    if visibility:
                        w *= self._visibility_weight(idx, point)
                total += self.coeffs[idx] * w
                wsum += w
            return total, wsum

        total, wsum = accumulate(True)
        if wsum < 1e-12:
            total, wsum = accumulate(False)
        return SH(total / wsum if wsum > 0 else total)

    def irradiance(self, point, normal, visibility=True):
        """Diffuse irradiance at point facing normal -> (3,) linear RGB."""
        return np.maximum(
            self.probe_sh(point, normal, visibility).irradiance(normal),
            0.0)

    def diffuse_gi(self, point, normal, albedo, visibility=True):
        """Outgoing diffuse GI: albedo/pi * irradiance -> (3,) tuple."""
        alb = np.asarray(albedo, dtype=np.float64)
        return tuple(alb / math.pi *
                     self.irradiance(point, normal, visibility))

    # -- vectorised batch queries (per-pixel / per-vertex GI) ----------
    def irradiance_batch(self, points, normals, visibility=True):
        """irradiance() for (N,3) points+normals -> (N,3). Matches the
        scalar path (normal weighting, validity, Chebyshev visibility)
        at numpy speed: this is the per-pixel Eevee-style lookup."""
        pts = np.asarray(points, dtype=np.float64)
        nrm = np.asarray(normals, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or nrm.shape != pts.shape:
            raise ValueError(f"points/normals must both be (N,3), got "
                             f"{pts.shape} and {nrm.shape}.")
        nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
        res = np.array(self.resolution)
        clipped = np.clip(pts, self.lo, self.hi)
        t = (clipped - self.lo) / (self.hi - self.lo) * \
            np.maximum(res - 1, 1)
        base = np.clip(np.floor(t).astype(int), 0, res - 1)
        frac = np.where(res > 1, np.clip(t - base, 0, 1), 0.0)
        positions = self.probe_positions()
        total = np.zeros((len(pts), 9, 3))
        plain = np.zeros_like(total)
        wsum = np.zeros(len(pts))
        plain_wsum = np.zeros(len(pts))
        for corner in np.ndindex(2, 2, 2):
            idx = tuple(np.minimum(base[:, a] + corner[a], res[a] - 1)
                        for a in range(3))
            w = np.ones(len(pts))
            for a in range(3):
                w = w * (frac[:, a] if corner[a] else 1.0 - frac[:, a])
            coeffs = self.coeffs[idx]                       # (N,9,3)
            plain += coeffs * w[:, None, None]
            plain_wsum += w
            gw = w * self.validity[idx]
            agree = np.einsum("ij,ij->i", self._dominant[idx], nrm)
            gw = gw * (0.25 + 0.75 * np.maximum(agree, 0.0))
            if visibility and self.distance_coeffs is not None:
                delta = pts - positions[idx]
                dist = np.linalg.norm(delta, axis=1)
                dirs = delta / np.maximum(dist, 1e-12)[:, None]
                basis = sh_basis(dirs)                      # (N,9)
                dc = self.distance_coeffs[idx]              # (N,9,2)
                mean = np.maximum(np.einsum("ij,ij->i", basis, dc[:, :, 0]),
                                  0.0)
                mean2 = np.einsum("ij,ij->i", basis, dc[:, :, 1])
                var = np.maximum(mean2 - mean * mean, 1e-4)
                cheb = np.where(dist <= mean, 1.0,
                                var / (var + (dist - mean) ** 2))
                gw = gw * np.where(dist < 1e-9, 1.0, cheb)
            total += coeffs * gw[:, None, None]
            wsum += gw
        fallback = wsum < 1e-12
        if np.any(fallback):
            total[fallback] = plain[fallback]
            wsum[fallback] = plain_wsum[fallback]
        coeffs = total / np.maximum(wsum, 1e-12)[:, None, None]
        basis = sh_basis(nrm) * np.array(_A)
        return np.maximum(np.einsum("ij,ijk->ik", basis, coeffs), 0.0)

    def diffuse_gi_batch(self, points, normals, albedos, visibility=True):
        """diffuse_gi() for (N,3) points/normals/albedos -> (N,3)."""
        alb = np.asarray(albedos, dtype=np.float64)
        return alb / math.pi * self.irradiance_batch(
            points, normals, visibility)

    # -- editing / dynamics --------------------------------------------
    def fill_invalid(self, max_rounds=None):
        """Repair invalid probes from valid neighbours (iterative flood
        fill, like Eevee irradiance-volume validity). Returns count
        filled. Raises if no probe is valid to fill from."""
        if not self.validity.any():
            raise ValueError("no valid probes to fill from; re-bake with "
                             "the grid outside solid geometry.")
        filled = 0
        rounds = 0
        while not self.validity.all():
            rounds += 1
            if max_rounds is not None and rounds > max_rounds:
                break
            new_valid = self.validity.copy()
            for idx in zip(*np.where(~self.validity)):
                vals, dists = [], []
                for a in range(3):
                    for step in (-1, 1):
                        nb = list(idx)
                        nb[a] += step
                        if 0 <= nb[a] < self.resolution[a] and \
                                self.validity[tuple(nb)]:
                            vals.append(self.coeffs[tuple(nb)])
                            dists.append(
                                self.distance_coeffs[tuple(nb)]
                                if self.distance_coeffs is not None
                                else None)
                if vals:
                    self.coeffs[idx] = np.mean(vals, axis=0)
                    if self.distance_coeffs is not None:
                        self.distance_coeffs[idx] = np.mean(dists, axis=0)
                    self._dominant[idx] = \
                        SH(self.coeffs[idx]).dominant_direction()
                    new_valid[idx] = True
                    filled += 1
            if not (new_valid & ~self.validity).any():
                break
            self.validity = new_valid
        return filled

    def update_probe(self, index, fn, samples=256):
        """Re-bake one probe from fn(point, direction) (a light moved:
        update the probes near it instead of the whole grid)."""
        idx = tuple(int(i) for i in index)
        pos = self.probe_positions()[idx]
        dirs = fibonacci_sphere(samples)
        rad = np.array([fn(tuple(pos), tuple(d)) for d in dirs],
                       dtype=np.float64)
        self.coeffs[idx] = SH.from_samples(dirs, rad).coeffs
        self._dominant[idx] = SH(self.coeffs[idx]).dominant_direction()
        self.validity[idx] = True
        return tuple(pos)

    def blend(self, other, t):
        """Lerp toward another grid (time-of-day GI crossfade)."""
        if not 0.0 <= t <= 1.0:
            raise ValueError(f"t must be 0..1, got {t!r}.")
        if other.resolution != self.resolution or \
                not (np.allclose(other.lo, self.lo) and
                     np.allclose(other.hi, self.hi)):
            raise ValueError("blend needs identical bounds+resolution; "
                             f"got {other.resolution} vs "
                             f"{self.resolution}.")
        dc = None
        if self.distance_coeffs is not None and \
                other.distance_coeffs is not None:
            dc = self.distance_coeffs * (1 - t) + other.distance_coeffs * t
        return ProbeGrid((self.lo, self.hi), self.resolution,
                         self.coeffs * (1 - t) + other.coeffs * t,
                         distance_coeffs=dc,
                         validity=self.validity & other.validity)

    def __mul__(self, scale):
        """Scale GI intensity (exposure / light power change)."""
        return ProbeGrid((self.lo, self.hi), self.resolution,
                         self.coeffs * float(scale),
                         distance_coeffs=self.distance_coeffs,
                         validity=self.validity)

    __rmul__ = __mul__

    def nearest_probe_distance(self, point):
        """Distance to the nearest probe centre (coverage diagnostic:
        large vs spacing = GI will be blurry/leaky there)."""
        pos = self.probe_positions().reshape(-1, 3)
        return float(np.min(np.linalg.norm(
            pos - np.asarray(point, float), axis=1)))

    def relight_directional(self, direction, colour, ambient=(0, 0, 0)):
        """Add a directional light's SH to every probe (sun moved but
        occlusion bake kept -- cheap dynamic-sun GI update)."""
        add = SH.from_directional(direction, colour, ambient)
        return ProbeGrid((self.lo, self.hi), self.resolution,
                         self.coeffs + add.coeffs[None, None, None],
                         distance_coeffs=self.distance_coeffs,
                         validity=self.validity)

    def rotated_z(self, angle_deg):
        """Whole grid with environment rotated about Z (probe positions
        unchanged; use when only the HDRI/sun azimuth changed)."""
        coeffs = np.stack([SH(self.coeffs[idx]).rotated_z(angle_deg).coeffs
                           for idx in np.ndindex(self.resolution)]
                          ).reshape(self.resolution + (9, 3))
        return ProbeGrid((self.lo, self.hi), self.resolution, coeffs,
                         distance_coeffs=self.distance_coeffs,
                         validity=self.validity)

    # -- IO -------------------------------------------------------------
    def save(self, path):
        if not str(path).endswith(".npz"):
            raise ValueError(f"probe grid path must end .npz, got {path!r}.")
        extra = {"validity": self.validity}
        if self.distance_coeffs is not None:
            extra["distance_coeffs"] = self.distance_coeffs
        np.savez_compressed(path, lo=self.lo, hi=self.hi,
                            resolution=np.array(self.resolution),
                            coeffs=self.coeffs, **extra)
        return str(path)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls((data["lo"], data["hi"]),
                       tuple(int(r) for r in data["resolution"]),
                       data["coeffs"],
                       distance_coeffs=(data["distance_coeffs"]
                                        if "distance_coeffs" in data
                                        else None),
                       validity=(data["validity"] if "validity" in data
                                 else None))


def bake_scene_grid(scene, bounds, resolution=(5, 5, 4), samples=256,
                    bounces=2, seed=7, visibility=False, max_distance=None):
    """Bake a ProbeGrid from a pathtrace Scene with real traced rays.

    Each probe ray path-traces `bounces` deep, so emissive objects,
    colour bleeding and occlusion all land in the probes (the GI).
    Deterministic for a given seed. visibility=True also bakes DDGI
    distance moments (Chebyshev leak reduction) and marks probes
    inside solid spheres invalid (repair with grid.fill_invalid()).
    """
    import random as _random

    import pathtrace as pt

    rng = _random.Random(seed)

    def sample(point, direction):
        # Average a few jittered paths per direction for stability.
        acc = np.zeros(3)
        for _ in range(2):
            colour, _rays = pt._trace(scene, point, direction, bounces, rng)
            acc += np.asarray(colour)
        return tuple(acc / 2.0)

    if not visibility:
        return ProbeGrid.from_function(sample, bounds, resolution, samples)
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    cap = float(max_distance) if max_distance else float(
        np.linalg.norm(hi - lo)) * 2.0

    def distance(point, direction):
        hit = scene.intersect(point, direction)
        return min(hit.t, cap) if hit is not None else cap

    def valid(point):
        return not any(
            np.linalg.norm(np.asarray(point) - np.asarray(sp.center))
            < sp.radius for sp in getattr(scene, "spheres", ()))

    return ProbeGrid.from_function(sample, bounds, resolution, samples,
                                   distance_fn=distance, validity_fn=valid)


_FACES = (  # (forward, up) per cubemap face: +X,-X,+Y,-Y,+Z,-Z
    ((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)),
    ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)),
    ((0, 0, 1), (0, 1, 0)), ((0, 0, -1), (0, -1, 0)))


_FACE_FWD = np.array([f[0] for f in _FACES], float)
_FACE_UP = np.array([f[1] for f in _FACES], float)


class ReflectionProbe:
    """Cubemap reflection probe with roughness mip chain (prefiltered).

    Depth beyond a plain cubemap: box projection (parallax correction
    for room-sized probes, Blender/Eevee style), influence falloff for
    blending several probes (ReflectionProbeSet), a true GGX
    importance-sampled prefilter (prefilter_ggx) instead of box blur,
    vectorised sample_batch, and specular() with Fresnel.
    """

    def __init__(self, center, faces, box=None, influence_radius=None,
                 blend=0.5, intensity=1.0, clipping_start=0.01,
                 clipping_end=1000.0):
        faces = np.asarray(faces, dtype=np.float64)
        if faces.ndim != 4 or faces.shape[0] != 6 or faces.shape[3] != 3 \
                or faces.shape[1] != faces.shape[2]:
            raise ValueError(f"faces must be (6,S,S,3), got {faces.shape}.")
        self.center = tuple(float(c) for c in center)
        self.size = faces.shape[1]
        self.mips = [faces]
        level = faces
        while level.shape[1] > 1:
            s = level.shape[1] // 2
            level = level[:, :2 * s, :2 * s].reshape(
                6, s, 2, s, 2, 3).mean(axis=(2, 4))
            self.mips.append(level)
        self.box = None
        if box is not None:
            blo = np.asarray(box[0], float)
            bhi = np.asarray(box[1], float)
            if blo.shape != (3,) or bhi.shape != (3,) or np.any(bhi <= blo):
                raise ValueError(f"box must be ((x0,y0,z0),(x1,y1,z1)) "
                                 f"with max > min, got {box!r}.")
            self.box = (blo, bhi)
        if influence_radius is not None and influence_radius <= 0:
            raise ValueError("influence_radius must be > 0, e.g. 4.0.")
        if blend < 0:
            raise ValueError(f"blend must be >= 0, got {blend!r}.")
        self.influence_radius = influence_radius
        self.blend = float(blend)
        if intensity < 0:
            raise ValueError(f"probe intensity must be >= 0, got {intensity!r}.")
        if not 0 < clipping_start < clipping_end:
            raise ValueError("probe clipping must satisfy 0 < start < end "
                             f"(Eevee cubemap clipping), got "
                             f"{clipping_start}/{clipping_end}.")
        self.intensity = float(intensity)
        self.clipping_start = float(clipping_start)
        self.clipping_end = float(clipping_end)

    @classmethod
    def capture(cls, scene, center=(0.0, 0.0, 1.0), size=32, bounces=2,
                seed=3, box=None, influence_radius=None, blend=0.5,
                ggx=False, ggx_samples=256):
        """Render 6 faces from a pathtrace Scene at `center`.
        ggx=True replaces box-blur mips with a GGX prefilter."""
        import random as _random

        import pathtrace as pt

        if size < 4 or size & (size - 1):
            raise ValueError(f"size must be a power of two >= 4, got "
                             f"{size!r}. Example: size=64.")
        rng = _random.Random(seed)
        faces = np.zeros((6, size, size, 3))
        for f, (fwd, up) in enumerate(_FACES):
            fwd = np.asarray(fwd, float)
            right = np.cross(fwd, np.asarray(up, float))
            true_up = np.cross(right, fwd)
            for y in range(size):
                for x in range(size):
                    u = 2 * (x + 0.5) / size - 1
                    v = 1 - 2 * (y + 0.5) / size
                    d = fwd + right * u + true_up * v
                    d = tuple(d / np.linalg.norm(d))
                    colour, _ = pt._trace(scene, tuple(center), d,
                                          bounces, rng)
                    faces[f, y, x] = colour
        probe = cls(center, faces, box=box,
                    influence_radius=influence_radius, blend=blend)
        return probe.prefilter_ggx(ggx_samples) if ggx else probe

    # -- direction helpers ---------------------------------------------
    def project_direction(self, point, direction):
        """Box-projected sample direction: intersect the reflection ray
        from `point` with the probe box, then aim from the probe centre
        at that hit. Without a box (or point outside it) the direction
        is returned unchanged. This is what stops reflections sliding
        as if the room were infinitely far away."""
        d = np.asarray(direction, dtype=np.float64)
        d = d / np.linalg.norm(d)
        if self.box is None:
            return d
        p = np.asarray(point, dtype=np.float64)
        lo, hi = self.box
        if np.any(p < lo) or np.any(p > hi):
            return d
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d > 0, (hi - p) / np.where(d == 0, 1, d),
                         (lo - p) / np.where(d == 0, 1, d))
        t = np.where(d == 0, np.inf, t)
        hit = p + d * t.min()
        out = hit - np.asarray(self.center)
        norm = np.linalg.norm(out)
        return out / norm if norm > 1e-12 else d

    def influence_weight(self, point):
        """0..1 blend weight at point: 1 well inside the influence
        sphere/box, smooth falloff across the blend band, 0 outside.
        No influence set -> always 1."""
        p = np.asarray(point, dtype=np.float64)
        if self.influence_radius is not None:
            dist = float(np.linalg.norm(p - np.asarray(self.center)))
            inner = max(self.influence_radius - self.blend, 0.0)
            if dist <= inner:
                return 1.0
            if dist >= self.influence_radius or self.blend == 0:
                return 0.0
            t = (self.influence_radius - dist) / self.blend
            return float(t * t * (3 - 2 * t))       # smoothstep
        if self.box is not None and self.blend > 0:
            lo, hi = self.box
            depth = min(np.min(p - lo), np.min(hi - p))  # >0 inside
            if depth >= self.blend:
                return 1.0
            if depth <= -self.blend:
                return 0.0
            t = (depth + self.blend) / (2 * self.blend)
            return float(t * t * (3 - 2 * t))
        return 1.0

    # -- sampling --------------------------------------------------------
    def sample_batch(self, directions, roughness=0.0):
        """sample() for (N,3) directions; roughness scalar or (N,).
        -> (N,3) linear RGB."""
        d = np.asarray(directions, dtype=np.float64)
        if d.ndim != 2 or d.shape[1] != 3:
            raise ValueError(f"directions must be (N,3), got {d.shape}.")
        norms = np.linalg.norm(d, axis=1)
        if np.any(norms == 0):
            raise ValueError("directions must be non-zero, e.g. (0,0,1).")
        d = d / norms[:, None]
        rough = np.broadcast_to(np.asarray(roughness, dtype=np.float64),
                                (len(d),)).astype(np.float64)
        if np.any((rough < 0) | (rough > 1)):
            raise ValueError("roughness must be 0..1.")
        axis = np.argmax(np.abs(d), axis=1)
        face = axis * 2 + (d[np.arange(len(d)), axis] <= 0)
        fwd = _FACE_FWD[face]
        up = _FACE_UP[face]
        right = np.cross(fwd, up)
        true_up = np.cross(right, fwd)
        denom = np.einsum("ij,ij->i", d, fwd)
        u = np.einsum("ij,ij->i", d, right) / denom
        v = np.einsum("ij,ij->i", d, true_up) / denom
        level = rough * (len(self.mips) - 1)
        lo_lvl = np.floor(level).astype(int)
        hi_lvl = np.minimum(lo_lvl + 1, len(self.mips) - 1)
        frac = level - lo_lvl

        def bilinear(lvls):
            out = np.zeros((len(d), 3))
            for lvl in np.unique(lvls):
                mask = lvls == lvl
                img = self.mips[lvl][face[mask]]     # (M,S,S,3)
                s = img.shape[1]
                fx = np.clip((u[mask] + 1) / 2 * s - 0.5, 0, s - 1)
                fy = np.clip((1 - v[mask]) / 2 * s - 0.5, 0, s - 1)
                x0, y0 = fx.astype(int), fy.astype(int)
                x1 = np.minimum(x0 + 1, s - 1)
                y1 = np.minimum(y0 + 1, s - 1)
                tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
                m = np.arange(mask.sum())
                out[mask] = ((img[m, y0, x0] * (1 - tx)
                              + img[m, y0, x1] * tx) * (1 - ty)
                             + (img[m, y1, x0] * (1 - tx)
                                + img[m, y1, x1] * tx) * ty)
            return out

        out = bilinear(lo_lvl) * (1 - frac)[:, None] \
            + bilinear(hi_lvl) * frac[:, None]
        return np.maximum(out, 0.0) * self.intensity

    def sample(self, direction, roughness=0.0):
        """Prefiltered radiance along direction; roughness 0..1 picks mip."""
        if np.linalg.norm(np.asarray(direction, float)) == 0:
            raise ValueError("direction must be non-zero, e.g. (0,0,1).")
        if not 0.0 <= roughness <= 1.0:
            raise ValueError(f"roughness must be 0..1, got {roughness!r}.")
        return tuple(self.sample_batch(
            np.asarray(direction, float)[None, :], roughness)[0])

    def sample_at(self, point, direction, roughness=0.0):
        """sample() with box projection from the shading point."""
        return self.sample(self.project_direction(point, direction),
                           roughness)

    def specular(self, point, normal, view_dir, roughness=0.3,
                 f0=(0.04, 0.04, 0.04)):
        """Glossy reflection at a surface point: reflect view about the
        normal, box-project, sample the roughness mip, apply Schlick
        Fresnel with f0 (0.04 dielectric, ~1 metals tinted)."""
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        v = np.asarray(view_dir, float)   # surface -> camera
        v = v / np.linalg.norm(v)
        refl = 2 * np.dot(n, v) * n - v
        env = np.array(self.sample_at(point, refl, roughness))
        cos = max(float(np.dot(n, v)), 0.0)
        fresnel = np.asarray(f0, float) + \
            (1 - np.asarray(f0, float)) * (1 - cos) ** 5
        return tuple(env * fresnel)

    def prefilter_ggx(self, samples=256):
        """New probe whose mips are a true GGX prefilter (Karis split-
        sum, N=V=R, Hammersley importance sampling of the source
        cubemap) instead of box blur. Level 0 is unchanged; roughness
        r maps to mip r*(levels-1) exactly as sample() expects.
        Constant environments are preserved exactly at every mip."""
        if samples < 16:
            raise ValueError(f"samples must be >= 16, got {samples!r}.")
        # Hammersley points + GGX half-vectors per roughness level.
        i = np.arange(samples)
        bits = np.zeros(samples, dtype=np.uint32)
        x = i.astype(np.uint32)
        for b in range(32):
            bits |= ((x >> b) & 1) << (31 - b)
        xi = np.stack([(i + 0.5) / samples,
                       bits.astype(np.float64) / 2 ** 32], axis=1)
        probe = ReflectionProbe(self.center, self.mips[0], box=self.box,
                                influence_radius=self.influence_radius,
                                blend=self.blend, intensity=self.intensity,
                                clipping_start=self.clipping_start,
                                clipping_end=self.clipping_end)
        levels = len(self.mips)
        for lvl in range(1, levels):
            rough = lvl / (levels - 1)
            alpha = rough * rough
            phi = 2 * math.pi * xi[:, 0]
            cos_t = np.sqrt((1 - xi[:, 1]) /
                            (1 + (alpha * alpha - 1) * xi[:, 1]))
            sin_t = np.sqrt(1 - cos_t ** 2)
            half = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi),
                             cos_t], axis=1)          # tangent, N=+Z
            size = self.mips[lvl].shape[1]
            out = np.zeros((6, size, size, 3))
            for f, (fwd, up) in enumerate(_FACES):
                fwd = np.asarray(fwd, float)
                right = np.cross(fwd, np.asarray(up, float))
                true_up = np.cross(right, fwd)
                us, vs = np.meshgrid(
                    2 * (np.arange(size) + 0.5) / size - 1,
                    1 - 2 * (np.arange(size) + 0.5) / size)
                normals = (fwd + right * us[..., None]
                           + true_up * vs[..., None]).reshape(-1, 3)
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
                # Tangent frame per texel (arbitrary stable up).
                ref = np.where(np.abs(normals[:, 2:3]) < 0.99,
                               np.array([0.0, 0.0, 1.0]),
                               np.array([1.0, 0.0, 0.0]))
                tang = np.cross(ref, normals)
                tang /= np.linalg.norm(tang, axis=1, keepdims=True)
                bitang = np.cross(normals, tang)
                # (texels, samples, 3) half vectors in world space.
                h = (tang[:, None] * half[None, :, 0, None]
                     + bitang[:, None] * half[None, :, 1, None]
                     + normals[:, None] * half[None, :, 2, None])
                vdot_h = np.einsum("ij,ikj->ik", normals, h)
                light = 2 * vdot_h[..., None] * h - normals[:, None]
                ndotl = np.maximum(
                    np.einsum("ij,ikj->ik", normals, light), 0.0)
                rad = self.sample_batch(
                    light.reshape(-1, 3), 0.0).reshape(
                        len(normals), samples, 3) / max(self.intensity, 1e-12)
                out[f] = (np.einsum("ik,ikj->ij", ndotl, rad) /
                          np.maximum(ndotl.sum(axis=1, keepdims=True),
                                     1e-12)).reshape(size, size, 3)
            probe.mips[lvl] = out
        return probe

    def to_sh(self, samples=512):
        """Diffuse SH of this probe (for mixing reflection + irradiance)."""
        dirs = fibonacci_sphere(samples)
        rad = np.array([self.sample(tuple(d), roughness=0.0) for d in dirs])
        return SH.from_samples(dirs, rad)

    def stats(self):
        return {"center": self.center, "size": self.size,
                "mip_levels": len(self.mips),
                "box_projection": self.box is not None,
                "influence_radius": self.influence_radius,
                "memory_bytes": int(sum(m.nbytes for m in self.mips))}

    def save(self, path):
        if not str(path).endswith(".npz"):
            raise ValueError(f"reflection probe path must end .npz, "
                             f"got {path!r}.")
        np.savez_compressed(
            path, faces=self.mips[0], center=np.array(self.center),
            box=(np.stack(self.box) if self.box is not None
                 else np.full((2, 3), np.nan)),
            influence_radius=(self.influence_radius
                              if self.influence_radius is not None
                              else -1.0),
            blend=self.blend)
        return str(path)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            box = data["box"]
            radius = float(data["influence_radius"])
            return cls(tuple(data["center"]), data["faces"],
                       box=None if np.isnan(box).any() else
                       (box[0], box[1]),
                       influence_radius=radius if radius > 0 else None,
                       blend=float(data["blend"]))


class ReflectionProbeSet:
    """Several reflection probes blended by influence (Eevee cubemap
    probe blending): weights normalise, ambient fills any remainder
    where no probe reaches, so a point is never black by accident."""

    def __init__(self, probes, ambient=(0.0, 0.0, 0.0)):
        probes = list(probes)
        if not probes:
            raise ValueError("ReflectionProbeSet needs >= 1 probe, "
                             "e.g. ReflectionProbeSet([probe]).")
        self.probes = probes
        self.ambient = np.asarray(ambient, dtype=np.float64)

    def weights(self, point):
        return [p.influence_weight(point) for p in self.probes]

    def sample(self, point, direction, roughness=0.0):
        ws = self.weights(point)
        total = sum(ws)
        acc = np.zeros(3)
        for probe, w in zip(self.probes, ws):
            if w > 0:
                acc += w * np.array(probe.sample_at(point, direction,
                                                     roughness))
        if total < 1.0:
            acc += (1.0 - total) * self.ambient
            total = 1.0
        return tuple(acc / total)

    def specular(self, point, normal, view_dir, roughness=0.3,
                 f0=(0.04, 0.04, 0.04)):
        ws = self.weights(point)
        total = sum(ws)
        acc = np.zeros(3)
        for probe, w in zip(self.probes, ws):
            if w > 0:
                acc += w * np.array(probe.specular(
                    point, normal, view_dir, roughness, f0))
        if total < 1.0:
            n = np.asarray(normal, float)
            n = n / np.linalg.norm(n)
            v = np.asarray(view_dir, float)
            v = v / np.linalg.norm(v)
            cos = max(float(np.dot(n, v)), 0.0)
            fresnel = np.asarray(f0, float) + \
                (1 - np.asarray(f0, float)) * (1 - cos) ** 5
            acc += (1.0 - total) * self.ambient * fresnel
            total = 1.0
        return tuple(acc / total)


def shade_point(grid=None, reflections=None, *, point, normal, view_dir,
                albedo=(0.8, 0.8, 0.8), roughness=0.3,
                f0=(0.04, 0.04, 0.04)):
    """One-call baked-GI shading: diffuse from an irradiance ProbeGrid
    plus glossy from a ReflectionProbe/Set. Returns dict with
    diffuse/specular/total linear RGB tuples."""
    diffuse = grid.diffuse_gi(point, normal, albedo) \
        if grid is not None else (0.0, 0.0, 0.0)
    specular = reflections.specular(point, normal, view_dir, roughness,
                                    f0) if reflections is not None \
        else (0.0, 0.0, 0.0)
    total = tuple(np.array(diffuse) + np.array(specular))
    return {"diffuse": diffuse, "specular": specular, "total": total}

# --------------------- Eevee probe objects: plane / volume / settings
class ReflectionPlane:
    """Blender/Eevee Reflection Plane probe: planar reflection for
    floors/water. Mirrors points/directions about the plane, with
    influence falloff, clip offset (hide geometry below the plane) and
    backface culling flag. ``capture(fn)`` renders the mirrored view
    from fn(point, direction)->RGB into a texture sampled by
    reflect_uv(); without capture, sample() evaluates fn live via
    ``scene_fn`` if given."""

    def __init__(self, center=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
                 size=(4.0, 4.0), falloff=1.0, clip_offset=0.01,
                 backface_culling=True, intensity=1.0):
        self.center = np.asarray(center, float)
        n = np.asarray(normal, float)
        if np.linalg.norm(n) < 1e-12:
            raise ValueError("reflection plane normal must be non-zero.")
        self.normal = n / np.linalg.norm(n)
        if min(size) <= 0 or falloff < 0 or intensity < 0:
            raise ValueError("plane size must be > 0, falloff/intensity >= 0.")
        self.size = tuple(float(v) for v in size)
        self.falloff = float(falloff)
        self.clip_offset = float(clip_offset)
        self.backface_culling = bool(backface_culling)
        self.intensity = float(intensity)
        helper = np.array([0.0, 0.0, 1.0]) if abs(self.normal[2]) < 0.9 \
            else np.array([0.0, 1.0, 0.0])
        self.right = np.cross(self.normal, helper)
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.normal)
        self.texture = None

    def reflect_point(self, point):
        p = np.asarray(point, float)
        d = float(np.dot(p - self.center, self.normal))
        return tuple(p - 2 * d * self.normal)

    def reflect_direction(self, direction):
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        return tuple(d - 2 * np.dot(d, self.normal) * self.normal)

    def distance(self, point):
        """Signed distance above the plane."""
        return float(np.dot(np.asarray(point, float) - self.center,
                            self.normal))

    def is_clipped(self, point):
        """True when point is below plane+clip_offset (not reflected)."""
        return self.distance(point) < -self.clip_offset

    def influence_weight(self, point):
        """1 over the plane rect, smooth falloff outside its edges and
        with height above the plane; 0 behind it (backface culling)."""
        p = np.asarray(point, float)
        rel = p - self.center
        h = float(np.dot(rel, self.normal))
        if self.backface_culling and h < 0:
            return 0.0
        u = abs(float(np.dot(rel, self.right))) - self.size[0] / 2
        v = abs(float(np.dot(rel, self.up))) - self.size[1] / 2
        outside = max(u, v, 0.0)
        if self.falloff <= 0:
            return 1.0 if outside == 0 else 0.0
        t = min(1.0, max(0.0, 1.0 - outside / self.falloff))
        return float(t * t * (3 - 2 * t))

    def capture(self, fn, resolution=32):
        """Render mirrored radiance: for each texel, cast from the
        mirrored texel point along the mirrored normal via
        fn(point, direction). Stores texture (res,res,3)."""
        if resolution < 2:
            raise ValueError("plane capture resolution must be >= 2.")
        tex = np.zeros((resolution, resolution, 3))
        for y in range(resolution):
            for x in range(resolution):
                u = (x + 0.5) / resolution - 0.5
                v = (y + 0.5) / resolution - 0.5
                p = self.center + self.right * u * self.size[0] \
                    + self.up * v * self.size[1]
                origin = np.asarray(self.reflect_point(
                    p + self.normal * max(self.clip_offset, 1e-3)))
                tex[y, x] = fn(tuple(origin),
                               self.reflect_direction(self.normal))
        self.texture = tex
        return self

    def sample(self, point, view_dir, roughness=0.0):
        """Planar reflection colour at a surface point: reflect the
        view about the plane normal, look up the captured texture at
        the projected UV (roughness box-blurs via mip-style downsample
        average of a small neighbourhood). Black without capture."""
        if self.texture is None:
            return (0.0, 0.0, 0.0)
        v = np.asarray(view_dir, float)
        v = v / np.linalg.norm(v)
        refl = 2 * np.dot(self.normal, v) * self.normal - v
        p = np.asarray(point, float)
        # Intersect reflection ray with the plane for UV.
        denom = float(np.dot(refl, self.normal))
        if abs(denom) < 1e-9:
            hit = p
        else:
            t = float(np.dot(self.center - p, self.normal)) / denom
            hit = p + refl * max(t, 0.0)
        rel = hit - self.center
        u = float(np.dot(rel, self.right)) / self.size[0] + 0.5
        w = float(np.dot(rel, self.up)) / self.size[1] + 0.5
        tex = self.texture
        res = tex.shape[0]
        rad = int(round(min(1.0, max(0.0, roughness)) * 4))
        cx = min(res - 1, max(0, int(u * res)))
        cy = min(res - 1, max(0, int(w * res)))
        patch = tex[max(0, cy - rad):cy + rad + 1,
                    max(0, cx - rad):cx + rad + 1]
        return tuple(patch.reshape(-1, 3).mean(axis=0)
                     * self.intensity * self.influence_weight(point))


class IrradianceVolume:
    """Blender/Eevee Irradiance Volume probe object wrapping a
    ProbeGrid with intensity, falloff (edge fade outside the volume),
    bias (leak-reduction normal offset) and clipping settings."""

    def __init__(self, grid, intensity=1.0, falloff=0.5, bias=0.05,
                 clipping_start=0.01, clipping_end=1000.0):
        if intensity < 0 or falloff < 0 or bias < 0:
            raise ValueError("volume intensity/falloff/bias must be >= 0.")
        if not 0 < clipping_start < clipping_end:
            raise ValueError("volume clipping must satisfy 0 < start < end.")
        self.grid = grid
        self.intensity = float(intensity)
        self.falloff = float(falloff)
        self.bias = float(bias)
        self.clipping_start = float(clipping_start)
        self.clipping_end = float(clipping_end)

    def influence_weight(self, point):
        p = np.asarray(point, float)
        outside = np.maximum(np.maximum(self.grid.lo - p, p - self.grid.hi), 0)
        d = float(np.linalg.norm(outside))
        if d == 0:
            return 1.0
        if self.falloff <= 0 or d >= self.falloff:
            return 0.0
        t = 1.0 - d / self.falloff
        return float(t * t * (3 - 2 * t))

    def irradiance(self, point, normal):
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        biased = np.asarray(point, float) + n * self.bias
        return tuple(self.grid.irradiance(tuple(biased), tuple(n))
                     * self.intensity * self.influence_weight(point))

    def diffuse_gi(self, point, normal, albedo):
        alb = np.asarray(albedo, float)
        return tuple(alb / math.pi * np.asarray(
            self.irradiance(point, normal)))


CubemapProbe = ReflectionProbe  # Blender name for the same object


class ProbeBakeSettings:
    """Eevee indirect-light bake settings with a memory estimate, so
    an agent can pick resolution before baking (cubemap size, irradiance
    grid resolution, samples, bounces, visibility/clipping)."""

    def __init__(self, cubemap_size=256, grid_resolution=(8, 8, 4),
                 samples=256, bounces=2, visibility=True,
                 clipping_start=0.01, clipping_end=1000.0):
        if cubemap_size < 4 or cubemap_size & (cubemap_size - 1):
            raise ValueError("cubemap_size must be a power of two >= 4.")
        res = tuple(int(r) for r in grid_resolution)
        if len(res) != 3 or min(res) < 1:
            raise ValueError("grid_resolution must be 3 ints >= 1.")
        if samples < 8 or bounces < 0:
            raise ValueError("samples >= 8 and bounces >= 0 required.")
        if not 0 < clipping_start < clipping_end:
            raise ValueError("clipping must satisfy 0 < start < end.")
        self.cubemap_size = int(cubemap_size)
        self.grid_resolution = res
        self.samples = int(samples)
        self.bounces = int(bounces)
        self.visibility = bool(visibility)
        self.clipping_start = float(clipping_start)
        self.clipping_end = float(clipping_end)

    def memory_bytes(self, cubemap_probes=1):
        grid = int(np.prod(self.grid_resolution)) * (9 * 3 + (9 * 2 if self.visibility else 0)) * 8
        mips = sum((self.cubemap_size >> i) ** 2 for i in range(20)
                   if (self.cubemap_size >> i) >= 1)
        cube = cubemap_probes * 6 * mips * 3 * 8
        return {"grid_bytes": grid, "cubemap_bytes": cube,
                "total_bytes": grid + cube}

    def bake_rays(self):
        """Rays a full bake traces (grid probes x samples + cubemaps)."""
        return {"grid_rays": int(np.prod(self.grid_resolution)) * self.samples,
                "cubemap_rays_per_probe": 6 * self.cubemap_size ** 2}

