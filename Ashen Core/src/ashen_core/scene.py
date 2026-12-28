"""Scene data and coordinate conventions for Ashen Core."""
from dataclasses import dataclass, field
import math

import numpy as np


def vector(value, name):
    # Pure-math fast path (this runs several times per frame);
    # numpy fallback keeps the exact validation for array inputs.
    try:
        x, y, z = value
        x, y, z = float(x), float(y), float(z)
    except (TypeError, ValueError):
        result = np.asarray(value, dtype=float)
        if result.shape != (3,) or not np.isfinite(result).all():
            raise ValueError(f"{name} requires three finite numbers")
        return result
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{name} requires three finite numbers")
    return np.array([x, y, z])


def unit(value, name):
    result = vector(value, name)
    x, y, z = float(result[0]), float(result[1]), float(result[2])
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-9:
        raise ValueError(f"{name} must have nonzero length")
    return result / length


@dataclass(eq=False)
class Mesh:
    """Local triangle vertices/normals (+ optional UVs), expanded in draw order.

    uvs is N×2, one (u, v) per expanded corner; u right, v up (v=1 is the
    top of the image). None means untextured (renderer uses (0, 0)).
    """
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray | None = None

    def __post_init__(self):
        p, n = (np.asarray(data, dtype='f4') for data in (self.positions, self.normals))
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0 or len(p) % 3 or p.shape != n.shape:
            raise ValueError("Mesh needs N×3 positions and normals with N divisible by three")
        if not np.isfinite(p).all() or not np.isfinite(n).all() or np.any(np.linalg.norm(n, axis=1) < 1e-8):
            raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
        self.positions, self.normals = p, n
        if self.uvs is not None:
            uv = np.asarray(self.uvs, dtype='f4')
            if uv.shape != (len(p), 2) or not np.isfinite(uv).all():
                raise ValueError("Mesh uvs must be finite N×2, one (u, v) per corner")
            self.uvs = uv


@dataclass(frozen=True, eq=False)
class Texture:
    """8-bit albedo image for Material.texture. Row 0 is the TOP row.

    data is row-major bytes, len == width*height*channels (1, 3 or 4;
    a 4th channel is material alpha, used when alpha_mode is not
    'opaque'). color_space 'srgb' decodes
    to linear light in the shader; 'linear'/'non-color' samples raw.
    wrap: repeat|mirrored|clamp (per axis via wrap_u/wrap_v); filter:
    linear|nearest. uv_scale/uv_offset/uv_rotation (degrees, about the
    (0.5, 0.5) centre, then offset) transform mesh UVs before sampling.
    """
    width: int
    height: int
    data: bytes
    channels: int = 3
    color_space: str = "srgb"
    wrap: str = "repeat"
    wrap_u: str | None = None
    wrap_v: str | None = None
    filter: str = "linear"
    anisotropy: float = 1.0
    mipmaps: bool = True
    uv_scale: tuple = (1.0, 1.0)
    uv_offset: tuple = (0.0, 0.0)
    uv_rotation: float = 0.0
    uv_center: tuple = (0.5, 0.5)

    def __post_init__(self):
        if not (isinstance(self.width, int) and isinstance(self.height, int)
                and 1 <= self.width <= 16384 and 1 <= self.height <= 16384):
            raise ValueError("texture width/height must be integers in 1..16384")
        if self.channels not in (1, 3, 4):
            raise ValueError("texture channels must be 1, 3 or 4")
        object.__setattr__(self, "data", bytes(self.data))
        if len(self.data) != self.width * self.height * self.channels:
            raise ValueError(f"texture data is {len(self.data)} bytes, need "
                             f"{self.width * self.height * self.channels}")
        space = str(self.color_space).lower().replace("_", "-")
        if space not in ("srgb", "linear", "non-color"):
            raise ValueError("color_space must be 'srgb', 'linear' or 'non-color'")
        object.__setattr__(self, "color_space", space)
        for name in ("wrap", "wrap_u", "wrap_v"):
            value = getattr(self, name)
            if value is None:
                continue
            value = str(value).lower()
            if value not in ("repeat", "mirrored", "clamp"):
                raise ValueError(f"{name} must be repeat, mirrored or clamp")
            object.__setattr__(self, name, value)
        if str(self.filter).lower() not in ("linear", "nearest"):
            raise ValueError("filter must be 'linear' or 'nearest'")
        object.__setattr__(self, "filter", str(self.filter).lower())
        if not np.isfinite(self.anisotropy) or not 1 <= self.anisotropy <= 16:
            raise ValueError("anisotropy must lie between 1 and 16")
        for name in ("uv_scale", "uv_offset", "uv_center"):
            value = getattr(self, name)
            pair = (float(value), float(value)) if np.isscalar(value) else tuple(float(v) for v in value)
            if len(pair) != 2 or not np.isfinite(pair).all():
                raise ValueError(f"{name} must be a number or finite (u, v) pair")
            object.__setattr__(self, name, pair)
        if self.uv_scale[0] == 0 or self.uv_scale[1] == 0:
            raise ValueError("uv_scale components must be nonzero")
        if not np.isfinite(self.uv_rotation):
            raise ValueError("uv_rotation must be finite degrees")

    @property
    def wrap_modes(self):
        return (self.wrap_u or self.wrap, self.wrap_v or self.wrap)

    def transform_uvs(self, uvs):
        """Apply scale/rotation-about-centre/offset to an N×2 array."""
        uv = np.asarray(uvs, dtype=float)
        xy = (uv - self.uv_center) * self.uv_scale
        if self.uv_rotation:
            r = np.radians(self.uv_rotation)
            c, s = np.cos(r), np.sin(r)
            xy = xy @ np.array([[c, s], [-s, c]])
        return (xy + self.uv_center + self.uv_offset).astype('f4')


def _hex_linear(value, name):
    text = str(value).removeprefix("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise ValueError(f"{name} must be an RGB hex triplet such as #cb7545")
    rgb = np.array([int(text[i:i+2], 16) / 255 for i in (0, 2, 4)])
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _grain_np(p):
    """CPU twin of the surface shader's value-noise grain()."""
    cell = np.floor(p)
    f = p - cell
    f = f * f * (3.0 - 2.0 * f)
    b = np.mod(cell * np.array([.1031, .11369, .13787]), 1.0)
    b2 = b + np.array([.1031, .11369, .13787])
    b2 = b2 - (b2 >= 1.0)

    def corner(s, xy, z):
        d = xy + z * s + 19.19 * (s + z)
        return np.mod((s + 2.0 * d) * (z + d), 1.0)

    s = [b[:, 0] + b[:, 1], b2[:, 0] + b[:, 1],
         b[:, 0] + b2[:, 1], b2[:, 0] + b2[:, 1]]
    xy = [b[:, 0] * b[:, 1], b2[:, 0] * b[:, 1],
          b[:, 0] * b2[:, 1], b2[:, 0] * b2[:, 1]]
    c = [corner(s[i], xy[i], b[:, 2]) for i in range(4)] + \
        [corner(s[i], xy[i], b2[:, 2]) for i in range(4)]
    lo = (c[0] * (1 - f[:, 0]) + c[1] * f[:, 0]) * (1 - f[:, 1]) + \
         (c[2] * (1 - f[:, 0]) + c[3] * f[:, 0]) * f[:, 1]
    hi = (c[4] * (1 - f[:, 0]) + c[5] * f[:, 0]) * (1 - f[:, 1]) + \
         (c[6] * (1 - f[:, 0]) + c[7] * f[:, 0]) * f[:, 1]
    return lo * (1 - f[:, 2]) + hi * f[:, 2]


@dataclass(frozen=True)
class ProceduralNode:
    """World-space procedural texture node (wave19 A05), evaluated in
    the surface shader -- no UVs needed, seamless on any geometry.

    kind: 'noise' (fbm value noise, detail octaves), 'checker' (3D
    cells), 'wave' (bands along +X), 'voronoi' (cell-edge distance,
    dark borders). scale is features per world unit; distortion warps
    the domain with noise first; offset shifts the pattern in world
    units. The node factor f in [0,1] drives, in the shader:
    albedo x mix(color_a, color_b, f), roughness/metallic =
    mix(roughness_a, roughness_b, f) / mix(metallic_a, metallic_b, f)
    when both ends are set (else the scalar/map value stands), and a
    bump perturbation of the shading normal when bump != 0.
    factor(points) is the CPU twin (same formulas) for tests/tools.
    """
    kind: str = "noise"
    scale: float = 1.0
    detail: int = 4
    distortion: float = 0.0
    offset: tuple = (0.0, 0.0, 0.0)
    color_a: str = "#ffffff"
    color_b: str = "#ffffff"
    roughness_a: float | None = None
    roughness_b: float | None = None
    metallic_a: float | None = None
    metallic_b: float | None = None
    bump: float = 0.0

    KINDS = ("noise", "checker", "wave", "voronoi")

    def __post_init__(self):
        kind = str(self.kind).lower()
        if kind not in self.KINDS:
            raise ValueError(f"procedural kind must be one of {self.KINDS}")
        object.__setattr__(self, "kind", kind)
        if not np.isfinite(self.scale) or not 0 < self.scale <= 1000:
            raise ValueError("procedural scale must lie in (0, 1000]")
        if not isinstance(self.detail, int) or not 1 <= self.detail <= 8:
            raise ValueError("procedural detail must be an int in 1..8")
        if not np.isfinite(self.distortion) or not 0 <= self.distortion <= 10:
            raise ValueError("procedural distortion must lie in [0, 10]")
        object.__setattr__(self, "offset",
                           tuple(float(v) for v in vector(self.offset,
                                                          "procedural offset")))
        _hex_linear(self.color_a, "color_a")
        _hex_linear(self.color_b, "color_b")
        for name in ("roughness_a", "roughness_b", "metallic_a", "metallic_b"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and 0 <= value <= 1):
                raise ValueError(f"{name} must lie between 0 and 1 or be None")
        if not np.isfinite(self.bump) or not -4 <= self.bump <= 4:
            raise ValueError("procedural bump must lie in [-4, 4]")

    @property
    def params(self):
        """Hashable shader-parameter tuple (grouping/uniform key)."""
        def pair(a, b):
            return (-1.0, -1.0) if a is None or b is None else (float(a), float(b))
        return (self.KINDS.index(self.kind), float(self.scale), self.detail,
                float(self.distortion), self.offset,
                tuple(_hex_linear(self.color_a, "color_a")),
                tuple(_hex_linear(self.color_b, "color_b")),
                pair(self.roughness_a, self.roughness_b),
                pair(self.metallic_a, self.metallic_b), float(self.bump))

    def factor(self, points):
        """Node factor f in [0,1] at Nx3 world points (CPU twin)."""
        p = (np.asarray(points, dtype=float).reshape(-1, 3)
             + np.asarray(self.offset)) * self.scale
        if self.distortion:
            warp = np.stack([_grain_np(p + s)
                             for s in (11.3, 27.7, 43.1)], axis=1) - 0.5
            p = p + self.distortion * warp
        if self.kind == "noise":
            total, amp, norm, q = np.zeros(len(p)), 0.5, 0.0, p
            for _ in range(self.detail):
                total += amp * _grain_np(q)
                norm += amp
                amp *= 0.5
                q = q * 2.0
            return np.clip(total / norm, 0.0, 1.0)
        if self.kind == "checker":
            return np.mod(np.floor(p).sum(axis=1), 2.0)
        if self.kind == "wave":
            return 0.5 - 0.5 * np.cos(2.0 * np.pi * p[:, 0])
        # voronoi: F2-F1 edge distance to jittered cell points
        cell = np.floor(p)
        f1 = np.full(len(p), 1e9)
        f2 = np.full(len(p), 1e9)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    c = cell + (dx, dy, dz)
                    h = np.stack([
                        c @ (127.1, 311.7, 74.7), c @ (269.5, 183.3, 246.1),
                        c @ (113.5, 271.9, 124.6)], axis=1)
                    point = c + np.mod(np.sin(h) * 43758.5453, 1.0)
                    d = np.linalg.norm(point - p, axis=1)
                    f2 = np.minimum(f2, np.maximum(f1, d))
                    f1 = np.minimum(f1, d)
        return np.clip((f2 - f1) * 1.5, 0.0, 1.0)


@dataclass(frozen=True)
class Material:
    """PBR surface. All maps share the mesh UVs (one UV transform, taken
    from the first map present in albedo/emissive/normal/ao/alpha/
    roughness/metallic order), unless mapping='triplanar': then every
    map is sampled from the three world-axis planes (world_pos x
    triplanar_scale), blended by |normal|^triplanar_blend -- no UVs
    needed and no stretching on any face. Normal maps blend with the
    whiteout method in triplanar mode.

    emissive/emissive_strength/emissive_map: added radiance, unlit.
    alpha (x albedo-map alpha x alpha_map.r) with alpha_mode
    'opaque'|'mask' (discard below alpha_cutoff)|'blend' (sorted,
    depth-write off). transmission 0..1 refracts the already-drawn
    opaque scene (screen-space) with ior, thickness (refraction offset
    + attenuation depth) and attenuation_color. normal_map is tangent-
    space (OpenGL green-up), scaled by normal_strength. ao_map.r x
    occlusion, scaled by ao_strength, dims indirect (ambient/sky)
    light only, never the direct sun. roughness_map/metallic_map use
    the glTF ORM channels: roughness x map.g, metallic x map.b (a
    1-channel map reads the same value in every channel, so a plain
    grey roughness map works; set the scalar to 1 for raw map values).
    procedural is a ProceduralNode evaluated in-shader (see its docs).
    """
    color: str
    roughness: float = 0.7
    metallic: float = 0.0
    grain: float = 0.0
    reflection: float = 0.0
    texture: Texture | None = None
    emissive: str = "#000000"
    emissive_strength: float = 1.0
    emissive_map: Texture | None = None
    alpha: float = 1.0
    alpha_mode: str = "opaque"
    alpha_cutoff: float = 0.5
    alpha_map: Texture | None = None
    transmission: float = 0.0
    ior: float = 1.5
    thickness: float = 0.5
    attenuation_color: str = "#ffffff"
    normal_map: Texture | None = None
    normal_strength: float = 1.0
    ao_map: Texture | None = None
    ao_strength: float = 1.0
    occlusion: float = 1.0
    # Back faces are culled for opaque materials (closed-mesh fast
    # path); set True for open/single-surface geometry (cards,
    # sheets) that must render from both sides. Mask/blend materials
    # are never culled.
    double_sided: bool = False
    roughness_map: Texture | None = None
    metallic_map: Texture | None = None
    mapping: str = "uv"  # 'uv' | 'triplanar' (wave19 A05)
    triplanar_scale: float = 1.0
    triplanar_blend: float = 4.0
    procedural: ProceduralNode | None = None

    def __post_init__(self):
        _hex_linear(self.color, "color")
        _hex_linear(self.emissive, "emissive")
        _hex_linear(self.attenuation_color, "attenuation_color")
        if not all(0 <= x <= 1 for x in (self.roughness, self.metallic, self.grain,
                                          self.reflection, self.alpha, self.alpha_cutoff,
                                          self.transmission, self.ao_strength, self.occlusion)):
            raise ValueError("roughness, metallic, grain, reflection, alpha, alpha_cutoff, "
                             "transmission, ao_strength and occlusion must lie between 0 and 1")
        if not (np.isfinite(self.emissive_strength) and 0 <= self.emissive_strength <= 100):
            raise ValueError("emissive_strength must lie between 0 and 100")
        if not (np.isfinite(self.ior) and 1.0 <= self.ior <= 2.5):
            raise ValueError("ior must lie between 1.0 and 2.5")
        if not (np.isfinite(self.thickness) and 0 <= self.thickness <= 10):
            raise ValueError("thickness must lie between 0 and 10")
        if not (np.isfinite(self.normal_strength) and 0 <= self.normal_strength <= 4):
            raise ValueError("normal_strength must lie between 0 and 4")
        if not isinstance(self.double_sided, bool):
            raise ValueError("double_sided must be a bool")
        mode = str(self.alpha_mode).lower()
        if mode not in ("opaque", "mask", "blend"):
            raise ValueError("alpha_mode must be 'opaque', 'mask' or 'blend'")
        object.__setattr__(self, "alpha_mode", mode)
        for name in ("texture", "emissive_map", "alpha_map", "normal_map",
                     "ao_map", "roughness_map", "metallic_map"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Texture):
                raise ValueError(f"{name} must be an ashen_core Texture or None; "
                                 "colour multiplies the texel, so use #ffffff for the raw image")
        mapping = str(self.mapping).lower()
        if mapping not in ("uv", "triplanar"):
            raise ValueError("mapping must be 'uv' or 'triplanar'")
        object.__setattr__(self, "mapping", mapping)
        if not np.isfinite(self.triplanar_scale) \
                or not 0 < self.triplanar_scale <= 1000:
            raise ValueError("triplanar_scale must lie in (0, 1000]")
        if not np.isfinite(self.triplanar_blend) \
                or not 1 <= self.triplanar_blend <= 32:
            raise ValueError("triplanar_blend must lie in [1, 32]")
        if self.procedural is not None \
                and not isinstance(self.procedural, ProceduralNode):
            raise ValueError("procedural must be an ashen_core ProceduralNode or None")

    @property
    def maps(self):
        """(albedo, emissive, normal, ao, alpha, roughness, metallic)
        textures, any may be None."""
        return (self.texture, self.emissive_map, self.normal_map,
                self.ao_map, self.alpha_map, self.roughness_map,
                self.metallic_map)

    @property
    def surface_params(self):
        """Hashable per-draw surface state beyond the packed vertices:
        (mapping, triplanar_scale, triplanar_blend, procedural params).
        The renderer groups/uniforms by this, so two materials sharing
        maps but differing here never merge into one draw."""
        return (self.mapping, float(self.triplanar_scale),
                float(self.triplanar_blend),
                self.procedural.params if self.procedural else None)

    @property
    def is_transparent(self):
        return self.alpha_mode == "blend" or self.transmission > 0

    def linear_rgb(self):
        return _hex_linear(self.color, "color")

    def emissive_rgb(self):
        return _hex_linear(self.emissive, "emissive")

    def attenuation_rgb(self):
        return _hex_linear(self.attenuation_color, "attenuation_color")


@dataclass(frozen=True)
class Camera:
    eye: tuple
    target: tuple
    fov: float = 45
    near: float = 0.08
    far: float = 250

    @classmethod
    def look_at(cls, eye, target, fov=45, near=0.08, far=250):
        return cls(tuple(eye), tuple(target), fov, near, far)

    @classmethod
    def orbit(cls, target, radius, azimuth, elevation, fov=45):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("orbit radius must be positive")
        a, e = np.radians([azimuth, elevation])
        offset = radius * np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        return cls.look_at(vector(target, "target") + offset, target, fov)

    def matrix(self, aspect):
        if not 0 < self.near < self.far or not 1 < self.fov < 175 or not np.isfinite(self.far):
            raise ValueError("camera needs 0 < near < far and a vertical FOV in (1,175)")
        view = view_matrix(self.eye, self.target)
        focal = 1 / math.tan(math.radians(self.fov) / 2)
        n, f = self.near, self.far
        proj = np.array([[focal/aspect,0,0,0],[0,focal,0,0],[0,0,-(f+n)/(f-n),-2*f*n/(f-n)],[0,0,-1,0]])
        return proj @ view


def view_matrix(eye, target):
    eye = vector(eye, "eye")
    ahead = unit(vector(target, "target") - eye, "view direction")
    up = (0, 1, 0) if abs(ahead[2]) > 0.999 else (0, 0, 1)
    # Cross products in pure math: numpy small-array ops dominate
    # the per-frame CPU cost otherwise.
    ax, ay, az = (float(ahead[0]), float(ahead[1]), float(ahead[2]))
    ux, uy, uz = up
    rx, ry, rz = ay * uz - az * uy, az * ux - ax * uz, ax * uy - ay * ux
    rl = math.sqrt(rx * rx + ry * ry + rz * rz)
    if rl < 1e-9:
        raise ValueError("camera right must have nonzero length")
    rx, ry, rz = rx / rl, ry / rl, rz / rl
    # second axis = cross(right, ahead)
    sx, sy, sz = ry * az - rz * ay, rz * ax - rx * az, rx * ay - ry * ax
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    return np.array([
        [rx, ry, rz, -(rx * ex + ry * ey + rz * ez)],
        [sx, sy, sz, -(sx * ex + sy * ey + sz * ez)],
        [-ax, -ay, -az, ax * ex + ay * ey + az * ez],
        [0.0, 0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Sun:
    direction: tuple = (-0.55, -0.55, 0.8)
    power: float = 2.0
    color: tuple = (1.0, 0.86, 0.67)

    def __post_init__(self):
        unit(self.direction, "sun direction")
        if not np.isfinite(self.power) or self.power < 0 or (vector(self.color, "sun color") < 0).any():
            raise ValueError("sun intensity and linear color must be nonnegative")


@dataclass
class Instance:
    mesh: Mesh
    material: Material
    position: np.ndarray
    transform: np.ndarray
    casts_shadow: bool


@dataclass
class Scene:
    sun: Sun = field(default_factory=Sun)
    ambient: float = 0.39
    fog: float = 0.009
    horizon: tuple = (0.62, 0.69, 0.68)
    zenith: tuple = (0.10, 0.23, 0.36)
    reflection_z: float | None = None
    surface_time: float = 0.0
    objects: list = field(default_factory=list, init=False)

    def add(self, mesh, material, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True):
        if not isinstance(mesh, Mesh) or not isinstance(material, Material):
            raise TypeError("add requires a Mesh and Material")
        angles = np.radians(vector(rotation, "rotation"))
        sx, sy, sz = np.sin(angles)
        cx, cy, cz = np.cos(angles)
        rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
        sizes = np.full(3, scale, dtype=float) if np.isscalar(scale) else vector(scale, "scale")
        if not np.isfinite(sizes).all() or np.any(sizes <= 0):
            raise ValueError("scale must be finite and positive")
        instance = Instance(mesh, material, vector(position, "position"), rz @ ry @ rx @ np.diag(sizes), bool(casts_shadow))
        self.objects.append(instance)
        return instance
