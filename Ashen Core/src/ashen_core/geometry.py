"""Original metric primitive and surface constructors.

Every primitive carries UVs (u right, v up, mostly 0..1 per face/part) so
Material.texture renders on it directly; untextured rendering is unchanged.
"""
import math
import numpy as np
from .scene import Mesh


def _expanded(points, faces, corner_uvs=None):
    points = np.asarray(points, dtype='f4')
    indices = np.asarray(faces)
    poly = points[indices]
    normals = np.cross(poly[:,1]-poly[:,0], poly[:,2]-poly[:,0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError("degenerate triangle")
    uvs = None if corner_uvs is None else np.asarray(corner_uvs, dtype='f4').reshape(-1,2)
    return Mesh(poly.reshape(-1,3), np.repeat(normals / lengths[:,None], 3, axis=0), uvs)


def triangles(vertices, faces, uvs=None):
    """Indexed triangles; uvs (optional) is one (u, v) per vertex."""
    points = np.asarray(vertices, dtype='f4')
    indices = np.asarray(faces)
    if points.ndim != 2 or points.shape[1] != 3 or indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError("expected XYZ vertices and triples of zero-based indices")
    if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(points)):
        raise ValueError("face index outside vertex array")
    corner_uvs = None
    if uvs is not None:
        uv = np.asarray(uvs, dtype='f4')
        if uv.shape != (len(points), 2):
            raise ValueError("uvs must be one (u, v) per vertex")
        corner_uvs = uv[indices]
    return _expanded(points, indices, corner_uvs)


def prism(profile, depth):
    """Extrude a convex CCW polygon in XZ around the Y origin.

    Cap UVs map the profile bounding box to 0..1; side UVs run u along
    the profile perimeter (0..1 around) and v across the depth.
    """
    if not depth > 0 or len(profile) < 3:
        raise ValueError("prism requires a polygon and positive depth")
    points = [(x, y, z) for y in (-depth/2, depth/2) for x,z in profile]
    n = len(profile)
    xs = [p[0] for p in profile]; zs = [p[1] for p in profile]
    span_x = max(max(xs)-min(xs), 1e-9); span_z = max(max(zs)-min(zs), 1e-9)
    cap_uv = [((x-min(xs))/span_x, (z-min(zs))/span_z) for x,z in profile]
    perimeter = [0.0]
    for i in range(n):
        a, b = profile[i], profile[(i+1) % n]
        perimeter.append(perimeter[-1] + math.hypot(b[0]-a[0], b[1]-a[1]))
    total = max(perimeter[-1], 1e-9)
    faces, corner_uvs = [], []
    for i in range(1,n-1):
        faces.extend([(0,i,i+1),(n,n+i+1,n+i)])
        corner_uvs.extend([cap_uv[0],cap_uv[i],cap_uv[i+1],
                           cap_uv[0],cap_uv[i+1],cap_uv[i]])
    for i in range(n):
        j = (i+1) % n
        u0, u1 = perimeter[i]/total, perimeter[i+1]/total
        faces.extend([(i,n+i,n+j),(i,n+j,j)])
        corner_uvs.extend([(u0,0),(u0,1),(u1,1),(u0,0),(u1,1),(u1,0)])
    return _expanded(points, faces, corner_uvs)


def box(width=1, depth=1, height=1):
    if min(width,depth,height) <= 0:
        raise ValueError("box dimensions must be positive")
    x = width/2
    return prism([(-x,0),(x,0),(x,height),(-x,height)],depth)


def lathe(profile, sides=48):
    """Revolve [(radius,z), ...] about Z, with closed ends and flat facets.

    Side UVs: u around (0..1, seam wraps), v along the profile rows.
    Cap UVs are planar over the end ring's bounding disc.
    """
    if sides < 3 or len(profile) < 2 or any(r <= 0 for r,z in profile):
        raise ValueError("lathe requires positive radii, two rings and at least three sides")
    verts = [(r*math.cos(i*math.tau/sides), r*math.sin(i*math.tau/sides), z)
             for r,z in profile for i in range(sides)]
    faces, corner_uvs = [], []
    rows = len(profile)
    for row in range(rows-1):
        v0, v1 = row/(rows-1), (row+1)/(rows-1)
        for i in range(sides):
            a, b = row*sides+i, row*sides+(i+1)%sides
            u0, u1 = i/sides, (i+1)/sides
            faces.extend([(a,b,b+sides),(a,b+sides,a+sides)])
            corner_uvs.extend([(u0,v0),(u1,v0),(u1,v1),(u0,v0),(u1,v1),(u0,v1)])
    top = (rows-1)*sides
    def cap_uv(index):
        x, y, _ = verts[index]
        r = max(profile[0][0] if index < sides else profile[-1][0], 1e-9)
        return (0.5+x/(2*r), 0.5+y/(2*r))
    for i in range(1,sides-1):
        faces.extend([(0,i+1,i),(top,top+i,top+i+1)])
        corner_uvs.extend([cap_uv(0),cap_uv(i+1),cap_uv(i),
                           cap_uv(top),cap_uv(top+i),cap_uv(top+i+1)])
    return _expanded(verts,faces,corner_uvs)


def cylinder(radius=0.5, height=1, sides=48):
    if height <= 0:
        raise ValueError("height must be positive")
    return lathe([(radius,0),(radius,height)],sides)


def ring(radius, tube, segments=96, sides=10):
    """Smooth torus in the XY plane, centred on the origin.

    UVs: u around the main ring, v around the tube (both wrap 0..1).
    """
    if not radius > tube > 0 or min(segments,sides) < 3:
        raise ValueError("ring requires radius > tube > 0 and at least three subdivisions")
    verts, normals, faces, corner_uvs = [], [], [], []
    for i in range(segments):
        a = math.tau*i/segments
        for j in range(sides):
            b = math.tau*j/sides
            normal = (math.cos(a)*math.cos(b), math.sin(a)*math.cos(b), math.sin(b))
            normals.append(normal)
            verts.append((radius*math.cos(a)+tube*normal[0],radius*math.sin(a)+tube*normal[1],tube*normal[2]))
            k = i*sides+j
            m = ((i+1)%segments)*sides+j
            faces.extend([(k,m,((i+1)%segments)*sides+(j+1)%sides),(k,((i+1)%segments)*sides+(j+1)%sides,i*sides+(j+1)%sides)])
            u0,u1,v0,v1 = i/segments,(i+1)/segments,j/sides,(j+1)/sides
            corner_uvs.extend([(u0,v0),(u1,v0),(u1,v1),(u0,v0),(u1,v1),(u0,v1)])
    ids = np.asarray(faces).ravel()
    return Mesh(np.asarray(verts)[ids],np.asarray(normals)[ids],np.asarray(corner_uvs,dtype='f4'))
