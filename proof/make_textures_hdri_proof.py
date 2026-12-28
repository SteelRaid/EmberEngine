"""Proof: textures + HDRI wired into the pathtrace render path.

    python contrib/ashen_easy/proof/make_textures_hdri_proof.py

Writes proof/textures_hdri.png (+ the .hdr it loaded and the brick .png).
sun_power=0 on purpose: ALL light comes from the HDRI environment
(importance-sampled next-event estimation) -- background softbox/panels,
reflections on the wave sphere and diffuse shading are the environment.

Left->right spheres: checker (nearest), noise+bump stone, voronoi+normal
map, wave glossy metal reflecting the HDRI; front: gradient albedo with a
noise roughness map. Floor: brick PNG loaded from disk, UV-tiled.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
import pathtrace as pt  # noqa: E402
import textures as tx  # noqa: E402


def main(width=256, height=144, spp=16):
    # HDRI: build studio env, save Radiance .hdr, load it back from disk.
    hdr_path = os.path.join(_HERE, "textures_hdri.hdr")
    tx.procedural_environment("studio", size=(256, 128)).save_hdr(hdr_path)
    env = tx.load_environment(hdr_path)
    print(f"environment {env} max_radiance={env.max_radiance:.1f} (HDR)")

    # Floor texture: brick -> PNG on disk -> load_texture with tiling.
    brick_png = os.path.join(_HERE, "textures_hdri_brick.png")
    tx.brick(size=(512, 256), rows=8, cols=4).save(brick_png)
    floor_tex = tx.load_texture(brick_png, role="albedo", tiling=(2, 2),
                                wrap="repeat", filter="linear")

    stone = tx.noise(size=256, scale=7, seed=11, tileable=True,
                     color1="#5a5348", color2="#cbbfa8")
    scene = pt.Scene(
        spheres=[
            pt.Sphere((-2.15, 0.0, 0.62), 0.62, pt.Material(
                (1, 1, 1), roughness=0.85,
                texture=tx.checker(size=256, squares=8, color1="#c0392b",
                                   color2="#f2f2f2", filter="nearest"))),
            pt.Sphere((-0.72, 0.15, 0.62), 0.62, pt.Material(
                (1, 1, 1), roughness=0.95, texture=stone,
                bump_texture=stone.with_params(role="height",
                                               color_space="non-color"),
                bump_strength=2.5)),
            pt.Sphere((0.72, 0.15, 0.62), 0.62, pt.Material(
                (1, 1, 1), roughness=0.7,
                texture=tx.voronoi(size=256, cells=6, seed=4,
                                   color1="#1d4e5f", color2="#bfe3f2",
                                   edge_color="#0e2a36"),
                normal_texture=tx.height_to_normal(
                    tx.noise(size=256, scale=9, seed=6, tileable=True),
                    strength=2.0),
                normal_strength=1.5)),
            pt.Sphere((2.15, 0.0, 0.62), 0.62, pt.Material(
                (1, 1, 1), roughness=0.18, metallic=0.85,
                texture=tx.wave(size=256, bands=6, seed=3,
                                color1="#8a5a20", color2="#f4d9a0"))),
            pt.Sphere((0.0, -1.25, 0.42), 0.42, pt.Material(
                (1, 1, 1), roughness=0.9,
                texture=tx.gradient(size=256, color1="#20365e",
                                    color2="#e07b39",
                                    direction="bottom_to_top"),
                roughness_texture=tx.noise(size=256, scale=10, seed=8,
                                           tileable=True, role="roughness",
                                           color_space="non-color"))),
        ],
        planes=[pt.Plane(material=pt.Material((1, 1, 1), roughness=0.92,
                                              texture=floor_tex),
                         uv_scale=0.11)],
        sun_power=0.0,                    # HDRI is the only light
        environment=env, env_strength=1.0, env_rotation_deg=-15.0,
    )
    camera = pt.Camera(eye=(2.6, -4.8, 2.0), target=(0, 0.1, 0.55),
                       fov_deg=42)
    img = pt.render(scene, camera, width=width, height=height, spp=spp,
                    max_depth=4, seed=7, denoise_image=True)
    out = os.path.join(_HERE, "textures_hdri.png")
    pt.save_png(img, out)
    print(f"{out} {width}x{height} spp={spp} {img.elapsed_ms:.0f} ms "
          f"{img.rays} rays")
    return out


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
