# Blender ADVANCED audit 3 — materials/nodes, compositor, VSE, tracking, OCIO, assets, USD/Alembic

Date: 2026-12-27. Scope checked in `contrib/ashen_easy/` (materials 1942, compositor 1619,
tracking 1750, assets 1457, formats 1612, textures 1717, timeline, output, passes lines).
**Blocker note: `ADVANCED-AUDIT-PIPELINE.md` does not exist** in the fork, workspace root
listing, or `~/memory/topics/ashen-engine.md` — audited against Blender's actual advanced
feature set instead. Test counts (def test): materials 37+nodes 19, compositor 48, tracking 34,
assets 11, formats 21, timeline 37, textures 30+13, output 35.

Legend: HAVE = real executable · PARTIAL = data/spec/approx · MISSING.

## 1. Materials / shader nodes — biggest gap
HAVE: 13 node types only (`NODE_TYPES`): principled, diffuse, glossy, emission_shader,
mix/add_shader, fresnel, layer_weight, shader_to_rgb, color, value, mix_color, group.
Graph validate (types/cycles/socket kinds), groups w/ exposed inputs, dict round-trip,
compile(context) -> PrincipledParams. PrincipledParams lobes: base/rough/metallic, SSS+radius,
coat, sheen, anisotropy, specular tint, thin-film, ior, emission. Procedural textures exist
in textures.py (checker/gradient/brick/noise/voronoi/wave, height_to_normal, HDRI env) but
are NOT nodes in the graph.
PARTIAL/data-only: compile collapses whole graph to one PrincipledParams for one shading
context — no per-pixel/per-fragment evaluation in renderer, no texture/UV/attribute inputs
feeding sockets. Core Material has no alpha/transmission/emissive (materials.py header admits
glass = opaque tint, glow = fake). PrincipledParams missing Blender inputs: alpha,
transmission weight, thickness, specular IOR level, coat tint/normal, sheen tint separate,
emission separate from base, normal/tangent inputs, subsurface scale/anisotropy/ior,
distribution, thin-wall.
MISSING node families (Blender ~70 shader nodes vs 13):
- Input: Texture Coordinate, UV Map, Geometry (position/normal/tangent/incoming/pointiness/
  random-per-island), Object Info (location/random/index), Attribute/Vertex Color, Camera Data,
  Light Path, Ambient Occlusion, Bevel, Tangent, Wireframe, Hair/Particle/Point/Volume Info.
- Shader: Glass, Refraction, Transparent, Translucent, Toon, Velvet, Hair, Principled Hair,
  Principled Volume, Volume Absorption/Scatter, Subsurface (standalone), Anisotropic,
  Specular, Holdout, Ambient Occlusion shader, World/Light output nodes.
- Texture: Image Texture node, Environment, Sky (Nishita), Noise/Musgrave, Voronoi, Wave,
  Brick, Checker, Gradient, Magic, Gabor, White Noise, IES, Point Density — as graph nodes
  with vector input (textures.py functions exist, unwired).
- Color: ColorRamp, RGB Curves (in shader), Hue/Saturation, Bright/Contrast, Gamma, Invert,
  Light Falloff, Mix (all blend modes; only plain mix_color exists).
- Vector: Mapping, Bump, Normal Map, Displacement/Vector Displacement, Normal, Rotate,
  Transform, Vector Math, Vector Curves, Vector Rotate.
- Converter: Math (all ops), Vector Math, Map Range, Clamp, Float Curve, Blackbody,
  Wavelength, RGB->BW, Combine/Separate XYZ/RGB/HSV, Value/RGB (have).
- Also: material slots per-face assignment in graph, displacement method (bump/true/both),
  alpha blend/clip/hashed + shadow mode, backface culling, pass index, AOV output,
  light-group / shadow-catcher / holdout material flags, node-group assets/library linking,
  OSL/script node, drivers on sockets, keyframed node values, texture UDIM/tile, image
  sequence/movie texture, packed images, color-space per image node (see OCIO).

## 2. Compositor
HAVE (real pixel math, numpy or pure-Python): Glare/Bloom, ColorBalance (lift/gamma/gain),
Vignette, Defocus (approx), AlphaOver, RGBCurves, HueCurves, LUT (.cube), ChromaKey,
Branch/Masked/Parallel/Switch, Pipeline, presets, dict specs. Plus passes.py EXR
read/write + render passes + cryptomatte.py, denoiser.py.
MISSING vs Blender (~90 comp nodes): Render Layers / Scene / Image / Movie Clip / Mask /
Time / Value / RGB input nodes; File Output (multi-layer EXR), Viewer, Composite output;
Blur (gaussian/bilateral/bokeh/variable-size), Vector Blur, Dilate/Erode, Despeckle,
Inpaint, Kuwahara, Anti-Aliasing, Denoise node (denoiser.py exists, not a node),
Sun Beams, Lens Distortion, Pixelate, Posterize, Displace, Map UV, Plane Track Deform,
Corner Pin, Stabilize 2D, Transform/Scale/Rotate/Translate/Crop, Flip, ID Mask,
Cryptomatte node (module exists, not node), Keying (full) + Keying Screen, Color Spill,
Channel Key, Difference/Distance/Luminance Key, Box/Ellipse Mask, Double Edge Mask,
Hue Correct, Tonemap, Z Combine, Normalize, Map Value, Math/Color Mix (all blend modes),
Separate/Combine Color/XYZ, Set Alpha, Premultiply/Alpha Convert, Convert Color Space,
Color Correction (master/shadows/midtones/highlights saturation+contrast), Bokeh Image,
Node groups in comp, drivers/keyframes on comp nodes, multi-view/stereo, tile/cache,
GPU compositor, realtime viewport compositor. Defocus lacks true Z/depth input + bokeh shape.

## 3. VSE (Video Sequencer)
HAVE: timeline.py spec/planning — 8 strip kinds (movie/image/scene/color/text/sound/
adjustment/meta), 9 transition kinds (crossfade/gamma_cross/wipe/glow/transform/speed/
color/blur/text), 10 blend modes, markers, ducking, loudnorm presets, frame-accurate
validate, JSON plan, ffmpeg strings; audio really executed via audio_render (render_audio).
PARTIAL: video side is plan-only — no render_video executing strips/transitions/effects.
MISSING: actual video render of timeline, strip modifiers (color balance/curves/hue/mask/
white balance on strips), speed ramps/retiming curves + optical-flow interpolation, proxy
generation/use, multicam strips, scene strips rendered live, meta strip editing ops,
slip/slide/ripple/roll editing ops, snap, handles/fades as editable, text strip styling
(font/shadow/box/align/wrap), subtitle strips, waveform/thumbnail generation, cache,
prefetch, preview scrubbing, strip keyframing (opacity/transform/crop animated), adjustment
layer effect execution, glow/blur/transform effect execution, audio waveform + EQ/reverb,
sound strip pitch, crossfade audio curves, markers bound to camera, VSE->compositor strip,
export EDL/XML/FCPXML, deinterlace, color management per strip (see OCIO).

## 4. Tracking (Movie Clip)
HAVE: template NCC marker tracking, gap interpolate, smooth/clean track, camera solve
(>=6 pts, planar homography >=4), sequence solve, triangulate, bundle adjust
(block-coordinate), ground align/fit plane, radial k1/k2 distort/undistort, mocap BVH/TRC/CSV,
retarget. Header honestly states limits.
MISSING: automatic feature detection (FAST/Shi-Tomasi) + auto-track (KLT/pyramidal LK),
planar tracking (homography track of a plane region), mask tracking/roto (spline masks
parented to tracks), 2D stabilization (loc/rot/scale + autoscale), tripod solve, object
tracking (separate object solve), rolling-shutter model, lens distortion joint estimation
(k1-k4 + tangential p1/p2, division model), focal/principal-point refinement in bundle
adjust (sparse LM), keyframe selection/refine solve, track weights, error cleanup tools
(filter by reprojection error/track length), floor/wall/axis orientation tools beyond
ground_align, scale solve from known distance, camera preset database, movie clip
cache/proxy, undistorted render output, grease-pencil annotation on clip, C3D/FBX mocap,
face/body landmark tracking, depth-from-motion dense reconstruction.

## 5. Color management / OCIO — near-total gap
HAVE: textures.py sRGB<->linear only, COLOR_SPACES=(srgb, linear, non-color), role->space
defaults, sample_linear; pathtrace "ACES-ish filmic curve + gamma" hardcoded; compositor
.cube LUT + lift/gamma/gain; output.py grade looks (ffmpeg).
MISSING: OCIO config loading at all (no opencolorio anywhere), display devices
(sRGB/Rec.709/Rec.2020/P3/XYZ), view transforms (AgX, Filmic, Standard, Raw, False Color,
looks: Very High..Very Low Contrast, Punchy), exposure/gamma scene settings, sequencer
color space, per-image color space list (ACEScg, ACES2065-1, Linear Rec.709/2020, sRGB
texture, Non-Color, XYZ, Filmic Log, camera log spaces), OCIO File Transform / Color Space
convert nodes, LUT formats .spi1d/.spi3d/.3dl in comp (assets lists .3dl type only),
CDL (.cc/.ccc) import/export, ICC profiles, HDR display output (PQ/HLG), chromatic
adaptation, working-space choice, save-as render color management (EXR linear vs display),
metadata color tagging in output files. This blocks matching Blender renders pixel-wise.

## 6. Assets
HAVE: catalog scan, auto-type/tag, preview-image + sidecar JSON detection, typo-tolerant
search, tags/categories, duplicates, missing check, auto_relink (unambiguous only),
pack manifest w/ SHA-256, verify/unpack (zip-slip safe), import_pack, relink_references.
MISSING: asset types beyond files — pose library, brush assets, node-group/material/world
assets as first-class (only .mtl/.sbsar/.mat extensions), collection/object assets with
instancing, catalog tree hierarchy (nested catalogs, catalog UUIDs, .cats.txt), thumbnail
generation (only detects existing previews), metadata editing UI-equivalent fields
(author/license/description exist in sidecar; no copyright/UUID/version history), asset
dependencies (material->textures packed/linked), library overrides, linked vs appended
datablock semantics, online/remote libraries, drag-drop equivalent API (instantiate asset
into scene in one call), pose blending, HDRI asset handling w/ rotation, search by
metadata fields, asset versioning/update check, pack with dependency closure.

## 7. Formats USD / Alembic advanced
HAVE: native USDA (single Mesh points/normals/primvars:st) + USDZ containing USDA,
12 native formats total; FBX/USDC/Alembic/Blend external-only, honestly labelled;
Alembic: no reader/writer at all (convert-to-USDA advice), USDC import via pxr if present,
no USDC writer.
MISSING USD: composition arcs (references, payloads, inherits, specializes, variants/
variant sets, sublayers), stage/layer stack, time samples + animation (xform/material/
visibility), prim types beyond Mesh (Xform hierarchy, Scope, Camera, lights incl.
DomeLight, Curves, Points, PointInstancer, Volume, SkelRoot/Skeleton/SkelAnimation,
BlendShape, NurbsPatch, Capsule/Cylinder/etc), UsdShade material networks + MaterialX,
primvars (color, width, arbitrary), subdivision scheme/crease, purpose/kind, API schemas,
collections, instancing, metadata/customData, asset resolver, USDZ with USDC + textures,
flatten/export with dependencies, units/up-axis conversion metadata.
MISSING Alembic: everything — Ogawa/HDF5 read+write, IPolyMesh/ICurves/IPoints/IXform/
ICamera/ILight/IFaceSet, time sampling, arbitrary geometry params, cache playback as
modifier (mesh sequence cache), velocity/motion blur data, face sets/material assignment.
Also missing advanced: glTF extensions (KHR_materials_* transmission/clearcoat/sheen/
iridescence/volume, Draco, meshopt, animation pointers), FBX native, OpenVDB in formats
(vdb_io.py exists separately), MDD/PC2 point cache, abc/usd cache modifier equivalent.

## Priority order (impact for AI-agent film pipeline)
1. OCIO: AgX/Filmic view transforms + exposure + color-space convert (pure math, no dep).
2. Shader nodes: Texture Coordinate/Mapping/Image/Noise/Voronoi/ColorRamp/Math/MapRange/
   Bump/NormalMap/Geometry/ObjectInfo/Attribute + per-pixel graph eval into pathtrace/pbr.
3. Principled alpha/transmission/thickness + Transparent/Glass/Holdout shaders.
4. VSE render_video execution (ffmpeg graph from timeline plan) + strip modifiers/keyframes.
5. Compositor: Blur/Denoise-node/File Output(multi-layer EXR)/Transform/Crop/Color Mix
   blend modes/Separate-Combine/Set Alpha/Z Combine.
6. Tracking: auto feature detect + KLT, planar track, stabilization, mask/roto data.
7. USD: hierarchy/Xform/Camera/lights/time samples/variants/references (USDA text first);
   Alembic Ogawa reader/writer subset (IPolyMesh+IXform+time samples).
8. Assets: instantiate-into-scene, catalog tree, thumbnail gen, dependency closure in packs.
