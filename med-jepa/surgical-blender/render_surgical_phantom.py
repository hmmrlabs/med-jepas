"""Headless Blender surgical phantom video generator (SERV-CT & VisionBlender compatible).

Generates stereo endoscopic clips with:
  - Deformable tissue bed (mucosa shader + capillary noise + breathing motion)
  - Pulsating artery (pass_index=1), raised lesion/polyp (pass_index=2), landmark (pass_index=3)
  - Articulated laparoscopic instrument crossing in front of targets (pass_index=4)
  - Volumetric cautery smoke plume (tunable density)
  - Camera-mounted endoscope light (30 deg angled or 0 deg straight, matching SERV-CT)

Exports per clip:
  - left_rgb/0001.png, right_rgb/0001.png
  - clean_left_rgb/0001.png (optional: tool + smoke hidden, paired de-occlusion GT)
  - depth_left/0001.png (16-bit PNG, mm * 256 — exact SERV-CT DepthL encoding)
  - depth_left/0001.npy (float32 meters)
  - seg_left/0001.png (8-bit class mask: 0=tissue, 1=artery, 2=lesion, 3=landmark, 4=tool)
  - calibration.json (P1, P2, Q, baseline_mm, scope_angle_deg)
  - occlusion_meta.json (per-frame 3D target coords, visibility/occlusion fraction, smoke & tool state)
  - contact_sheet.png (visual summary strip)

Run via:
  blender -b -P render_surgical_phantom.py -- --output-dir /out/clip_01 --frames 48 --scope-angle 30 --smoke 0.45
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Render surgical phantom stereo clip")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--clip-name", default="clip_01")
    p.add_argument("--frames", type=int, default=36)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--scope-angle", type=float, default=30.0, help="Endoscope angle in deg (0 or 30)")
    p.add_argument("--baseline-mm", type=float, default=5.0, help="Stereo baseline in mm")
    p.add_argument("--tool-delay", type=float, default=0.0, help="Shift the tool's sweep, in clip lengths")
    p.add_argument("--tool-offset-mm", type=float, default=0.0, help="Shift the tool's path sideways")
    p.add_argument("--tool-shift", type=float, default=0.0, help="Delay the tool's whole motion, in clip lengths")
    p.add_argument("--smoke", type=float, default=0.45, help="Peak smoke density (0.0 = none)")
    p.add_argument("--tool-occlusion", action="store_true", default=True)
    p.add_argument("--no-tool", action="store_false", dest="tool_occlusion")
    p.add_argument("--render-clean", action="store_true", default=True)
    p.add_argument("--no-clean", action="store_false", dest="render_clean")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_render(scene, width, height, samples, fps):
    scene.render.engine = "CYCLES"
    # Use GPU if CUDA/OPTIX is available, otherwise fast multi-core CPU
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    gpu_found = False
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                gpu_found = True
                print(f"[render] Using Cycles {backend} GPU: {[d.name for d in devs]}", flush=True)
                break
        except Exception:
            pass
    if not gpu_found:
        scene.cycles.device = "CPU"
        scene.render.threads_mode = "AUTO"
        print("[render] Using Cycles multi-core CPU", flush=True)

    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.volume_bounces = 1
    scene.cycles.transparent_max_bounces = 4

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    # Enable ground-truth passes (Z-depth + Object Index)
    view_layer = scene.view_layers[0]
    view_layer.use_pass_z = True
    view_layer.use_pass_object_index = True


def make_tissue_material(name="TissueMat", seed=42):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.22  # wet mucosal sheen
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.65
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.45
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.35

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    # Macro parenchyma color variation
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 18.0 + (seed % 7)
    noise_macro.inputs["Detail"].default_value = 6.0
    noise_macro.inputs["Roughness"].default_value = 0.6

    ramp_base = nt.nodes.new("ShaderNodeValToRGB")
    ramp_base.color_ramp.elements[0].position = 0.28
    ramp_base.color_ramp.elements[0].color = (0.42, 0.11, 0.11, 1.0)  # deep pink-red
    ramp_base.color_ramp.elements[1].position = 0.72
    ramp_base.color_ramp.elements[1].color = (0.72, 0.34, 0.31, 1.0)  # lighter mucosa

    # Fine capillary-like veins using Voronoi distance-to-edge
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 45.0
    ramp_vein = nt.nodes.new("ShaderNodeValToRGB")
    ramp_vein.color_ramp.elements[0].position = 0.0
    ramp_vein.color_ramp.elements[0].color = (0.22, 0.02, 0.03, 1.0)
    ramp_vein.color_ramp.elements[1].position = 0.08
    ramp_vein.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MULTIPLY"
    mix_col.inputs["Factor"].default_value = 0.65

    # Micro bump
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.002

    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(noise_macro.outputs["Fac"], ramp_base.inputs["Fac"])
    nt.links.new(vor.outputs["Distance"], ramp_vein.inputs["Fac"])
    nt.links.new(ramp_base.outputs["Color"], mix_col.inputs[6])
    nt.links.new(ramp_vein.outputs["Color"], mix_col.inputs[7])
    nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(noise_macro.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_simple_mat(name, rgba, roughness=0.25, metallic=0.0, coat=0.3):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def make_smoke_material(name="SmokeMat", peak_density=0.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.86, 0.88, 0.90, 1.0)
    vol.inputs["Anisotropy"].default_value = 0.35

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "SmokeMapping"

    # Spherical falloff so smoke looks like a soft plume, not a box
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "QUADRATIC_SPHERE"
    map_sphere = nt.nodes.new("ShaderNodeMapping")
    map_sphere.inputs["Location"].default_value = (-1.0, -1.0, -1.0)
    map_sphere.inputs["Scale"].default_value = (2.0, 2.0, 2.0)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.65

    mult_shape = nt.nodes.new("ShaderNodeMath")
    mult_shape.operation = "MULTIPLY"

    mult_dens = nt.nodes.new("ShaderNodeMath")
    mult_dens.operation = "MULTIPLY"
    mult_dens.name = "SmokeDensityScale"
    mult_dens.inputs[1].default_value = peak_density * 18.0

    nt.links.new(tex_coord.outputs["Generated"], map_sphere.inputs["Vector"])
    nt.links.new(map_sphere.outputs["Vector"], grad.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(grad.outputs["Fac"], mult_shape.inputs[0])
    nt.links.new(noise.outputs["Fac"], mult_shape.inputs[1])
    nt.links.new(mult_shape.outputs["Value"], mult_dens.inputs[0])
    nt.links.new(mult_dens.outputs["Value"], vol.inputs["Density"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat, mapping, mult_dens


def tissue_height(x, y):
    """Height of the tissue surface at (x, y): organic folds on a gentle bowl."""
    return (
        0.007 * math.sin(x * 38.0 + 0.4) * math.cos(y * 32.0)
        + 0.004 * math.cos((x + y) * 55.0)
        - 0.12 * (x * x + y * y)
    )


def build_scene(args):
    clear_scene()
    scene = bpy.context.scene
    rng = np.random.default_rng(args.seed)

    # Dark cavity world (endoscopic lighting comes strictly from scope headlight)
    world = bpy.data.worlds.new("CavityWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.015, 0.005, 0.005, 1.0)
    bg.inputs["Strength"].default_value = 0.3

    # 1. Deformable organic tissue bed (16 cm x 16 cm, meters scale)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=64, y_subdivisions=64, size=0.18, location=(0, 0, 0))
    tissue = bpy.context.active_object
    tissue.name = "TissueBed"
    tissue.pass_index = 0
    # Add organic folds in vertex Z
    mesh = tissue.data
    for v in mesh.vertices:
        x, y = v.co.x, v.co.y
        v.co.z = tissue_height(x, y)
    bpy.ops.object.shade_smooth()
    tissue.data.materials.append(make_tissue_material("TissueMat", seed=args.seed))

    # 2. Pulsating artery / vessel branch (pass_index = 1)
    curve_data = bpy.data.curves.new("ArteryCurve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0032  # 3.2 mm radius
    curve_data.bevel_resolution = 6
    spline = curve_data.splines.new("POLY")
    # The vessel lies on the surface, half sunk, following the folds.
    ctrl = [(-0.065, -0.020), (-0.030, -0.008), (0.002, 0.004), (0.032, 0.014), (0.065, 0.026)]
    xy = [
        (x0 + (x1 - x0) * k / 16, y0 + (y1 - y0) * k / 16)
        for (x0, y0), (x1, y1) in zip(ctrl, ctrl[1:])
        for k in range(16)
    ] + [ctrl[-1]]
    spline.points.add(len(xy) - 1)
    for i, (x, y) in enumerate(xy):
        spline.points[i].co = (x, y, tissue_height(x, y) + 0.0018, 1.0)
    artery = bpy.data.objects.new("Artery", curve_data)
    bpy.context.collection.objects.link(artery)
    artery.pass_index = 1
    artery.data.materials.append(make_simple_mat("ArteryMat", (0.58, 0.04, 0.05, 1.0), roughness=0.14, coat=0.6))

    # 3. Raised clinical lesion / polyp target (pass_index = 2)
    lesion_loc = (
        float(rng.uniform(-0.006, 0.006)),
        float(rng.uniform(-0.006, 0.006)),
        0.0075,
    )
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.0065, location=lesion_loc)
    lesion = bpy.context.active_object
    lesion.name = "LesionTarget"
    lesion.scale = (1.15, 0.92, 0.72)
    bpy.ops.object.shade_smooth()
    lesion.pass_index = 2
    lesion.data.materials.append(make_simple_mat("LesionMat", (0.78, 0.48, 0.22, 1.0), roughness=0.22, coat=0.4))

    # 4. Secondary anatomical landmark / titanium surgical clip (pass_index = 3)
    # Lay the clip along the slope and rest it on the highest point under it.
    clip_x, clip_y, clip_r, clip_len, clip_yaw = 0.018, -0.014, 0.0016, 0.011, 0.6
    ux, uy = math.cos(clip_yaw), math.sin(clip_yaw)
    half = clip_len / 2
    offsets = [half * k / 8 for k in range(-8, 9)]
    slope = (
        tissue_height(clip_x + half * ux, clip_y + half * uy)
        - tissue_height(clip_x - half * ux, clip_y - half * uy)
    ) / clip_len
    clip_z = clip_r + max(
        tissue_height(clip_x + d * ux - w * uy, clip_y + d * uy + w * ux) - slope * d
        for d in offsets
        for w in (-clip_r, 0.0, clip_r)
    )
    bpy.ops.mesh.primitive_cylinder_add(
        radius=clip_r, depth=clip_len, location=(clip_x, clip_y, clip_z),
        rotation=(0.0, math.pi / 2 - math.atan(slope), clip_yaw),
    )
    landmark = bpy.context.active_object
    landmark.name = "SurgicalClip"
    landmark.pass_index = 3
    landmark.data.materials.append(make_simple_mat("ClipMat", (0.82, 0.84, 0.88, 1.0), roughness=0.18, metallic=0.92))

    # Everything resting on the tissue breathes with it, so nothing sinks in and out.
    for resting in (artery, lesion, landmark):
        resting.parent = tissue

    # 5. Articulated laparoscopic instrument (shaft + grasper jaw, pass_index = 4)
    tool_pivot = bpy.data.objects.new("ToolPivot", None)
    bpy.context.collection.objects.link(tool_pivot)

    bpy.ops.mesh.primitive_cylinder_add(radius=0.0030, depth=0.12, location=(0.06, 0.0, 0.0), rotation=(0, math.pi / 2, 0))
    shaft = bpy.context.active_object
    shaft.name = "ToolShaft"
    shaft.pass_index = 4
    shaft.parent = tool_pivot
    shaft.data.materials.append(make_simple_mat("ToolShaftMat", (0.12, 0.14, 0.17, 1.0), roughness=0.32, metallic=0.75))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.006, 0.0, 0.0))
    jaw = bpy.context.active_object
    jaw.name = "ToolJaw"
    jaw.scale = (0.014, 0.0045, 0.0032)
    jaw.pass_index = 4
    jaw.parent = tool_pivot
    jaw.data.materials.append(make_simple_mat("ToolJawMat", (0.78, 0.80, 0.84, 1.0), roughness=0.16, metallic=0.95))

    # 6. Volumetric cautery smoke plume
    bpy.ops.mesh.primitive_cube_add(size=0.075, location=(0.0, 0.0, 0.032))
    smoke_box = bpy.context.active_object
    smoke_box.name = "SmokePlume"
    smoke_box.pass_index = 0
    smoke_mat, smoke_mapping, smoke_dens_node = make_smoke_material("SmokeMat", peak_density=args.smoke)
    smoke_box.data.materials.append(smoke_mat)
    if args.smoke <= 0.0:
        smoke_box.hide_render = True

    # 7. Stereo Endoscope Rig (Left + Right cameras + mounted headlight)
    rig = bpy.data.objects.new("EndoscopeRig", None)
    bpy.context.collection.objects.link(rig)

    baseline_m = args.baseline_mm / 1000.0
    cam_left_data = bpy.data.cameras.new("CamLeft")
    cam_left_data.lens = 26.0
    cam_left_data.sensor_width = 36.0
    cam_left_data.clip_start = 0.005
    cam_left_data.clip_end = 1.0
    cam_left = bpy.data.objects.new("CamLeft", cam_left_data)
    bpy.context.collection.objects.link(cam_left)
    cam_left.parent = rig
    cam_left.location = (-baseline_m / 2.0, 0.0, 0.0)

    cam_right_data = bpy.data.cameras.new("CamRight")
    cam_right_data.lens = 26.0
    cam_right_data.sensor_width = 36.0
    cam_right_data.clip_start = 0.005
    cam_right_data.clip_end = 1.0
    cam_right = bpy.data.objects.new("CamRight", cam_right_data)
    bpy.context.collection.objects.link(cam_right)
    cam_right.parent = rig
    cam_right.location = (baseline_m / 2.0, 0.0, 0.0)

    # Endoscope coaxial spotlight
    light_data = bpy.data.lights.new("EndoscopeLight", type="SPOT")
    light_data.energy = 0.35
    light_data.spot_size = math.radians(78.0)
    light_data.spot_blend = 0.45
    light_data.shadow_soft_size = 0.004
    light_obj = bpy.data.objects.new("EndoscopeLight", light_data)
    bpy.context.collection.objects.link(light_obj)
    light_obj.parent = rig
    light_obj.location = (0.0, 0.003, 0.0)

    return {
        "scene": scene,
        "tissue": tissue,
        "artery": artery,
        "lesion": lesion,
        "landmark": landmark,
        "tool_pivot": tool_pivot,
        "tool_parts": [shaft, jaw],
        "smoke_box": smoke_box,
        "smoke_mapping": smoke_mapping,
        "smoke_dens_node": smoke_dens_node,
        "rig": rig,
        "cam_left": cam_left,
        "cam_right": cam_right,
    }


def setup_compositor(scene, tmp_dir):
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    # Output raw float32 Depth & Object Index to EXR for exact lossless extraction
    fo_depth = nt.nodes.new("CompositorNodeOutputFile")
    fo_depth.name = "DepthOut"
    fo_depth.base_path = str(tmp_dir)
    fo_depth.format.file_format = "OPEN_EXR"
    fo_depth.format.color_depth = "32"
    fo_depth.format.color_mode = "RGB"
    fo_depth.file_slots[0].path = "depth_"

    fo_seg = nt.nodes.new("CompositorNodeOutputFile")
    fo_seg.name = "SegOut"
    fo_seg.base_path = str(tmp_dir)
    fo_seg.format.file_format = "OPEN_EXR"
    fo_seg.format.color_depth = "32"
    fo_seg.format.color_mode = "RGB"
    fo_seg.file_slots[0].path = "seg_"

    nt.links.new(rl.outputs["Depth"], fo_depth.inputs[0])
    nt.links.new(rl.outputs["IndexOB"], fo_seg.inputs[0])
    return fo_depth, fo_seg


def read_exr_single_channel(exr_path, width, height):
    img = bpy.data.images.load(str(exr_path), check_existing=False)
    try:
        arr = np.array(img.pixels[:], dtype=np.float32).reshape(height, width, 4)
        # Blender pixels are bottom-to-top; flip vertically to standard image coords
        return np.flipud(arr[:, :, 0]).copy()
    finally:
        bpy.data.images.remove(img)


def save_png_uint16(path, arr_u16):
    from PIL import Image
    Image.fromarray(arr_u16, mode="I;16").save(str(path))


def save_png_uint8(path, arr_u8):
    from PIL import Image
    Image.fromarray(arr_u8, mode="L").save(str(path))


def camera_intrinsics(cam_obj, width, height):
    cam = cam_obj.data
    fx = width * (cam.lens / cam.sensor_width)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "width": int(width),
        "height": int(height),
    }


def make_contact_sheet(out_dir, frame_indices):
    from PIL import Image, ImageDraw
    thumbs = []
    tw, th = 240, 192
    seg_palette = np.array([
        [40, 20, 25],     # 0 tissue
        [220, 40, 50],    # 1 artery
        [240, 180, 40],   # 2 lesion
        [80, 200, 240],   # 3 clip/landmark
        [210, 210, 220],  # 4 tool
    ], dtype=np.uint8)

    for idx in frame_indices:
        fname = f"{idx:04d}.png"
        rgb = Image.open(out_dir / "left_rgb" / fname).resize((tw, th))
        depth_mm = np.array(Image.open(out_dir / "depth_left" / fname), dtype=np.float32) / 256.0
        valid = depth_mm[(depth_mm > 5) & (depth_mm < 250)]
        dmin, dmax = (float(valid.min()), float(valid.max())) if len(valid) else (40.0, 140.0)
        dnorm = np.clip((depth_mm - dmin) / max(dmax - dmin, 1e-3), 0, 1)
        dvis = (255 * (1.0 - dnorm)).astype(np.uint8)
        d_img = Image.fromarray(np.stack([dvis, (dvis * 0.85).astype(np.uint8), (255 - dvis // 2).astype(np.uint8)], axis=-1)).resize((tw, th))

        seg = np.array(Image.open(out_dir / "seg_left" / fname), dtype=np.uint8)
        seg_rgb = seg_palette[np.clip(seg, 0, len(seg_palette) - 1)]
        s_img = Image.fromarray(seg_rgb).resize((tw, th), resample=Image.NEAREST)

        col = Image.new("RGB", (tw, th * 3 + 22), (18, 22, 28))
        draw = ImageDraw.Draw(col)
        draw.text((6, 4), f"Frame {idx:03d} (RGB / Depth / Seg)", fill=(235, 240, 245))
        col.paste(rgb, (0, 22))
        col.paste(d_img, (0, 22 + th))
        col.paste(s_img, (0, 22 + 2 * th))
        thumbs.append(col)

    sheet = Image.new("RGB", (tw * len(thumbs), th * 3 + 22), (18, 22, 28))
    for i, col in enumerate(thumbs):
        sheet.paste(col, (i * tw, 0))
    sheet.save(str(out_dir / "contact_sheet.png"))


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    for sub in ("left_rgb", "right_rgb", "depth_left", "seg_left", "tmp_exr"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    if args.render_clean:
        (out_dir / "clean_left_rgb").mkdir(parents=True, exist_ok=True)

    objs = build_scene(args)
    scene = objs["scene"]
    configure_render(scene, args.width, args.height, args.samples, args.fps)
    fo_depth, fo_seg = setup_compositor(scene, out_dir / "tmp_exr")

    # Save calibration matching SERV-CT conventions
    intr = camera_intrinsics(objs["cam_left"], args.width, args.height)
    calib = {
        "clip_name": args.clip_name,
        "scope_angle_deg": args.scope_angle,
        "baseline_mm": args.baseline_mm,
        "intrinsics": intr,
        "depth_png_encoding": "uint16_mm_times_256 (matches SERV-CT DepthL)",
        "seg_classes": {
            "0": "tissue",
            "1": "artery",
            "2": "lesion",
            "3": "surgical_clip",
            "4": "instrument",
        },
    }
    (out_dir / "calibration.json").write_text(json.dumps(calib, indent=2))

    # Measure unoccluded baseline pixel counts for lesion & artery on frame 1 (tool+smoke hidden)
    def set_occluders_visible(show_tool, show_smoke):
        for p in objs["tool_parts"]:
            p.hide_render = not show_tool
        objs["smoke_box"].hide_render = not (show_smoke and args.smoke > 0.0)

    meta_frames = []
    t0 = time.time()

    for f in range(1, args.frames + 1):
        u = (f - 1) / max(args.frames - 1, 1)  # 0.0 -> 1.0
        scene.frame_set(f)

        # Smooth camera orbit + slight push-in (30 deg or 0 deg scope angle)
        scope_rad = math.radians(args.scope_angle)
        cam_dist = 0.095 - 0.012 * math.sin(u * math.pi)
        orbit_ang = (u - 0.5) * 0.42
        cam_x = cam_dist * math.sin(orbit_ang) * 0.65
        cam_y = -cam_dist * math.sin(scope_rad) + 0.008 * math.cos(u * 2 * math.pi)
        cam_z = cam_dist * math.cos(scope_rad)
        objs["rig"].location = (cam_x, cam_y, cam_z)

        # Aim rig at lesion center
        target_pt = mathutils.Vector((0.0, 0.0, 0.005))
        direction = target_pt - objs["rig"].location
        rot_quat = direction.to_track_quat("-Z", "Y")
        objs["rig"].rotation_euler = rot_quat.to_euler()

        # Subtle tissue breathing + artery pulsation
        objs["tissue"].location.z = 0.0018 * math.sin(u * 2.0 * math.pi)
        pulse = 1.0 + 0.08 * math.sin(u * 6.0 * math.pi)
        objs["artery"].data.bevel_depth = 0.0032 * pulse

        # Tool sweeps directly across lesion between u=0.25 and u=0.75 (creating dynamic occlusion)
        ut = u - args.tool_shift  # the tool's own clock: position and pose move together
        tool_x = 0.084 * (ut - 0.5 - args.tool_delay)
        tool_y = -0.004 + args.tool_offset_mm / 1000.0 + 0.010 * math.sin(ut * math.pi)
        tool_z = 0.024 - 0.005 * math.sin(ut * math.pi)
        objs["tool_pivot"].location = (tool_x, tool_y, tool_z)
        objs["tool_pivot"].rotation_euler = (0.15, -0.25 + 0.3 * ut, -0.35 + 0.5 * ut)

        # Smoke plume rises and peaks mid-clip (u=0.35..0.75)
        smoke_env = math.sin(math.pi * np.clip((u - 0.15) / 0.70, 0.0, 1.0)) ** 1.5
        cur_smoke = float(args.smoke * smoke_env)
        objs["smoke_dens_node"].inputs[1].default_value = cur_smoke * 18.0
        objs["smoke_mapping"].inputs["Location"].default_value = (0.0, -u * 1.4, -u * 2.2)

        bpy.context.view_layer.update()

        # --- Pass 1: Left camera (with tool + smoke) + Depth + Seg ---
        set_occluders_visible(args.tool_occlusion, True)
        scene.camera = objs["cam_left"]
        fo_depth.mute = True
        fo_seg.mute = True
        scene.render.filepath = str(out_dir / "left_rgb" / f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)

        # Depth and object index with solid objects only, so smoke leaves no holes.
        set_occluders_visible(args.tool_occlusion, False)
        fo_depth.mute = False
        fo_seg.mute = False
        scene.cycles.samples = 1
        bpy.ops.render.render(write_still=False)
        scene.cycles.samples = args.samples

        # Extract depth & seg from EXR written by compositor
        depth_exr = out_dir / "tmp_exr" / f"depth_{f:04d}.exr"
        seg_exr = out_dir / "tmp_exr" / f"seg_{f:04d}.exr"
        depth_m = read_exr_single_channel(depth_exr, args.width, args.height)
        seg_f = read_exr_single_channel(seg_exr, args.width, args.height)
        depth_exr.unlink(missing_ok=True)
        seg_exr.unlink(missing_ok=True)

        # Mask out infinite background (> 0.5 m)
        depth_m = np.where(depth_m > 0.5, 0.0, depth_m)
        depth_u16 = np.clip(np.round(depth_m * 1000.0 * 256.0), 0, 65535).astype(np.uint16)
        seg_u8 = np.clip(np.round(seg_f), 0, 255).astype(np.uint8)

        save_png_uint16(out_dir / "depth_left" / f"{f:04d}.png", depth_u16)
        np.save(out_dir / "depth_left" / f"{f:04d}.npy", depth_m.astype(np.float32))
        save_png_uint8(out_dir / "seg_left" / f"{f:04d}.png", seg_u8)

        # --- Pass 2: Right camera (stereo pair) ---
        fo_depth.mute = True
        fo_seg.mute = True
        set_occluders_visible(args.tool_occlusion, True)
        scene.camera = objs["cam_right"]
        scene.render.filepath = str(out_dir / "right_rgb" / f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)

        # --- Pass 3: Clean left camera (no tool, no smoke) for paired de-occlusion GT ---
        lesion_clean_px = None
        if args.render_clean:
            set_occluders_visible(False, False)
            scene.camera = objs["cam_left"]
            fo_seg.mute = False
            scene.render.filepath = str(out_dir / "clean_left_rgb" / f"{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            seg_clean_exr = out_dir / "tmp_exr" / f"seg_{f:04d}.exr"
            if seg_clean_exr.exists():
                seg_clean = np.round(read_exr_single_channel(seg_clean_exr, args.width, args.height)).astype(np.uint8)
                lesion_clean_px = int((seg_clean == 2).sum())
                seg_clean_exr.unlink(missing_ok=True)

        lesion_vis_px = int((seg_u8 == 2).sum())
        artery_vis_px = int((seg_u8 == 1).sum())
        tool_px = int((seg_u8 == 4).sum())
        lesion_vis_frac = (
            float(lesion_vis_px / max(lesion_clean_px, 1)) if lesion_clean_px is not None else None
        )

        # Camera-space 3D coords of lesion
        cam_inv = objs["cam_left"].matrix_world.inverted()
        lesion_cam = cam_inv @ objs["lesion"].matrix_world.translation

        meta_frames.append({
            "frame": f,
            "t_sec": round((f - 1) / args.fps, 4),
            "smoke_density": round(cur_smoke, 4),
            "tool_pos_m": [round(v, 5) for v in objs["tool_pivot"].location],
            "lesion_world_m": [round(v, 5) for v in objs["lesion"].matrix_world.translation],
            "lesion_cam_m": [round(v, 5) for v in lesion_cam],
            "lesion_visible_px": lesion_vis_px,
            "lesion_clean_px": lesion_clean_px,
            "lesion_visible_frac": round(lesion_vis_frac, 4) if lesion_vis_frac is not None else None,
            "artery_visible_px": artery_vis_px,
            "tool_px": tool_px,
        })
        elapsed = time.time() - t0
        print(
            f"[frame {f:03d}/{args.frames}] elapsed={elapsed:.1f}s smoke={cur_smoke:.2f} "
            f"lesion_vis_frac={lesion_vis_frac if lesion_vis_frac is not None else -1:.2f} tool_px={tool_px}",
            flush=True,
        )

    # Clean up tmp_exr dir
    try:
        (out_dir / "tmp_exr").rmdir()
    except OSError:
        pass

    summary = {
        "clip_name": args.clip_name,
        "frames": args.frames,
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "scope_angle_deg": args.scope_angle,
        "peak_smoke": args.smoke,
        "tool_occlusion": args.tool_occlusion,
        "render_seconds": round(time.time() - t0, 2),
        "per_frame": meta_frames,
    }
    (out_dir / "occlusion_meta.json").write_text(json.dumps(summary, indent=2))

    # Contact sheet across 5 evenly spaced frames
    picks = sorted(set([1, max(1, args.frames // 4), max(1, args.frames // 2), max(1, 3 * args.frames // 4), args.frames]))
    make_contact_sheet(out_dir, picks)
    print(f"[done] Rendered {args.clip_name} ({args.frames} frames) in {summary['render_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
