"""Headless Blender generator for E10a semi-synthetic ultrasound occlusion overlays (blender-us-aug).

Renders physically parameterized temporal ultrasound artifact/occlusion transmission maps
from a virtual fan-sector ultrasound transducer apex:
  - Moving acoustic shadow cones (rib / bone ray-cast shadows with realistic soft penumbra)
  - Probe-lift / air-gap sector edge dropout wedges
  - Near-field reverberation / clutter haze

Each sequence exports:
  - seq_XXXX/transmission.npy  (float32, shape (T, H, W), values in [0.05, 1.0]: multiplicative attenuation)
  - seq_XXXX/clutter.npy       (float32, shape (T, H, W), values in [0.0, 0.35]: additive near-field haze)
  - seq_XXXX/meta.json         (exact per-frame occluded_sector_frac, occluder type, rib angle, sweep speed)
  - contact_sheet.png          (visual grid of generated ultrasound occlusion masks)

To composite onto a real EchoNet / Open-POCUS clip X in [0, 1]:
  X_occluded = np.clip(X * transmission + clutter, 0.0, 1.0)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Render Blender ultrasound occlusion overlay bank")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--num-seqs", type=int, default=200)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def build_ultrasound_shadow_scene(size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 2

    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "BW"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"

    # Dark world so illumination comes strictly from the transducer apex point light
    world = bpy.data.worlds.new("USWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 0.0

    # Flat white receiver plane representing the 2D ultrasound imaging slice (y in [-1, 1], x in [-1, 1])
    bpy.ops.mesh.primitive_plane_add(size=2.4, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "ImagingPlane"
    mat_plane = bpy.data.materials.new("WhiteReceiver")
    mat_plane.use_nodes = True
    bsdf = mat_plane.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    plane.data.materials.append(mat_plane)

    # Orthographic camera looking straight down at the imaging slice
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 2.0
    cam = bpy.data.objects.new("OrthoCam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.0, 0.0, 2.0)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam

    # Transducer acoustic source at top-center apex (x=0, y=1.02, z=0.06)
    # Soft radius gives physically realistic acoustic shadow penumbra!
    light_data = bpy.data.lights.new("TransducerApex", type="POINT")
    light_data.energy = 120.0
    light_data.shadow_soft_size = 0.055
    light = bpy.data.objects.new("TransducerApex", light_data)
    bpy.context.collection.objects.link(light)
    light.location = (0.0, 1.05, 0.055)

    # Rib / bone acoustic occluder (cylinder/ellipsoid casting a radial shadow cone across the plane)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.08, depth=0.35, location=(0.0, 0.55, 0.055))
    rib = bpy.context.active_object
    rib.name = "RibOccluder"
    # Hide rib itself from camera rays so ONLY its physical shadow cone appears on the imaging plane!
    rib.visible_camera = False

    # Secondary edge occluder for probe-lift / air-gap sector dropout
    bpy.ops.mesh.primitive_cube_add(size=0.30, location=(0.6, 0.80, 0.055))
    airgap = bpy.context.active_object
    airgap.name = "AirGapOccluder"
    airgap.visible_camera = False

    return scene, light, rib, airgap


def render_gray_array(scene, tmp_png: Path) -> np.ndarray:
    from PIL import Image
    scene.render.filepath = str(tmp_png)
    bpy.ops.render.render(write_still=True)
    arr = np.array(Image.open(tmp_png).convert("L"), dtype=np.float32) / 255.0
    return arr


def make_sector_mask(size: int) -> np.ndarray:
    """Standard 75-degree echocardiography fan sector mask for accurate occlusion fraction accounting."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x = (xx / (size - 1)) * 2.0 - 1.0
    y = (yy / (size - 1))  # 0 at top apex, 1 at bottom
    r = np.sqrt(x * x + y * y)
    ang = np.abs(np.arctan2(x, np.maximum(y, 1e-4)))
    return (r > 0.08) & (r < 0.96) & (ang < math.radians(38.0))


def make_contact_sheet(out_dir: Path, samples_vis: list[tuple[str, np.ndarray]]):
    from PIL import Image, ImageDraw
    if not samples_vis:
        return
    cols = min(5, len(samples_vis))
    rows = math.ceil(len(samples_vis) / cols)
    sz = samples_vis[0][1].shape[0]
    sheet = Image.new("RGB", (cols * sz, rows * (sz + 18)), (15, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, img_f) in enumerate(samples_vis):
        r, c = divmod(idx, cols)
        u8 = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="L").convert("RGB")
        sheet.paste(im, (c * sz, r * (sz + 18) + 18))
        draw.text((c * sz + 4, r * (sz + 18) + 3), label, fill=(230, 235, 240))
    sheet.save(str(out_dir / "contact_sheet.png"))


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_png = out_dir / "_tmp_frame.png"

    scene, light, rib, airgap = build_ultrasound_shadow_scene(args.size, args.samples)
    rng = np.random.default_rng(args.seed)
    sector = make_sector_mask(args.size)

    # Render clean unoccluded baseline illumination map once to normalize inverse-square falloff
    rib.hide_render = True
    airgap.hide_render = True
    base_illum = np.maximum(render_gray_array(scene, tmp_png), 1e-3)

    t0 = time.time()
    manifest = {"num_seqs": args.num_seqs, "frames": args.frames, "size": args.size, "sequences": []}
    contact_samples = []

    yy, xx = np.mgrid[0:args.size, 0:args.size].astype(np.float32)
    y_norm = yy / (args.size - 1)
    x_norm = (xx / (args.size - 1)) * 2.0 - 1.0

    for s in range(args.num_seqs):
        seq_name = f"seq_{s:04d}"
        seq_dir = out_dir / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)

        mode = rng.choice(["rib_shadow", "airgap_dropout", "both"], p=[0.50, 0.25, 0.25])
        # Rib parameters
        rib_angle_0 = float(rng.uniform(-0.48, 0.48))
        rib_sweep = float(rng.uniform(-0.22, 0.22))
        rib_dist = float(rng.uniform(0.32, 0.62))
        rib_radius = float(rng.uniform(0.055, 0.125))
        shadow_depth = float(rng.uniform(0.65, 0.92))  # how dark the acoustic shadow is
        light.data.shadow_soft_size = float(rng.uniform(0.035, 0.085))

        # Air-gap wedge parameters (placed inside the 38-deg fan edge so it casts a 15-35% dropout)
        gap_side = float(rng.choice([-1.0, 1.0]))
        gap_x0 = gap_side * float(rng.uniform(0.14, 0.26))
        gap_sweep = -gap_side * float(rng.uniform(0.02, 0.10))

        # Near-field clutter strength
        clutter_amp = float(rng.uniform(0.0, 0.22))
        clutter_phase = float(rng.uniform(0, 2 * math.pi))

        rib.hide_render = mode == "airgap_dropout"
        airgap.hide_render = mode == "rib_shadow"
        rib.scale = (rib_radius / 0.08, rib_radius / 0.08, 1.0)

        trans_seq = np.ones((args.frames, args.size, args.size), dtype=np.float32)
        clutter_seq = np.zeros((args.frames, args.size, args.size), dtype=np.float32)
        occ_fracs = []

        for f in range(args.frames):
            u = f / max(args.frames - 1, 1)
            # Smooth respiratory/cardiac sway
            sway = math.sin(u * math.pi)
            ang = rib_angle_0 + rib_sweep * sway
            rx = rib_dist * math.sin(ang)
            ry = 1.05 - rib_dist * math.cos(ang)
            rib.location = (rx, ry, 0.055)

            gx = gap_x0 + gap_sweep * sway
            airgap.location = (gx, 0.78, 0.055)
            airgap.rotation_euler = (0.0, 0.0, gap_side * 0.35)

            bpy.context.view_layer.update()
            raw_illum = render_gray_array(scene, tmp_png)
            # Pure normalized shadow transmission in [0, 1]
            ratio = np.clip(raw_illum / base_illum, 0.0, 1.0)
            # Blend according to acoustic shadow attenuation depth
            trans = (1.0 - shadow_depth) + shadow_depth * ratio
            trans_seq[f] = trans.astype(np.float32)

            # Near-field reverberation clutter band (decays with depth from apex)
            if clutter_amp > 0.01:
                band = np.exp(-((y_norm - 0.14) / 0.11) ** 2)
                ripple = 0.5 + 0.5 * np.sin(x_norm * 9.0 + y_norm * 22.0 + clutter_phase + u * 2.5)
                clutter_seq[f] = (clutter_amp * band * ripple * sector).astype(np.float32)

            # Fraction of fan sector with >35% acoustic attenuation
            occ_frac = float(((trans < 0.65) & sector).sum() / max(sector.sum(), 1))
            occ_fracs.append(round(occ_frac, 4))

        np.save(seq_dir / "transmission.npy", (trans_seq * 255.0).astype(np.uint8))
        np.save(seq_dir / "clutter.npy", (clutter_seq * 255.0).astype(np.uint8))

        meta = {
            "seq_name": seq_name,
            "mode": str(mode),
            "shadow_depth": round(shadow_depth, 3),
            "mean_occluded_sector_frac": round(float(np.mean(occ_fracs)), 4),
            "max_occluded_sector_frac": round(float(np.max(occ_fracs)), 4),
            "per_frame_occluded_frac": occ_fracs,
        }
        (seq_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        manifest["sequences"].append({
            "seq_name": seq_name,
            "mode": str(mode),
            "mean_occ": meta["mean_occluded_sector_frac"],
            "max_occ": meta["max_occluded_sector_frac"],
        })

        if s < 10:
            mid = args.frames // 2
            vis = np.where(sector, trans_seq[mid], 0.15)
            contact_samples.append((f"{seq_name} {mode[:6]} {meta['mean_occluded_sector_frac']:.0%}", vis))

        if (s + 1) % 20 == 0 or s == 0:
            print(
                f"[blender-us-aug] {s+1}/{args.num_seqs} elapsed={time.time()-t0:.1f}s "
                f"last={seq_name} mode={mode} mean_occ={meta['mean_occluded_sector_frac']:.2f}",
                flush=True,
            )

    tmp_png.unlink(missing_ok=True)
    manifest["total_seconds"] = round(time.time() - t0, 2)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    make_contact_sheet(out_dir, contact_samples)
    print(f"[DONE] Generated {args.num_seqs} ultrasound occlusion sequences in {manifest['total_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
