#!/usr/bin/env python3
"""Runtrack + GCS wrapper for headless Blender surgical phantom video generation on Spark.

Designed to be queued via `sparkie run --name "surgical-blender: ..." -- python3 run_job.py ...`
Logs live metrics to Runtrack (http://127.0.0.1:8765) and syncs intermediate logs + rendered
assets to gs://gavel-mrf-dev-sparkie/surgical-blender/<run_name>/ after every clip.
"""

import argparse
import datetime
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# Import Runtrack's built-in dependency-free client from ~/Development/runtrack
RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None


DEFAULT_CLIPS = [
    {"name": "clip01_30deg_tool_smoke", "scope_angle": 30, "smoke": 0.45, "seed": 101},
    {"name": "clip02_0deg_heavy_smoke", "scope_angle": 0, "smoke": 0.75, "seed": 202},
    {"name": "clip03_30deg_clean_tool", "scope_angle": 30, "smoke": 0.0, "seed": 303},
]


def make_spread_clips(n, base):
    """All-new clips whose tool motion is delayed by up to 0.6 of the clip."""
    clips = []
    for i in range(n):
        rng = random.Random(base + i)
        angle = rng.choice([0, 15, 30])
        smoke = 0.0 if i % 4 == 0 else round(rng.uniform(0.3, 0.75), 2)
        clips.append({
            "name": f"clip{i + 1:03d}_{angle}deg_{'smoke' if smoke else 'clean'}",
            "scope_angle": angle,
            "smoke": smoke,
            "seed": base + i,
            "tool_delay": round(rng.uniform(-0.2, 0.45), 2),
            "tool_offset_mm": round(rng.uniform(-6.0, 6.0), 1),
            "tool_shift": round(rng.uniform(0.0, 0.6), 2),
        })
    return clips


def make_clips(n):
    """The three pilot clips, then clips that vary smoke, scope angle and the tool's sweep."""
    clips = list(DEFAULT_CLIPS[:n])
    for i in range(len(clips), n):
        rng = random.Random(1000 + i)
        angle = rng.choice([0, 15, 30])
        smoke = 0.0 if i % 4 == 0 else round(rng.uniform(0.3, 0.75), 2)
        clips.append({
            "name": f"clip{i + 1:02d}_{angle}deg_{'smoke' if smoke else 'clean'}",
            "scope_angle": angle,
            "smoke": smoke,
            "seed": 1000 + i,
            "tool_delay": round(rng.uniform(-0.2, 0.45), 2),
            "tool_offset_mm": round(rng.uniform(-6.0, 6.0), 1),
        })
    return clips


def gcs_sync(local_dir: Path, gcs_uri: str, log_fh):
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    token_file = os.environ.get(
        "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE",
        str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token"),
    )
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = token_file
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    cmd = [gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri]
    msg = f"[gcs] syncing {local_dir} -> {gcs_uri}\n"
    sys.stdout.write(msg)
    sys.stdout.flush()
    log_fh.write(msg)
    log_fh.flush()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        err = f"[gcs] WARNING rsync failed (rc={res.returncode}): {res.stderr.strip()}\n"
        sys.stderr.write(err)
        log_fh.write(err)
        log_fh.flush()
        return False
    return True


def make_mp4(clip_dir: Path, fps: int):
    # Encode side-by-side preview MP4 (left_rgb) via dockerized ffmpeg or host ffmpeg
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{clip_dir}:/clip",
        "--entrypoint", "ffmpeg",
        "surgical-blender:latest",
        "-y", "-framerate", str(fps),
        "-i", "/clip/left_rgb/%04d.png",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "/clip/preview_left.mp4",
    ]
    subprocess.run(cmd, capture_output=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default=f"sb_pilot_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}")
    p.add_argument("--out-root", default="/var/tmp/jepas-assets/surgical-blender")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--clips", type=int, default=3, help="Number of clips; beyond 3 they are generated")
    p.add_argument("--seed-base", type=int, default=0,
                   help="If set, generate every clip from this seed and spread the tool's timing")
    p.add_argument("--allow-cpu", action="store_true", help="Render on CPU if no GPU is found")
    args = p.parse_args()

    script_dir = Path(__file__).resolve().parent
    run_dir = Path(args.out_root) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "render.log"
    kernel_cache = Path(args.out_root) / ".cycles-cache"
    kernel_cache.mkdir(exist_ok=True)
    gcs_uri = f"gs://{args.bucket}/surgical-blender/{args.run_name}"

    clips = (make_spread_clips(args.clips, args.seed_base) if args.seed_base
             else make_clips(max(1, args.clips)))

    rt_run = None
    rt_client = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="surgical-blender",
                name=args.run_name,
                model="blender-4.0-cycles-stereo",
                config={
                    "frames_per_clip": args.frames,
                    "fps": args.fps,
                    "resolution": [args.width, args.height],
                    "samples": args.samples,
                    "clips": clips,
                    "gcs_uri": gcs_uri,
                },
                datasets=["serv-ct"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: could not connect to Runtrack: {e}", flush=True)

    manifest = {"run_name": args.run_name, "gcs_uri": gcs_uri, "clips": []}
    t_start = time.time()

    with open(log_path, "w") as log_fh:
        try:
            for step, c in enumerate(clips, start=1):
                clip_dir = run_dir / c["name"]
                clip_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    "docker", "run", "--rm",
                    "--gpus", "all",
                    "-u", f"{os.getuid()}:{os.getgid()}",
                    # Keep the compiled CUDA kernel between clips and runs.
                    "-v", f"{kernel_cache}:/cache",
                    "-e", "XDG_CACHE_HOME=/cache",
                    "-v", f"{script_dir}:/scripts:ro",
                    "-v", f"{clip_dir}:/out",
                    "surgical-blender:latest",
                    "-P", "/scripts/render_surgical_phantom.py",
                    "--",
                    "--output-dir", "/out",
                    "--clip-name", c["name"],
                    "--frames", str(args.frames),
                    "--fps", str(args.fps),
                    "--width", str(args.width),
                    "--height", str(args.height),
                    "--samples", str(args.samples),
                    "--scope-angle", str(c["scope_angle"]),
                    "--smoke", str(c["smoke"]),
                    "--seed", str(c["seed"]),
                    "--tool-delay", str(c.get("tool_delay", 0.0)),
                    "--tool-offset-mm", str(c.get("tool_offset_mm", 0.0)),
                    "--tool-shift", str(c.get("tool_shift", 0.0)),
                ]
                header = f"\n=== Clip {step}/{len(clips)}: {c['name']} ===\n"
                sys.stdout.write(header)
                sys.stdout.flush()
                log_fh.write(header)
                log_fh.flush()

                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
                )
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_fh.write(line)
                    log_fh.flush()
                    if "Using Cycles multi-core CPU" in line and not args.allow_cpu:
                        proc.kill()
                        raise RuntimeError("Blender found no GPU (pass --allow-cpu to render anyway)")
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"Blender failed on {c['name']} with rc={rc}")

                make_mp4(clip_dir, args.fps)

                meta = json.loads((clip_dir / "occlusion_meta.json").read_text())
                vis_vals = [
                    fr["lesion_visible_frac"]
                    for fr in meta["per_frame"]
                    if fr["lesion_visible_frac"] is not None
                ]
                min_vis = min(vis_vals) if vis_vals else 1.0
                mean_vis = sum(vis_vals) / len(vis_vals) if vis_vals else 1.0

                manifest["clips"].append({
                    "name": c["name"],
                    "frames": meta["frames"],
                    "render_seconds": meta["render_seconds"],
                    "min_lesion_visible_frac": round(min_vis, 4),
                    "mean_lesion_visible_frac": round(mean_vis, 4),
                    "scope_angle_deg": c["scope_angle"],
                    "peak_smoke": c["smoke"],
                })
                (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

                if rt_run is not None:
                    rt_run.log(
                        step,
                        metrics={
                            "render_seconds": float(meta["render_seconds"]),
                            "min_lesion_visible_frac": float(min_vis),
                            "mean_lesion_visible_frac": float(mean_vis),
                            "peak_smoke": float(c["smoke"]),
                        },
                    )

                # Intermediate GCS sync after each clip (logs + rendered assets)
                gcs_sync(run_dir, gcs_uri, log_fh)

            total_s = round(time.time() - t_start, 2)
            manifest["total_seconds"] = total_s
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            gcs_sync(run_dir, gcs_uri, log_fh)

            if rt_run is not None:
                rt_run.finish(
                    status="completed",
                    log=f"{gcs_uri}/render.log",
                )
            if rt_client is not None:
                # Job tokens may not register datasets; the render still counts.
                try:
                    total_files = sum(1 for _ in run_dir.rglob("*") if _.is_file())
                    total_bytes = sum(f.stat().st_size for f in run_dir.rglob("*") if f.is_file())
                    rt_client.dataset(
                        name=f"surgical-blender-{args.run_name}",
                        uri=f"{gcs_uri}/",
                        description=f"Procedural stereo endoscopic phantom video pilot ({len(clips)} clips x {args.frames} frames, RGB+Depth+Seg+Occlusion GT, SERV-CT compatible).",
                        license="Proprietary / Internal",
                        size_bytes=total_bytes,
                        files=total_files,
                        metadata={"spark_copy": str(run_dir), "domain": "biomedical, surgical, occlusion, video"},
                    )
                except Exception as e:
                    print(f"[runtrack] Warning: dataset not registered: {e}", flush=True)
            print(f"\n[DONE] {args.run_name} finished in {total_s}s and synced to {gcs_uri}", flush=True)
        except Exception as exc:
            log_fh.write(f"\n[ERROR] {exc}\n")
            log_fh.flush()
            gcs_sync(run_dir, gcs_uri, log_fh)
            if rt_run is not None:
                rt_run.finish(status="failed", error=str(exc), log=f"{gcs_uri}/render.log")
            raise


if __name__ == "__main__":
    main()
