#!/usr/bin/env python3
"""Runtrack + GCS wrapper for E10a blender-us-aug (ultrasound acoustic shadow & dropout bank).

Queues via `sparkie run --name "blender-us-aug: v1 (200 x 16f)" -- python3 run_us_aug_job.py`
Logs live metrics to Runtrack and syncs overlays + logs to gs://gavel-mrf-dev-sparkie/blender-us-aug/.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None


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
    log_fh.write(f"[gcs] syncing {local_dir} -> {gcs_uri}\n")
    log_fh.flush()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        log_fh.write(f"[gcs] WARNING rsync failed (rc={res.returncode}): {res.stderr.strip()}\n")
        log_fh.flush()
        return False
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="v1")
    p.add_argument("--out-root", default="/var/tmp/jepas-assets/blender-us-aug")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    p.add_argument("--num-seqs", type=int, default=200)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    script_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "render.log"
    gcs_uri = f"gs://{args.bucket}/blender-us-aug/{args.run_name}"

    rt_client, rt_run = None, None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="surgical-blender",
                name=f"blender_us_aug_{args.run_name}",
                model="blender-4.0-cycles-us-shadow",
                config=vars(args) | {"gcs_uri": gcs_uri},
                datasets=["aimi-echonet-dynamic", "aimi-open-pocus"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    t0 = time.time()
    cmd = [
        "docker", "run", "--rm",
        "-u", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{script_dir}:/scripts:ro",
        "-v", f"{out_dir}:/out",
        "surgical-blender:latest",
        "-P", "/scripts/render_us_occlusions.py",
        "--",
        "--output-dir", "/out",
        "--num-seqs", str(args.num_seqs),
        "--frames", str(args.frames),
        "--size", str(args.size),
        "--samples", str(args.samples),
        "--seed", str(args.seed),
    ]

    with open(log_path, "w") as log_fh:
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fh.write(line)
                log_fh.flush()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Blender render_us_occlusions failed with rc={rc}")

            manifest = json.loads((out_dir / "manifest.json").read_text())
            mean_occs = [s["mean_occ"] for s in manifest["sequences"]]
            if rt_run is not None:
                rt_run.log(
                    1,
                    metrics={
                        "num_seqs": float(args.num_seqs),
                        "render_seconds": float(manifest["total_seconds"]),
                        "mean_sector_occlusion": float(sum(mean_occs) / max(len(mean_occs), 1)),
                    },
                )

            gcs_sync(out_dir, gcs_uri, log_fh)

            if rt_run is not None:
                rt_run.finish(
                    status="completed",
                    log=f"{gcs_uri}/render.log",
                )
            if rt_client is not None:
                # Job tokens may not register datasets; the render still counts.
                try:
                    total_files = sum(1 for f in out_dir.rglob("*") if f.is_file())
                    total_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
                    rt_client.dataset(
                        name=f"blender-us-aug-{args.run_name}",
                        uri=f"{gcs_uri}/",
                        description=f"Blender-rendered ultrasound acoustic shadow & dropout overlay bank ({args.num_seqs} x {args.frames}f, {args.size}x{args.size}).",
                        license="Proprietary / Internal",
                        size_bytes=total_bytes,
                        files=total_files,
                        metadata={"spark_copy": str(out_dir), "domain": "biomedical, ultrasound, occlusion"},
                    )
                except Exception as e:
                    print(f"[runtrack] Warning: dataset not registered: {e}", flush=True)
            print(f"[DONE] blender-us-aug {args.run_name} synced to {gcs_uri} in {time.time()-t0:.1f}s", flush=True)
        except Exception as exc:
            log_fh.write(f"\n[ERROR] {exc}\n")
            log_fh.flush()
            gcs_sync(out_dir, gcs_uri, log_fh)
            if rt_run is not None:
                rt_run.finish(status="failed", error=str(exc), log=f"{gcs_uri}/render.log")
            raise


if __name__ == "__main__":
    main()
