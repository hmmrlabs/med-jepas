# /// script
# requires-python = ">=3.11"
# dependencies = ["redivis>=0.23,<0.24"]
# ///
"""Download Stanford AIMI datasets from Redivis, check them, and optionally copy them to a bucket
and record them in Runtrack.

Each dataset's files land in <output-dir>/<name>/raw/. Every file is checked against the MD5 that
Redivis publishes, and a file already present with the right MD5 is skipped, so the script can be
rerun after an interruption. MANIFEST.json beside raw/ records each file with its size and MD5.

Access needs a Redivis account approved for each dataset under the Stanford AIMI research use
agreement (non-commercial, approved users only). The script reads the account's API token from
REDIVIS_API_TOKEN and never prints or stores it. Keep the token in a file only you can read, such as
~/.config/redivis.env, and load it into the environment of the run; never commit it.

With --bucket, each dataset's raw/ is copied with `gcloud storage rsync` to gs://BUCKET/<name>/,
using whatever gcloud credentials the environment provides (CLOUDSDK_AUTH_ACCESS_TOKEN_FILE, for
example). With RUNTRACK_URL set, each dataset is registered in Runtrack (the bucket copy if there is
one, else the local copy) and the download is logged as one run in --project.

Run it with uv, which installs redivis from the header above:

    uv run scripts/fetch_redivis.py <output-dir> [--datasets NAME ...] [--bucket BUCKET]
"""

import argparse
import base64
import datetime
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ORG = "aimi"
# name -> (Redivis dataset reference in the aimi organization, description)
DATASETS = {
    "echonet-dynamic": (
        "echonet_dynamic:66s1",
        "EchoNet-Dynamic: 10,030 apical four-chamber echocardiogram videos with ejection fraction, "
        "end-systolic and end-diastolic volumes, and left-ventricle tracings (one zip).",
    ),
    "echonet-pediatric": (
        "echonet_pediatric:1ca5",
        "EchoNet-Pediatric: paediatric echocardiogram videos (apical four-chamber and parasternal "
        "short axis) with ejection fraction labels and tracings.",
    ),
    "echonet-lvh": (
        "echonet_lvh:cchq",
        "EchoNet-LVH: about 12,000 parasternal long-axis echocardiogram videos with "
        "left-ventricular wall thickness and chamber dimension measurements (one zip).",
    ),
    "echonet-tee-view": (
        "echonet_tee_view_classifier:2fw6",
        "EchoNet TEE view classifier: transesophageal echocardiogram clips labelled by "
        "standard view, with a manifest.",
    ),
    "open-pocus": (
        "open_pocus:9e5t",
        "Open POCUS: point-of-care lung ultrasound clips and images (one zip).",
    ),
}
LICENSE = "Stanford AIMI research use agreement: non-commercial, approved users only"


def md5_b64(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return base64.b64encode(h.digest()).decode()


def rel_path(f) -> Path:
    """The file's path inside its dataset, such as A4C/FileList.csv. Several datasets reuse a
    file name in different folders, so the folder is kept. A path that would leave raw/ is
    refused."""
    rel = Path(f.path)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise RuntimeError(f"refusing file path {f.path!r}")
    return rel


def fetch_one(f, raw: Path) -> tuple[str, int, str, bool]:
    """Download one Redivis file into raw/ unless a copy with the right MD5 is already there.
    Returns (path, size, md5, downloaded)."""
    rel = rel_path(f)
    dest = raw / rel
    want = f.properties["md5_hash"]
    if dest.exists() and dest.stat().st_size == f.size and md5_b64(dest) == want:
        return str(rel), f.size, want, False
    dest.parent.mkdir(parents=True, exist_ok=True)
    f.download(str(dest), overwrite=True, progress=False)
    got = md5_b64(dest)
    if got != want:
        raise RuntimeError(f"{rel}: MD5 {got} does not match Redivis {want}")
    return str(rel), f.size, want, True


def fetch(name: str, ref: str, out: Path, workers: int) -> dict:
    import redivis

    dataset = redivis.organization(ORG).dataset(ref)
    raw = out / name / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files = [f for table in dataset.list_tables() for f in table.list_files()]
    paths = [rel_path(f) for f in files]
    if len(set(paths)) != len(paths):
        raise RuntimeError(f"{name}: Redivis lists two files at the same path")
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda f: fetch_one(f, raw), files))
    manifest = {
        "source": f"redivis:{ORG}.{ref}",
        "license": LICENSE,
        "downloaded": datetime.date.today().isoformat(),
        "files": [{"path": n, "size": s, "md5_b64": m} for n, s, m, _ in rows],
    }
    (out / name / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    # A copy inside raw/ travels with the files to the bucket.
    (raw / "MANIFEST.json").write_text((out / name / "MANIFEST.json").read_text())
    return {
        "files": len(rows),
        "bytes": sum(s for _, s, _, _ in rows),
        "downloaded": sum(d for *_, d in rows),
    }


def rsync(src: Path, uri: str) -> None:
    subprocess.run(["gcloud", "storage", "rsync", "-r", "--quiet", str(src), uri], check=True)


class Runtrack:
    """The three Runtrack calls this script needs, over its JSON API."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def post(self, path: str, data: dict) -> dict:
        req = urllib.request.Request(
            self.url + path, json.dumps(data).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)


def git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("output_dir", type=Path)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--bucket", help="copy each dataset to gs://BUCKET/<name>/")
    p.add_argument("--project", default="med-jepa", help="Runtrack project for the run")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if not os.environ.get("REDIVIS_API_TOKEN"):
        sys.exit("REDIVIS_API_TOKEN is not set")
    out = args.output_dir.expanduser().resolve()

    tracker = Runtrack(os.environ["RUNTRACK_URL"]) if os.environ.get("RUNTRACK_URL") else None
    run_id = None
    if tracker:
        # A run can only name datasets that are registered when it starts, so register them
        # first from Redivis' own sizes, then again with what actually arrived.
        import redivis

        for name in args.datasets:
            ref = DATASETS[name][0]
            props = redivis.organization(ORG).dataset(ref).get().properties
            register(tracker, name, out, args.bucket, props.get("totalNumBytes"), None)
        today = datetime.date.today().strftime("%Y%m%d")
        run_id = tracker.post(
            "/api/runs",
            {
                "project": args.project,
                "name": f"fetch_redivis_{today}",
                "model": "",
                "revision": git_revision(),
                "datasets": [f"aimi-{n}" for n in args.datasets],
                "config": {
                    "source": f"redivis:{ORG}",
                    "datasets": args.datasets,
                    "bucket": args.bucket or "",
                    "output_dir": str(out),
                },
            },
        )["id"]

    try:
        for step, name in enumerate(args.datasets):
            ref = DATASETS[name][0]
            print(f"{name}: fetching redivis:{ORG}.{ref}", flush=True)
            got = fetch(name, ref, out, args.workers)
            print(
                f"{name}: {got['files']} files, {got['bytes'] / 1e9:.2f} GB, "
                f"{got['downloaded']} downloaded this time",
                flush=True,
            )
            if args.bucket:
                rsync(out / name / "raw", f"gs://{args.bucket}/{name}/")
                print(f"{name}: copied to gs://{args.bucket}/{name}/", flush=True)
            if tracker:
                register(tracker, name, out, args.bucket, got["bytes"], got["files"])
                tracker.post(
                    f"/api/runs/{run_id}/log",
                    {
                        "step": step,
                        "metrics": {
                            "dataset_gb": got["bytes"] / 1e9,
                            "files": got["files"],
                            "downloaded_files": got["downloaded"],
                        },
                    },
                )
    except Exception as e:
        if tracker:
            tracker.post(f"/api/runs/{run_id}/finish", {"status": "failed", "error": repr(e)})
        raise
    if tracker:
        tracker.post(f"/api/runs/{run_id}/finish", {"status": "completed"})
    return 0


def register(tracker: Runtrack, name: str, out: Path, bucket: str | None, size, files) -> None:
    ref, description = DATASETS[name]
    copy = f"{out / name}/ (raw/ and MANIFEST.json)"
    meta = {
        "source": f"https://redivis.com/datasets/{ref.split(':')[1]}",
        "redivis_reference": f"{ORG}.{ref}",
        "downloaded": datetime.date.today().isoformat(),
        "checksums": "MANIFEST.json (Redivis MD5s, checked on download)",
        "spark_copy": copy,
        "access": "Approved Redivis accounts only; do not share outside the approved team",
        "fetcher": "med-jepa/scripts/fetch_redivis.py",
        "domain": "biomedical, ultrasound",
    }
    tracker.post(
        "/api/datasets",
        {
            "name": f"aimi-{name}",
            "uri": f"gs://{bucket}/{name}/" if bucket else f"file://{out / name}/raw/",
            "description": description,
            "license": LICENSE,
            "size_bytes": size,
            "files": files,
            "metadata": meta,
        },
    )


if __name__ == "__main__":
    sys.exit(main())
