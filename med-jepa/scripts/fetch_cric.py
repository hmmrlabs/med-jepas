"""Download the CRIC Cervix collection from figshare: the Bethesda labels and the 400 slide images.

Every file is checked against the MD5 that figshare publishes, and a file already present with
the right MD5 is skipped, so the script can be rerun after an interruption. MANIFEST.json records
each file with its MD5 and figshare article.

CRIC Cervix (Rezende et al., Scientific Data 2021, doi:10.1038/s41597-021-00933-8) is published
under CC BY 4.0: cite the paper when you use it.

Usage: python3 fetch_cric.py <output-dir>
"""

import hashlib
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.figshare.com/v2"
COLLECTION = 4960286


HEADERS = {"User-Agent": "dataset-fetch/1.0"}


def get(url: str):
    """GET JSON from the figshare API. figshare answers 403 to bursts, so calls are paced and a
    refusal waits a minute or more before the next try."""
    for attempt in range(8):
        time.sleep(1.0)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=HEADERS), timeout=60
            ) as r:
                return json.load(r)
        except OSError:
            if attempt == 7:
                raise
            time.sleep(60 * (attempt + 1))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def fetch(job: tuple) -> str | None:
    """Download one file until its MD5 matches; return its path if it never does."""
    url, path, checksum = job[:3]
    for attempt in range(5):
        if path.exists() and md5(path) == checksum:
            return None
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=120) as r, path.open("wb") as f:
                shutil.copyfileobj(r, f)
        except OSError:
            time.sleep(30 * (attempt + 1))
    return None if path.exists() and md5(path) == checksum else str(path)


def main() -> None:
    out = Path(sys.argv[1])
    (out / "images").mkdir(parents=True, exist_ok=True)
    articles = get(f"{API}/collections/{COLLECTION}/articles?page_size=1000")
    print(len(articles), "articles", flush=True)
    cache = out / "figshare_metadata.json"
    metas = json.loads(cache.read_text()) if cache.exists() else {}
    jobs = []
    for i, article in enumerate(articles):
        key = str(article["id"])
        if key not in metas:
            metas[key] = get(f"{API}/articles/{key}")
            cache.write_text(json.dumps(metas))
            if i % 50 == 0:
                print(f"metadata {i}/{len(articles)}", flush=True)
        meta = metas[key]
        # one article holds the labels; each of the others holds one slide image
        folder = out / "images" if "Slide" in article["title"] else out
        for f in meta["files"]:
            jobs.append(
                (
                    f["download_url"],
                    folder / f["name"],
                    f["computed_md5"],
                    article["id"],
                    article["title"],
                )
            )
    print(len(jobs), "files", flush=True)
    with ThreadPoolExecutor(3) as pool:
        bad = [b for b in pool.map(fetch, jobs) if b]
    manifest = [
        {
            "file": str(path.relative_to(out)),
            "md5": checksum,
            "figshare_article": aid,
            "title": title,
        }
        for _, path, checksum, aid, title in jobs
    ]
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    if bad:
        sys.exit(f"MD5 mismatch after retries: {bad}")
    print("done:", sum(path.stat().st_size for _, path, *_ in jobs), "bytes")


if __name__ == "__main__":
    main()
