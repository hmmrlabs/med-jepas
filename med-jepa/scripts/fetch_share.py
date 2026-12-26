# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright>=1.48"]
# ///
"""Download a file from a OneDrive / SharePoint share link that refuses plain curl.

Headless Chromium opens the share link (which sets the session cookies), clicks Download, and
reads the real download URL from the browser's download event. The browser download is then
cancelled and the file is fetched with curl using the same cookies, so a dropped connection
resumes (`-C -`) instead of starting over.

Usage: uv run fetch_share.py <share-url> <output-file>
"""

import re
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    share_url, out = sys.argv[1], Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(accept_downloads=True, locale="en-US")
        page = context.new_page()
        page.goto(share_url, wait_until="networkidle", timeout=120_000)
        print("landed on", page.url.split("?")[0], flush=True)
        # the page language follows the share owner, so match "Download" in English or Chinese
        button = page.get_by_role("button", name=re.compile(r"^\s*(Download|下载)\s*$")).first
        with page.expect_download(timeout=120_000) as info:
            button.click()
        download = info.value
        url = download.url
        print("file name:", download.suggested_filename, flush=True)
        download.cancel()
        cookies = "; ".join(f"{c['name']}={c['value']}" for c in context.cookies(url))
        agent = page.evaluate("navigator.userAgent")
        browser.close()

    header = out.with_suffix(out.suffix + ".cookies")
    header.write_text(f"Cookie: {cookies}\n")
    header.chmod(0o600)
    try:
        for attempt in range(1, 21):
            result = subprocess.run(
                [
                    "curl",
                    "-fL",
                    "-C",
                    "-",
                    "--retry",
                    "5",
                    "--retry-delay",
                    "5",
                    "--speed-limit",
                    "10000",
                    "--speed-time",
                    "60",
                    "-H",
                    f"@{header}",
                    "-A",
                    agent,
                    "-o",
                    str(out),
                    url,
                ]
            )
            if result.returncode == 0:
                break
            print(f"curl exit {result.returncode}, resuming (attempt {attempt})", flush=True)
            time.sleep(5)
        else:
            sys.exit("download did not finish after 20 attempts")
    finally:
        header.unlink(missing_ok=True)
    print(f"done: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
