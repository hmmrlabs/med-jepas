# Data download scripts

Neither script redistributes data: each fetches it from the authors' own hosting.

- `fetch_share.py`: downloads a file from a OneDrive or SharePoint share link that refuses plain `curl`, such as the CCEDD slides that Cx22 needs (the link is in github.com/nachifur/LLPC). Headless Chromium opens the link, clicks Download and reads the real download URL. Then `curl` fetches the file with the browser's cookies and resumes if the connection drops. Run it with `uv run scripts/fetch_share.py <share-url> <output-file>`; uv installs Playwright from the script header, and Chromium needs `uv run --with playwright playwright install chromium` once.
- `fetch_cric.py`: downloads the CRIC Cervix collection from figshare (the Bethesda labels and the 400 slide images, about 0.9 GB), checks every file against figshare's MD5 and writes `MANIFEST.json`. Rerunning it skips files that are already complete. Run it with `python3 scripts/fetch_cric.py <output-dir>`. CRIC is CC BY 4.0: cite Rezende et al., Scientific Data 2021.

Check each dataset's terms before using it. Cx22 and CCEDD state no licence; their authors ask to be cited.
