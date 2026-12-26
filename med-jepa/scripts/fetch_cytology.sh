#!/usr/bin/env bash
# Download SIPaKMeD (Plissiti et al., ICIP 2018) and the Herlev Pap smear database from the
# authors' sites, resumably, and record SHA-256 sums of what arrived (neither site publishes
# checksums, so the sums cannot be checked against the source).
#
# SIPaKMeD: free for experimental use, cite the paper. Herlev: no licence stated, cite the site.
# Usage: scripts/fetch_cytology.sh <output-dir>   (about 5.3 GB)
set -u
out=${1:?usage: fetch_cytology.sh <output-dir>}

get() {
    for _ in 1 2 3 4 5 6 7 8; do
        curl -fsSL -C - --retry 5 --speed-limit 50000 --speed-time 60 -o "$2" "$1" && return 0
        sleep 10
    done
    echo "FAILED $1" >&2
    return 1
}

mkdir -p "$out/herlev/raw" "$out/sipakmed/raw"
(
    cd "$out/herlev/raw" || exit 1
    for f in smear2005 smear; do
        get "https://mde-lab.aegean.gr/images/stories/docs/$f.zip" "$f.zip"
    done
    sha256sum ./*.zip > SHA256SUMS
)
(
    cd "$out/sipakmed/raw" || exit 1
    for c in Dyskeratotic Koilocytotic Metaplastic Parabasal Superficial-Intermediate; do
        get "https://www.cs.uoi.gr/~marina/SIPAKMED/im_$c.7z" "im_$c.7z" &
    done
    wait
    get "https://www.cs.uoi.gr/~marina/SIPAKMED/Description_of_Features.pdf" Description_of_Features.pdf
    sha256sum ./*.7z ./*.pdf > SHA256SUMS
)
echo "Unpack SIPaKMeD with: uv tool run --from py7zr py7zr x <archive.7z> <dir>"
