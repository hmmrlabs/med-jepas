#!/usr/bin/env bash
# Run run_job.py in a container with no Docker, root or GCS login (a Sparkie job).
# Unpacks Ubuntu 24.04's Blender and ffmpeg without root, and stands in for the two
# `docker run` calls run_job.py makes. Arguments are passed on to run_job.py.
# Nothing is uploaded to GCS from here.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
W="$(mktemp -d)"
mkdir -p "$W/lists/partial" "$W/cache/archives/partial" "$W/root" "$W/bin"
APT=(apt-get -o Dir::State::Lists="$W/lists" -o Dir::Cache="$W/cache" -o Debug::NoLocking=1
     -o APT::Sandbox::User="$(id -un)")
"${APT[@]}" update -qq
"${APT[@]}" install -y -qq --download-only --no-install-recommends \
    blender ffmpeg python3-numpy python3-pil libgl1 libegl1 libxrender1 libxi6 \
    libxxf86vm1 libxfixes3 libxkbcommon0
for deb in "$W"/cache/archives/*.deb; do dpkg-deb -x "$deb" "$W/root"; done

R="$W/root"
L="$R/usr/lib/aarch64-linux-gnu"
cat > "$W/bin/docker" <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$L:$R/usr/lib:$L/blas:$L/lapack:$L/pulseaudio"
entry="$R/usr/bin/blender -b"
while [ \$# -gt 0 ]; do
  case "\$1" in
    run|--rm) shift ;;
    -u) shift 2 ;;
    -v) IFS=: read -r host inside _ <<< "\$2"; declare "M_\${inside#/}=\$host"; shift 2 ;;
    --entrypoint) entry="$R/usr/bin/\$2"; shift 2 ;;
    *) shift; break ;;
  esac
done
args=()
for a in "\$@"; do
  for m in scripts out clip; do
    v="M_\$m"
    if [[ -n "\${!v:-}" && ( "\$a" == "/\$m" || "\$a" == "/\$m/"* ) ]]; then a="\${!v}\${a#/\$m}"; break; fi
  done
  args+=("\$a")
done
export BLENDER_SYSTEM_SCRIPTS="$R/usr/share/blender/scripts"
export BLENDER_SYSTEM_DATAFILES="$R/usr/share/blender/datafiles"
export PYTHONPATH="$R/usr/lib/python3/dist-packages" OCIO=
exec \$entry "\${args[@]}"
EOF
printf '#!/bin/sh\necho "no GCS login in this container; not uploaded" >&2\nexit 1\n' > "$W/bin/gcloud"
chmod +x "$W/bin/docker" "$W/bin/gcloud"

git clone -q https://github.com/hmmrlabs/runtrack "$W/runtrack"
git -C "$W/runtrack" checkout -q origin/datasets
PATH="$W/bin:$PATH" GCLOUD="$W/bin/gcloud" PYTHONPATH="$W/runtrack" \
    python3 "$SRC/run_job.py" "$@"
