#!/usr/bin/env bash
# Unpack Ubuntu's Blender without root (a Sparkie job), then run augment.py with it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="$(mktemp -d)"
mkdir -p "$W/lists/partial" "$W/cache/archives/partial" "$W/root"
APT=(apt-get -o Dir::State::Lists="$W/lists" -o Dir::Cache="$W/cache" -o Debug::NoLocking=1
     -o APT::Sandbox::User="$(id -un)")
"${APT[@]}" update -qq
"${APT[@]}" install -y -qq --download-only --no-install-recommends \
    blender python3-numpy libgl1 libegl1 libxrender1 libxi6 libxxf86vm1 libxfixes3 libxkbcommon0
for deb in "$W"/cache/archives/*.deb; do dpkg-deb -x "$deb" "$W/root"; done
R="$W/root"
L="$R/usr/lib/aarch64-linux-gnu"
cat > "$W/blender" <<SH
#!/bin/sh
export LD_LIBRARY_PATH="$L:$R/usr/lib:$L/blas:$L/lapack:$L/pulseaudio"
export BLENDER_SYSTEM_SCRIPTS="$R/usr/share/blender/scripts"
export BLENDER_SYSTEM_DATAFILES="$R/usr/share/blender/datafiles"
export PYTHONPATH="$R/usr/lib/python3/dist-packages"
exec "$R/usr/bin/blender" "\$@"
SH
chmod +x "$W/blender"
uv run --script "$HERE/augment.py" --blender "$W/blender" "$@"
