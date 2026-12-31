#!/usr/bin/env bash
# Run run_job.py in a container with no Docker, root or GCS login (a Sparkie job).
# Unpacks Ubuntu 24.04's Blender and ffmpeg without root, and stands in for the two
# `docker run` calls run_job.py makes. Arguments are passed on to run_job.py.
# JOB_SCRIPT picks another wrapper, e.g. run_us_aug_job.py.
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
sed -i 's/__CUDA_ARCH__ <= 899/__CUDA_ARCH__ <= 1299/' \
    "$R/usr/share/blender/scripts/addons/cycles/source/kernel/device/cuda/config.h"

# nvcc and friends, which Cycles needs to compile its CUDA kernel on first use.
mkdir "$W/cuda"
while read -r path sum; do
    curl -sfL -o "$W/cuda.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/$path"
    echo "$sum  $W/cuda.tar.xz" | sha256sum -c --quiet -
    tar -xJf "$W/cuda.tar.xz" --strip-components=1 -C "$W/cuda"
done <<'LIST'
cuda_nvcc/linux-sbsa/cuda_nvcc-linux-sbsa-13.0.48-archive.tar.xz 3146cee5148535cb06ea5727b6cc1b0d97a85838d1d98514dc6a589ca38e1495
cuda_crt/linux-sbsa/cuda_crt-linux-sbsa-13.0.48-archive.tar.xz f50e86885ab56ae1b8ea4d908ede5a7995131d768c4458c2252f96c1c281c7ed
cuda_cudart/linux-sbsa/cuda_cudart-linux-sbsa-13.0.48-archive.tar.xz 796da98c6868eb8aa0de5c28f4fb7fb77c2250cd91c9a763a2169faec95fc5dc
libnvvm/linux-sbsa/libnvvm-linux-sbsa-13.0.48-archive.tar.xz 9eaf1f43a44754221e61c19381f7c96563a566b9dc137b96edc28233fba146b2
LIST
L="$R/usr/lib/aarch64-linux-gnu"
cat > "$W/bin/docker" <<EOF
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$L:$R/usr/lib:$L/blas:$L/lapack:$L/pulseaudio"
entry="$R/usr/bin/blender -b"
while [ \$# -gt 0 ]; do
  case "\$1" in
    run|--rm) shift ;;
    -u|-e|--gpus) shift 2 ;;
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
PATH="$W/bin:$W/cuda/bin:$PATH" GCLOUD="$W/bin/gcloud" PYTHONPATH="$W/runtrack" \
    python3 "$SRC/${JOB_SCRIPT:-run_job.py}" "$@"
