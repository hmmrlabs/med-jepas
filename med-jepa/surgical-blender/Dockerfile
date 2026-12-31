# devel, not base: Cycles compiles its CUDA kernel with nvcc and g++ on first use.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
        blender \
        ffmpeg \
        python3-numpy \
        python3-pil \
        libgl1 \
        libegl1 \
        libxrender1 \
        libxi6 \
        libxxf86vm1 \
        libxfixes3 \
        libxkbcommon0 && \
    rm -rf /var/lib/apt/lists/*

# Blender 4.0 predates the GB10 (sm_121): give it the launch bounds it uses for 7.x/8.x.
RUN f=/usr/share/blender/scripts/addons/cycles/source/kernel/device/cuda/config.h && \
    sed -i 's/__CUDA_ARCH__ <= 899/__CUDA_ARCH__ <= 1299/' "$f" && grep -q '__CUDA_ARCH__ <= 1299' "$f"

WORKDIR /workspace
ENTRYPOINT ["blender", "-b"]
