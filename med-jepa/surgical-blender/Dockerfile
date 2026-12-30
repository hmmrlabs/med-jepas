FROM nvidia/cuda:13.0.0-base-ubuntu24.04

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

WORKDIR /workspace
ENTRYPOINT ["blender", "-b"]
