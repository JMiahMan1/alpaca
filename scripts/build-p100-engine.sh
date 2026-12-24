#!/bin/bash
# Build the llama.cpp server for a P100 beside an RTX 40xx: stock llama.cpp, the public P100 patches and our own.
#   scripts/build-p100-engine.sh
# Prints the image name to set as LLAMA_MAIN_BASE_IMAGE in .env. Works in memory (about 8 GB) because the CUDA
# compiler is large; set P100_BUILD_DIR to use a disk instead. Nothing running is changed.
set -euo pipefail
LLAMA_REV=171527522610996f5f0acf12334e185156ca8f44   # llama.cpp v1.1.0, the version the patches are written for
PATCH_REV=0db87ce73fce251cd8f9411bc5be336d2414d3fc   # shinbunbun/llama-cpp-p100-patches
CUDA_VERSION=12.8.1                                  # the last CUDA 12 that still builds for the P100
ARCHS="${P100_ARCHS:-60;89}"                         # 60 = P100, 89 = RTX 40xx
IMAGE="localhost/llama.cpp:server-cuda12-v1.1.0-p100"
HERE=$(cd "$(dirname "$0")/.." && pwd)
T="${P100_BUILD_DIR:-/dev/shm/p100-engine}"
mkdir -p "$T"/{cuda,dl,src,ctx/bin}

if [ ! -x "$T/cuda/bin/nvcc" ]; then
  URL=https://developer.download.nvidia.com/compute/cuda/redist
  curl -sSf "$URL/redistrib_$CUDA_VERSION.json" -o "$T/dl/r.json"
  python3 -I -c '
import json, sys
d = json.load(open(sys.argv[1]))
for k in ("cuda_nvcc", "cuda_cccl", "cuda_nvml_dev", "cuda_cudart", "libcublas", "cuda_nvtx", "cuda_profiler_api", "cuda_cuxxfilt", "cuda_nvrtc"):
    x = d.get(k, {}).get("linux-x86_64")
    if x:
        print(x["relative_path"], x["sha256"])' "$T/dl/r.json" > "$T/dl/list"
  while read -r path sum; do
    f="$T/dl/$(basename "$path")"
    curl -sSf "$URL/$path" -o "$f"
    echo "$sum  $f" | sha256sum -c --quiet
    tar xf "$f" -C "$T/cuda" --strip-components=1
    rm "$f"
  done < "$T/dl/list"
fi

ln -sfn lib "$T/cuda/lib64"  # where nvcc looks for its libraries

fetch() { # folder url revision
  rm -rf "$1"; git init -q "$1"; git -C "$1" fetch -q --depth 1 "$2" "$3"; git -C "$1" checkout -q FETCH_HEAD
}
fetch "$T/src/patches" https://github.com/shinbunbun/llama-cpp-p100-patches "$PATCH_REV"
fetch "$T/src/llama.cpp" https://github.com/ggml-org/llama.cpp "$LLAMA_REV"
for p in "$T"/src/patches/patches/*.patch "$HERE"/engine/p100/*.patch; do
  patch -d "$T/src/llama.cpp" -p1 -s --no-backup-if-mismatch < "$p" || { echo "does not apply: $p" >&2; exit 1; }
done

docker image inspect localhost/llama-toolchain:gcc14 >/dev/null 2>&1 || docker build -t localhost/llama-toolchain:gcc14 - <<'D'
FROM ubuntu:24.04
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc-14 g++-14 make cmake python3 git libssl-dev libgomp1 && rm -rf /var/lib/apt/lists/*
D
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$T/src/llama.cpp:/src:z" -v "$T:/b:z" -e ARCHS="$ARCHS" localhost/llama-toolchain:gcc14 bash -c '
set -e; export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14 PATH=/b/cuda/bin:$PATH
git config --global --add safe.directory /src
cmake -S /src -B /b/build -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=/b/cuda -DCMAKE_CUDA_COMPILER=/b/cuda/bin/nvcc \
  -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" \
  -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined > /b/cmake.log
nice -n 10 cmake --build /b/build -j"$(nproc)" --target llama-server ggml-cuda > /b/build.log
rm -rf /b/ctx/bin; mkdir -p /b/ctx/bin; cp -a /b/build/bin/. /b/ctx/bin/'
cp "$HERE/engine/p100/Dockerfile" "$T/ctx/"
docker build -q -t "$IMAGE" "$T/ctx" >/dev/null
echo "built $IMAGE. Set LLAMA_MAIN_BASE_IMAGE=$IMAGE in .env, then rebuild llama-server. $T can be deleted."
