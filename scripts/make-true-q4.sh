#!/bin/bash
# Make a copy of Qwen4-35B-A3B whose large parts really are 4 bit. The file called UD-Q4_K_XL keeps its attention
# at 8 bit and most experts at 5 or 6 bit, which is what slows it down on older cards.
#   scripts/make-true-q4.sh <first part .gguf> <second part .gguf> <empty output folder>
# Only the first part is written; the second is unchanged and used as it is. Needs about 21 GB in the output folder.
set -euo pipefail
A=$(readlink -f "${1:?first part}"); B=$(readlink -f "${2:?second part}"); mkdir -p "${3:?output folder}"; O=$(readlink -f "$3")
[ -z "$(ls -A "$O")" ] || { echo "$O is not empty" >&2; exit 1; }
IMAGE="${LLAMA_QUANTIZE_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.1.1}"
docker run --rm -v "$A:/in/m-00001-of-00002.gguf:ro" -v "$B:/in/m-00002-of-00002.gguf:ro" -v "$O:/out:z" --entrypoint sh "$IMAGE" -c '
set -e; ln -s /dev/null /out/q-00002-of-00002.gguf; cd /app
./llama quantize --allow-requantize --keep-split \
  --tensor-type "per_layer_token_embd=iq4_nl" --tensor-type "token_embd=iq4_nl" \
  --tensor-type "ffn_(up|gate|down)_exps=q4_k" --tensor-type "attn_qkv_gate=q4_k" --tensor-type "ssm_out=q4_k" \
  --tensor-type "attn_(q|output)\.weight=q4_k" --tensor-type "^output\.weight=q5_k" \
  --tensor-type "ple_(key|value)=bf16" --tensor-type "indexer=bf16" \
  /in/m-00001-of-00002.gguf /out/q Q8_0 "$(nproc)"
rm /out/q-00002-of-00002.gguf'
ls -la "$O"
