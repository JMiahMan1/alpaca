# The stock server image with a llama.cpp built for the P100 (sm_60) and the RTX 40xx (sm_89) beside it.
# Built by scripts/build-p100-engine.sh, which puts the compiled files in bin/.
ARG STOCK_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.1.1
FROM ${STOCK_IMAGE}
COPY bin/ /p100/
RUN mv /app/llama-server /app/llama-server-stock \
 && printf '#!/bin/sh\nLD_LIBRARY_PATH="/p100:$LD_LIBRARY_PATH" exec /p100/llama-server "$@"\n' > /app/llama-server \
 && chmod 755 /app/llama-server
# The switches that measured faster and keep the answers the same. The size of the expert cache depends on
# the cards and the model, so it is not set here: LLAMA_MOE_CACHE comes from .env.
ENV GGML_CUDA_TOP_K_SELECT=1 GGML_CUDA_GETROWS_FLAT_MAX=64 GGML_CUDA_GETROWS_Q4_0_BLK=1 GGML_GDN_LPC=16 \
    LLAMA_QWEN4EXP_HC_FOLD=1 GGML_SCHED_SPLIT_INPUTS_CAP=1 LLAMA_QSA_CHUNK=64 LLAMA_QSA_PAD=1 \
    LLAMA_MMVQ_MMID_MAX=31 LLAMA_QSA_POOL_VIEW=1 LLAMA_MOE_CACHE_MAXTOK=31 LLAMA_MOE_CACHE_INTERVAL=128 \
    LLAMA_SCHED_PREFETCH=1 LLAMA_SCHED_WPF=1000 GGML_OP_OFFLOAD_MIN_BATCH=64 \
    LLAMA_PROMPT_SHARE=28
