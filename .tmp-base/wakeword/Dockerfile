# Training-only image: microWakeWord at a pinned commit, TensorFlow GPU.
#
# Nothing else in the stack uses this image. It is built and run through
# docker-compose.wakeword.yml, never by `docker compose up`. Feature
# generation is CPU-only; training uses the free slice of the one GPU.
FROM tensorflow/tensorflow:2.18.0-gpu

ARG MWW_COMMIT=4665173cd35f1cff9a61e06fc427f124766c488e
ARG MWW_REPO=https://github.com/kahrendt/microWakeWord.git

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/repo

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ffmpeg \
        libsndfile1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The pinned repo declares these; installing its own requirements keeps the
# recipe runnable without pulling the whole training stack into other images.
RUN pip install --no-cache-dir \
        "numpy>=2.0" \
        audiomentations \
        audio_metadata \
        datasets \
        mmap_ninja \
        pymicro-features \
        pyyaml \
        webrtcvad-wheels \
        ai-edge-litert \
        huggingface_hub

RUN git clone --filter=blob:none "${MWW_REPO}" /opt/microWakeWord \
    && cd /opt/microWakeWord \
    && git checkout --detach "${MWW_COMMIT}" \
    && pip install --no-cache-dir --no-deps -e . \
    && test "$(git rev-parse HEAD)" = "${MWW_COMMIT}"

WORKDIR /repo
ENTRYPOINT ["python", "-m", "wakeword"]
CMD ["--help"]
