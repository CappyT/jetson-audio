# base image tags are not orderable by renovate, bump this line by hand
FROM dustynv/pytorch:2.7-r36.4.0-cu128-24.04
# renovate: datasource=github-releases depName=NVIDIA/NeMo-Speech.cpp versioning=semver
ARG NEMO_SPEECH_REF=v0.4.0
# The linux-aarch64-cuda12 archive bundles the SBSA (server Arm) builds of cudart and cuBLAS
# 12.8, and cublasCreate fails with them on Orin. The base has the Tegra builds of the same
# CUDA 12.8 plus cuda-compat, so the bundled copies go: the archive's RPATH would load them first.
RUN set -ex \
 && archive="nemo-speech-${NEMO_SPEECH_REF#v}-linux-aarch64-cuda12.tar.gz" \
 && cd /tmp \
 && curl -fsSLO "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/${NEMO_SPEECH_REF}/${archive}" \
 && curl -fsSLO "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/${NEMO_SPEECH_REF}/${archive}.sha256" \
 && sha256sum -c "${archive}.sha256" \
 && mkdir -p /opt/nemo-speech \
 && tar -xzf "${archive}" -C /opt/nemo-speech --strip-components=1 \
 && rm -f "${archive}" "${archive}.sha256" \
 && rm -f /opt/nemo-speech/lib/libcudart.so.12 /opt/nemo-speech/lib/libcublas.so.12 /opt/nemo-speech/lib/libcublasLt.so.12
# curl is in the base: the server downloads indexed models with it.
ENV PATH=/opt/nemo-speech/bin:${PATH} \
    NEMO_SPEECH_MODEL_DIR=/models
VOLUME /models
EXPOSE 8090
ENTRYPOINT ["nemo-speech"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8090", "--no-ui", "--asr-model", "nemotron-3.5", "--diar-model", "nemotron-diar"]
