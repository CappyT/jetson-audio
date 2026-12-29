FROM rust:1.101-slim-trixie AS build
# tinyasr has no tags or releases, so Renovate cannot track it: TINYASR_REF is a commit of its main
# branch, bumped by hand.
ARG TINYASR_REF=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
# The repository holds a model for every language group: fetch only the code and the models in use.
RUN set -ex \
 && apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/* \
 && git init -q /src/tinyasr && cd /src/tinyasr \
 && git remote add origin https://github.com/dkaraush/tinyasr.git \
 && git sparse-checkout set --no-cone /src/ /include/ /Cargo.toml /README.md /LICENSE \
      /models/en-es-it-pt.tzf.gz /models/silero_vad.onnx.gz /models/tinylid.bin.gz \
 && git fetch -q --depth 1 --filter=blob:none origin "${TINYASR_REF}" \
 && git checkout -q FETCH_HEAD \
 && mkdir /models \
 && for model in en-es-it-pt.tzf silero_vad.onnx tinylid.bin; do gunzip -c "models/${model}.gz" > "/models/${model}"; done
COPY server /src/server
# No target-cpu=native: tinyasr picks its SIMD kernels at run time, and the runner CPU is not an Orin.
RUN cd /src/server && cargo build --release --locked && install target/release/tinyasr-server /usr/local/bin/

FROM debian:trixie-slim
# ffmpeg decodes what clients send in other formats than 16 kHz mono WAV (OGG/Opus voice messages, m4a).
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY --from=build /models /models
COPY --from=build /usr/local/bin/tinyasr-server /usr/local/bin/tinyasr-server
ENV TINYASR_MODELS=/models
EXPOSE 8030 10300
CMD ["tinyasr-server"]
