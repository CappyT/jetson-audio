# base image tags are not orderable by renovate, bump this line by hand
FROM dustynv/pytorch:2.7-r36.4.0-cu128-24.04
# llama.cpp tags several builds a day, so Renovate does not track it: bump it by hand.
ARG LLAMA_CPP_REF=b13594
ARG MODEL_REVISION=a02f48bb4f057028298c21fa033da2b30d7742d5
ARG MODEL_SHA256=22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48
# llama.cpp releases have no CUDA build for arm64. sm_87 is Orin, the only target.
# The runner has no GPU, and its CPU has features that Orin lacks: GGML_NATIVE stays off.
RUN set -ex \
 && apt-get update && apt-get install -y --no-install-recommends git cmake ninja-build && rm -rf /var/lib/apt/lists/* \
 && git clone -q --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp \
 && cmake -S /tmp/llama.cpp -B /tmp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF \
 && cmake --build /tmp/build --target llama-server -j "$(nproc)" \
 && install /tmp/build/bin/llama-server /usr/local/bin/llama-server \
 && rm -rf /tmp/llama.cpp /tmp/build \
 && mkdir -p /models \
 && curl -fsSL -o /models/qwen3-reranker-0.6b-q8_0.gguf "https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/${MODEL_REVISION}/qwen3-reranker-0.6b-q8_0.gguf" \
 && echo "${MODEL_SHA256}  /models/qwen3-reranker-0.6b-q8_0.gguf" | sha256sum -c - \
 && ldd /usr/local/bin/llama-server
# A query and its document must fit in one physical batch (LLAMA_ARG_UBATCH).
ENV LLAMA_ARG_MODEL=/models/qwen3-reranker-0.6b-q8_0.gguf LLAMA_ARG_RERANKING=1 LLAMA_ARG_N_GPU_LAYERS=99 \
    LLAMA_ARG_HOST=0.0.0.0 LLAMA_ARG_PORT=8011 \
    LLAMA_ARG_CTX_SIZE=32768 LLAMA_ARG_N_PARALLEL=16 LLAMA_ARG_KV_UNIFIED=1 LLAMA_ARG_BATCH=2048 LLAMA_ARG_UBATCH=2048
EXPOSE 8011
ENTRYPOINT []
CMD ["sh", "-c", ": \"${LLAMA_API_KEY:?set LLAMA_API_KEY}\"; exec llama-server"]
