# jetson-audio

OpenAI-compatible speech containers, plus the Hindsight decision model and reranker, for NVIDIA Jetson (JetPack 6.x, L4T r36.4, CUDA 12.x, GPU sm_87), built on top of the `dustynv/*` prebuilt images from jetson-containers so that the CUDA builds of ctranslate2, onnxruntime and torch are reused instead of compiled.

| Image | Upstream | Port | Purpose |
|---|---|---|---|
| `ghcr.io/cappyt/jetson-speaches` | [speaches-ai/speaches](https://github.com/speaches-ai/speaches) | 8000 | STT (`/v1/audio/transcriptions`, faster-whisper on GPU), speaker diarization (`/v1/audio/diarization`, pyannote community-1 on ONNX) and TTS (`/v1/audio/speech`, Kokoro ONNX) |
| `ghcr.io/cappyt/jetson-kokoro` | [remsky/Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) | 8880 | TTS (`/v1/audio/speech`, Kokoro v1.0 on GPU via PyTorch, native opus) |
| `ghcr.io/cappyt/jetson-nemo-speech` | [NVIDIA/NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) | 8090 | STT with speaker labels in one request (`/v1/audio/transcriptions` with `diarization=true`, Nemotron 3.5 ASR + Nemotron 3 Diarization on GPU via ggml) |
| `ghcr.io/cappyt/jetson-hs-decide` | [hindsight-ai/hs-decide-1-flash](https://huggingface.co/hindsight-ai/hs-decide-1-flash) | 8010 | Hindsight decision model (`/v1/systemone`, Transformers with flash-linear-attention kernels) |
| `ghcr.io/cappyt/jetson-reranker` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 8011 | Reranker for Hindsight recall (`/v1/rerank`, Cohere format, Qwen3-Reranker 0.6B Q8 on GPU via ggml) |
| `ghcr.io/cappyt/jetson-assist-gateway` | none, `assist-gateway/gateway.py` | 8020 | Gateway for Home Assistant Assist in Italian and English: `/v1/chat/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions` (CPU only) |

Why not the upstream images: their `linux/arm64` variants ship CPU-only `ctranslate2` / `onnxruntime` wheels and PyTorch SBSA wheels without sm_87 kernels, so they run without the GPU on Jetson. NeMo-Speech.cpp publishes no image, and the cudart and cuBLAS in its `linux-aarch64-cuda12` release archive are SBSA builds that fail on Orin: `nemo-speech/` unpacks the archive on a dustynv CUDA 12.8 base and drops those libraries.

## Build

Each directory has a `Dockerfile` with an `*_REF` build arg pinning the upstream git tag. Images are built natively on `ubuntu-26.04-arm` runners (no GPU needed to build; GPU correctness is verified on the device).

```bash
docker build --network host -t jetson-speaches speaches/
docker build --network host -t jetson-kokoro kokoro/
docker build --network host -t jetson-hs-decide hs-decide/
docker build --network host -t jetson-nemo-speech nemo-speech/
docker build --network host -t jetson-reranker reranker/
docker build --network host -t jetson-assist-gateway assist-gateway/
```

`--network host` works around the Docker bridge DNS on the Jetson host.

CI builds an image only when its own directory changes (a change to the workflow, a tag push or a manual run rebuilds all of them). Pull requests build without pushing, so an update that no longer compiles fails before it reaches `main`.

### Tags

| Tag | Meaning |
|---|---|
| `latest` | last build from `main` |
| `v0.8.0`, `v0.9.0-rc.3`, … | the upstream `*_REF` that build was made from; moves if the image is rebuilt against the same upstream tag |
| `sha-<commit>` | immutable, one per commit of this repo |

## Updates

Renovate opens the pull requests, driven by `renovate.json`:

- **Upstream refs** — the `# renovate:` annotation above each `ARG *_REF=` line tracks GitHub releases of the upstream project. These PRs are merged by hand, since a new upstream tag can break the image at runtime on the device. Speaches is deliberately pinned to a release candidate ahead of the latest stable, so unstable versions stay eligible for it.
- **hs-decide** — `HS_DECIDE_REF` is a Hugging Face commit of the model repo, which Renovate cannot track: bump it by hand.
- **reranker** — `LLAMA_CPP_REF` is a llama.cpp build tag. Upstream tags several a day, so it is not tracked: bump it by hand.
- **Workflow actions** — grouped into one PR and automerged for patch/minor after a three-day soak; majors are manual.
- **`dustynv/*` base images** — *not* tracked. Their L4T tag scheme (`fastapi-r36.4.0-cu128-24.04`) is not orderable, so Renovate cannot tell which tag is newer; bump the `FROM` lines by hand when jetson-containers publishes a new JetPack/CUDA build.

## Run

```bash
docker run -d --runtime nvidia -p 8000:8000 -v speaches-hf:/data/models/huggingface ghcr.io/cappyt/jetson-speaches:latest
docker run -d --runtime nvidia -p 8880:8880 ghcr.io/cappyt/jetson-kokoro:latest
docker run -d --runtime nvidia -p 8010:8010 -e HS_DECIDE_API_KEY=... -v hs-decide-triton:/cache/triton ghcr.io/cappyt/jetson-hs-decide:latest
docker run -d --runtime nvidia -p 8090:8090 -v nemo-speech-models:/models ghcr.io/cappyt/jetson-nemo-speech:latest
docker run -d --runtime nvidia -p 8011:8011 -e LLAMA_API_KEY=... ghcr.io/cappyt/jetson-reranker:latest
```

Model cache for speaches lives in `/data/models/huggingface`; download models with `POST /v1/models/<model_id>` (e.g. `deepdml/faster-whisper-large-v3-turbo-ct2`, `speaches-ai/Kokoro-82M-v1.0-ONNX`).

The reranker model is in the image. The server options are the `LLAMA_ARG_*` variables of the Dockerfile.

The hs-decide model is in the image. Triton autotunes the fla kernels once per input size bucket (10-50 s on the first request of that size): keep `/cache/triton` on a volume so restarts reuse the results.

nemo-speech downloads its models (Nemotron 3.5 ASR and Nemotron 3 Diarization, q8_0, 0.8 GB) into `/models` on the first start. It takes WAV uploads only (PCM16 or float32, 8-96 kHz): convert other formats first, e.g. `ffmpeg -i in.mp3 -ac 1 -ar 16000 in.wav`. A transcript with a speaker on every word:

```bash
curl http://<jetson>:8090/v1/audio/transcriptions -F file=@meeting.wav \
  -F language=it -F response_format=verbose_json -F diarization=true
```

## Assist gateway

Home Assistant uses the gateway through its LiteLLM integration (model `assist`) and through [wyoming_openai](https://github.com/roryeckel/wyoming_openai), which sends STT and TTS to it.

- **Chat**: calls the primary LLM with reasoning off, which the LiteLLM integration cannot set. Other models back it up, because hosted models have slow spells. A second model starts when the primary fails or takes more than 1.2 s, and the fallback LLM after 4 s: the first good answer wins. When device commands succeed, it answers "Fatto." or "Done." itself and saves the second LLM call.
- **Speech**: picks the Italian or the English voice from the text, because Home Assistant gives one voice to each pipeline.
- **Transcriptions**: uses nemo-speech with Parakeet TDT v3, and asks Whisper when it returns no text or a non-Latin script. Nemotron 3.5 is not usable here: on real far-field recordings it returned no text for most English commands.

Every request needs `Authorization: Bearer $GATEWAY_API_KEY`, except `/healthz`.

| Variable | Value |
|---|---|
| `GATEWAY_API_KEY` | key that the clients send |
| `PRIMARY_URL`, `PRIMARY_API_KEY`, `PRIMARY_MODEL` | OpenAI-compatible LLM that accepts `reasoning_effort: none` |
| `HEDGE_MODEL` | second model on the same provider |
| `FALLBACK_URL`, `FALLBACK_API_KEY`, `FALLBACK_MODEL` | OpenAI-compatible LLM |
| `KOKORO_URL`, `VOICE_IT`, `VOICE_EN` | Kokoro base URL (`http://kokoro:8880/v1`) and voices |
| `STT_URL`, `STT_MODEL` | nemo-speech base URL and model |
| `STT_FALLBACK_URL`, `STT_FALLBACK_MODEL` | speaches base URL and Whisper model |

The tests run in the image build.
