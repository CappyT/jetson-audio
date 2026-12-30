# jetson-audio

OpenAI-compatible speech containers, plus the Hindsight decision model and reranker, for NVIDIA Jetson (JetPack 6.x, L4T r36.4, CUDA 12.x, GPU sm_87), built on top of the `dustynv/*` prebuilt images from jetson-containers so that the CUDA builds of ctranslate2, onnxruntime and torch are reused instead of compiled.

| Image | Upstream | Port | Purpose |
|---|---|---|---|
| `ghcr.io/cappyt/jetson-speaches` | [speaches-ai/speaches](https://github.com/speaches-ai/speaches) | 8000 | STT (`/v1/audio/transcriptions`, faster-whisper on GPU), speaker diarization (`/v1/audio/diarization`, pyannote community-1 on ONNX) and TTS (`/v1/audio/speech`, Kokoro ONNX) |
| `ghcr.io/cappyt/jetson-kokoro` | [remsky/Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) | 8880 | TTS (`/v1/audio/speech`, Kokoro v1.0 on GPU via PyTorch, native opus) |
| `ghcr.io/cappyt/jetson-nemo-speech` | [NVIDIA/NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) | 8090 | STT with speaker labels in one request (`/v1/audio/transcriptions` with `diarization=true`, Nemotron 3.5 ASR + Nemotron 3 Diarization on GPU via ggml) |
| `ghcr.io/cappyt/jetson-hs-decide` | [hindsight-ai/hs-decide-1-flash](https://huggingface.co/hindsight-ai/hs-decide-1-flash) | 8010 | Hindsight decision model (`/v1/systemone`, Transformers with flash-linear-attention kernels) |
| `ghcr.io/cappyt/jetson-reranker` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 8011 | Reranker for Hindsight recall (`/v1/rerank`, Cohere format, Qwen3-Reranker 0.6B Q8 on GPU via ggml) |
| `ghcr.io/cappyt/jetson-assist-gateway` | none, `assist-gateway/gateway.py` | 8020, 8021 | Chat gateway for Home Assistant Assist in Italian and English (`/v1/chat/completions`), and `car.py` for voice commands in the car (CPU only) |
| `ghcr.io/cappyt/jetson-tinyasr` | [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) | 8030, 10300 | The speech entry point of the Jetson: STT (`/v1/audio/transcriptions`, any format; tinyasr INT4 on CPU for commands, nemo-speech for long audio), TTS (`/v1/audio/speech`, passed to Kokoro) and Wyoming STT + TTS for Home Assistant (TTS through Kokoro) |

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
docker build --network host -t jetson-tinyasr tinyasr/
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
- **tinyasr** — `TINYASR_REF` is a commit of the upstream main branch, which has no tags or releases: bump it by hand. The server in `tinyasr/server/` is code of this repository.
- **Workflow actions** — grouped into one PR and automerged for patch/minor after a three-day soak; majors are manual.
- **`dustynv/*` base images** — *not* tracked. Their L4T tag scheme (`fastapi-r36.4.0-cu128-24.04`) is not orderable, so Renovate cannot tell which tag is newer; bump the `FROM` lines by hand when jetson-containers publishes a new JetPack/CUDA build.

## Run

```bash
docker run -d --runtime nvidia -p 8000:8000 -v speaches-hf:/data/models/huggingface ghcr.io/cappyt/jetson-speaches:latest
docker run -d --runtime nvidia -p 8880:8880 ghcr.io/cappyt/jetson-kokoro:latest
docker run -d --runtime nvidia -p 8010:8010 -e HS_DECIDE_API_KEY=... -v hs-decide-triton:/cache/triton ghcr.io/cappyt/jetson-hs-decide:latest
docker run -d --runtime nvidia -p 8090:8090 -v nemo-speech-models:/models ghcr.io/cappyt/jetson-nemo-speech:latest
docker run -d --runtime nvidia -p 8011:8011 -e LLAMA_API_KEY=... ghcr.io/cappyt/jetson-reranker:latest
docker run -d -p 8030:8030 -p 10300:10300 -e STT_LONG_URL=http://<jetson>:8090/v1/audio/transcriptions \
  -e KOKORO_URL=http://<jetson>:8880/v1 ghcr.io/cappyt/jetson-tinyasr:latest
```

Model cache for speaches lives in `/data/models/huggingface`; download models with `POST /v1/models/<model_id>` (e.g. `deepdml/faster-whisper-large-v3-turbo-ct2`, `speaches-ai/Kokoro-82M-v1.0-ONNX`).

The reranker model is in the image. The server options are the `LLAMA_ARG_*` variables of the Dockerfile.

The hs-decide model is in the image. Triton autotunes the fla kernels once per input size bucket (10-50 s on the first request of that size): keep `/cache/triton` on a volume so restarts reuse the results.

nemo-speech downloads its models (Nemotron 3.5 ASR and Nemotron 3 Diarization, q8_0, 0.8 GB) into `/models` on the first start. It takes WAV uploads only (PCM16 or float32, 8-96 kHz): convert other formats first, e.g. `ffmpeg -i in.mp3 -ac 1 -ar 16000 in.wav`. A transcript with a speaker on every word:

```bash
curl http://<jetson>:8090/v1/audio/transcriptions -F file=@meeting.wav \
  -F language=it -F response_format=verbose_json -F diarization=true
```

### tinyasr

`tinyasr/server` is one OpenAI-compatible STT endpoint for every client, plus a Wyoming server for Home Assistant. It decodes any format with ffmpeg. Audio up to `STT_SHORT_MAX_SECONDS` (default 4) goes to tinyasr on the CPU (~50 ms for a command on the Orin). Longer audio goes as WAV to nemo-speech (`STT_LONG_URL`). When nemo-speech fails or answers in a non-Latin script, tinyasr answers.

The speaker's language is unknown, so the router ignores the `language` field. tinyasr in Italian hears nothing in English speech: an empty text gets a second pass in English. The other order fails: tinyasr in English writes English words for Italian speech, and tinylid takes many short Italian commands for English.

On 48 short Italian commands tinyasr gets 45 right, clean and with noise, and 20 of 20 English commands. Parakeet gets 39 and 41: it switches language on short clips. On long Italian speech (FLEURS) Parakeet has 2.5% WER and tinyasr 5.0%.

| Variable | Default | Meaning |
|---|---|---|
| `TINYASR_LANGUAGES` | `it,en` | the language of the first pass, then the languages that tinylid picks from for a second pass when the first hears nothing |
| `TINYASR_THREADS` | `4` | CPU threads per request |
| `STT_LONG_URL`, `STT_LONG_MODEL` | none, Parakeet | the nemo-speech endpoint for long audio |
| `STT_SHORT_MAX_SECONDS` | `4` | the longest audio that goes to tinyasr, over HTTP and Wyoming |
| `KOKORO_URL` | none | Kokoro base URL (`.../v1`); without it Wyoming has no TTS |
| `VOICE_IT`, `VOICE_EN` | `im_nicola`, `am_michael` | the Kokoro voice for each language of the answer |

The `prompt` field biases tinyasr towards its rare words. nemo-speech does not get it: Parakeet has no word boosting, and the Nemotron 3.5 GGUF has no tokenizer for it (and 5.6% WER on FLEURS). Wyoming TTS streams: each sentence goes to Kokoro as soon as it is complete, and its voice follows the language of the sentence.

## Assist gateway

Home Assistant uses the gateway through its LiteLLM integration (model `assist`). Speech goes to the tinyasr router (Wyoming), not to the gateway.

- **Chat**: calls the primary LLM with reasoning off, which the LiteLLM integration cannot set. Hosted models have slow spells, so the fallback LLM starts when the primary fails or takes more than 1.2 s, and the first good answer wins. When device commands succeed, it answers "Fatto." or "Done." itself and saves the second LLM call.
- **Car**: `car.py` runs the same image on port 8021 for Gearslip. Its `/v1/audio/transcriptions` sends the audio to the tinyasr router with the car commands as a prompt, and its chat adds the rules for Gearslip commands.

The gateways check no key: the LAN is trusted. From the internet they are reachable only through the public gateway of the kube cluster (`voice.cappyt.sh`), which checks the API key.

| Variable | Value |
|---|---|
| `PRIMARY_URL`, `PRIMARY_API_KEY`, `PRIMARY_MODEL` | OpenAI-compatible LLM that accepts `reasoning_effort: none` |
| `FALLBACK_URL`, `FALLBACK_API_KEY`, `FALLBACK_MODEL` | OpenAI-compatible LLM |
| `STT_URL`, `STT_MODEL` | car only: the tinyasr router base URL (`http://tinyasr:8030/v1`) and any model name |

The tests run in the image build.
