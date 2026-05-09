# deepseek-v4-flash-runpod

Production-ish container for serving **DeepSeek-V4-Flash** on
[RunPod Serverless](https://docs.runpod.io/serverless/overview) using the
[Load Balancer endpoint](https://docs.runpod.io/serverless/load-balancing/overview)
type, powered by SGLang + KT-Kernel CPU/GPU heterogeneous MoE inference.

Based on the upstream
[DeepSeek-V4-Flash tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepSeek-V4-Flash.md)
from `kvcache-ai/ktransformers`.

## What this is

```
                          RunPod LB
                              |
                              v
                    +-------------------+
              :8000 |       Caddy       |  /ping  ->  /v1/models on :30000
                    |  (readiness shim) |  4xx/5xx -> 204 (LB queues)
                    +-------------------+
                              |
                              v
                  +------------------------+
            :30000 |   sglang.launch_server |  -- KT-Kernel MoE --+
                  |   (DeepSeek-V4-Flash)   |                     |
                  +------------------------+                     v
                              |                            +------------+
                              v                            |  256+ GiB  |
                       1x RTX 5090 / H100                  |  CPU RAM   |
                       (~10 experts on GPU)                |  (most     |
                                                           |   experts) |
                                                           +------------+
```

The Caddy sidecar exists because RunPod's Load Balancer probes `/ping` and
will route real traffic to a worker the moment it gets a 200. Cold start
for V4-Flash is **4-5 minutes** (weights + CUDA-graph capture). Caddy
rewrites `/ping` to SGLang's `/v1/models` (only registered after the
engine is fully ready) and converts errors to 204 so the LB queues
requests instead of bouncing them.

## Hardware required

> **Read this carefully.** V4-Flash has hard CPU and GPU requirements. A
> mismatched host will fail at startup or silently produce garbage.

- **GPU** (compute capability):
  - 1x RTX 5090 (SM_120, 32 GB) - primary tested config
  - H100 / H200 (SM_90)
  - B100 / B200 (SM_100)
  - 4090 / L20 / L40 (SM_89)
  - **A100 / A6000 (SM_80/86) NOT supported** by the MXFP4 MoE path
- **CPU**: AVX512 + VBMI required (Ice Lake+ Intel, Zen 4+ AMD).
  Sapphire Rapids' AMX is not used here (RunPod doesn't ship SPR yet).
- **System RAM**: **256 GiB minimum**. The container will fail preflight
  under 200 GiB and warn between 200-250 GiB. Most routed experts live
  in CPU memory.
- **Storage**: ~340 GiB for the model weights.

| Compute cap | GPU              | Status            |
| ----------- | ---------------- | ----------------- |
| 8.0         | A100             | **Not supported** |
| 8.6         | A6000            | **Not supported** |
| 8.9         | 4090 / L20 / L40 | Supported         |
| 9.0         | H100 / H200      | Supported         |
| 10.0        | B100 / B200      | Supported         |
| 12.0        | 5090             | Primary target    |

## Repository layout

```
.
|- Dockerfile               # CUDA 12.8 + sglang-kt + flashinfer 0.6.9 + Caddy
|- Caddyfile                # /ping shim and reverse proxy on :8000
|- runpod-entrypoint.sh     # supervises Caddy + docker-entrypoint.sh
|- docker-entrypoint.sh     # preflight, autotune, download, serve subcommands
|- docker-compose.yml       # local dev convenience
|- .env.example             # every knob documented
+- README.md                # you are here
```

## Local development

You need a host that satisfies the hardware requirements above (or you
will hit the preflight failure described in the `entrypoint` table below).

```sh
cp .env.example .env
# edit .env if you want to override anything

# pre-populate weights (one-time, ~340 GiB)
docker compose run --rm dsv4-flash download

# run the server
docker compose up
```

Then test:

```sh
curl http://127.0.0.1:8000/ping     # 204 during cold start, 200 once ready
curl http://127.0.0.1:30000/v1/models
curl -X POST http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello, ", "sampling_params": {"max_new_tokens": 32}}'
```

## RunPod deployment (Serverless Load Balancer)

The recommended flow is **Network Volume + Serverless LB**. It avoids
re-downloading 340 GiB of weights on every cold start.

### 1. Build & push the image

Wire this repo to a Docker registry (RunPod, GHCR, Docker Hub).
Each push to `main` should rebuild the image.

A typical RunPod-side hook:

- Connect the GitHub repo in **RunPod -> Templates -> New** with
  "Build from GitHub" enabled.
- Or push to GHCR yourself and reference `ghcr.io/<you>/deepseek-v4-flash-runpod:latest`
  in the template.

### 2. Create a Network Volume

- Region: pick one that has 5090 (or H100/B200) availability.
  Volumes are region-pinned.
- Size: **400 GiB minimum** (340 GiB weights + caches + slack).

### 3. Pre-populate weights via a throwaway pod

Spin up a one-shot **GPU Pod** (cheapest GPU is fine - this step is
network-bound) attached to the Network Volume from step 2:

- Container image: your built image
- Volume mount: `/data`
- Command override: `download`
- Env: `HF_TOKEN=...` if needed

It will download `deepseek-ai/DeepSeek-V4-Flash` to
`/data/models/DeepSeek-V4-Flash` and exit. Tear the pod down.

### 4. Create the Serverless Load Balancer endpoint

- **Endpoint type**: Serverless **Load Balancer** (not Queue)
- **Container image**: same image
- **Container port**: `8000`
- **Network Volume**: attach the volume from step 2 to `/data`
- **GPU filter**: 5090, or H100, or 4090 (use the table above)
- **Min RAM**: 256 GiB
- **Min vCPU**: 32
- **Storage**: container disk can be small (~20 GiB); the model lives on the NV
- **Min/Max workers**: per your traffic
- **Idle timeout**: long (cold start is 4-5 min, you do not want flaps)

The LB will probe `GET /ping` on port 8000. While SGLang is loading,
Caddy returns `204` and the LB queues incoming requests.

### 5. Test it

```sh
curl https://<endpoint-id>-8000.proxy.runpod.net/ping
curl https://<endpoint-id>-8000.proxy.runpod.net/v1/models
```

## Environment variables

All of the variables below have defaults baked into the Dockerfile.
Set any of them via the RunPod env editor or `.env` to override.

| Var                              | Default                         | Notes                                                              |
| -------------------------------- | ------------------------------- | ------------------------------------------------------------------ |
| `MODEL_REPO`                     | `deepseek-ai/DeepSeek-V4-Flash` | HF repo to download                                                |
| `MODEL_DIR`                      | `/data/models`                  | Where weights live (mount your NV here)                            |
| `MODEL_DOWNLOAD`                 | `0`                             | If `1`, `serve` auto-downloads when weights are missing            |
| `LOG_DIR`                        | `/data/logs`                    | SGLang + Caddy logs                                                |
| `PORT`                           | `30000`                         | SGLang OpenAI app port                                             |
| `PUBLIC_PORT`                    | `8000`                          | Caddy / LB port                                                    |
| `CONTEXT_LENGTH`                 | `16384`                         | 32K is feasible on 80GB+ GPUs                                      |
| `KT_METHOD`                      | `MXFP4`                         | Only mode shipped here                                             |
| `KT_NUM_GPU_EXPERTS`             | `10`                            | Raise on 80GB+ GPUs                                                |
| `KT_CPUINFER`                    | `60`                            | Auto-tuned to `nproc-4` if left at default and host has < 64 vCPUs |
| `KT_THREADPOOL_COUNT`            | `2`                             | Auto-tuned to NUMA node count if left at default                   |
| `KT_GPU_PREFILL_TOKEN_THRESHOLD` | `4096`                          |                                                                    |
| `MEM_FRACTION_STATIC`            | `0.85`                          | GPU memory budget                                                  |
| `CHUNKED_PREFILL_SIZE`           | `2048`                          |                                                                    |
| `MAX_PREFILL_TOKENS`             | `2048`                          |                                                                    |
| `MAX_RUNNING_REQUESTS`           | `2`                             | Single-card concurrency ceiling                                    |
| `ATTENTION_BACKEND`              | `flashinfer`                    |                                                                    |
| `WATCHDOG_TIMEOUT`               | `1200`                          | seconds                                                            |
| `MTP_ENABLED`                    | `0`                             | Set `1` to enable EAGLE speculative decoding (see caveats below)   |
| `MTP_NUM_STEPS`                  | `3`                             |                                                                    |
| `MTP_EAGLE_TOPK`                 | `1`                             |                                                                    |
| `MTP_NUM_DRAFT_TOKENS`           | `4`                             |                                                                    |
| `MTP_MOE_BACKEND`                | `auto`                          |                                                                    |
| `EXTRA_SGLANG_ARGS`              | (empty)                         | Appended verbatim to `sglang.launch_server`                        |
| `HF_TOKEN`                       | (unset)                         | Only needed if the model becomes gated or you hit rate limits      |
| `HF_HUB_ENABLE_HF_TRANSFER`      | `1`                             | Turbo HF downloads                                                 |

### Required env (already set by the Dockerfile, do not change unless you know why)

- `FLASHINFER_CUDA_ARCH_LIST=12.0a`
- `TORCH_CUDA_ARCH_LIST=12.0+PTX`
- `SGLANG_DSV4_MODE=2604`
- `SGLANG_DSV4_2604_SUBMODE=2604B`

## Preflight failures

`docker-entrypoint.sh` runs preflight checks before launching SGLang.

| Symptom                                            | Cause                                            |
| -------------------------------------------------- | ------------------------------------------------ |
| `CPU lacks avx512f`                                | Pre-Skylake-X / pre-Zen4 host                    |
| `CPU lacks avx512_vbmi`                            | Pre-Ice Lake / pre-Zen4; FP8 MoE will not work   |
| `system RAM <NN> GiB < 200 GiB minimum`            | Wrong pod tier - need 256 GiB                    |
| `GPU compute capability 8.0/8.6 ... NOT supported` | A100 / A6000 - move to 5090 / H100 / 4090 / B200 |

## MTP (EAGLE) caveats

The upstream tutorial validates MTP only on **8x 5090** with `--tp 8` and
reports ~1.2x decode throughput. On a single 5090 the gain is unverified
and the extra draft model competes for VRAM. It is therefore **off by
default**. Flip `MTP_ENABLED=1` to try it.

## Cost reality check

RunPod 5090 Secure Cloud is roughly **$0.69-1.10 / GPU-hour** at the
time of writing, but the 256 GiB RAM + 32 vCPU floor often lands you
in a higher-spec node and the actual billed rate is closer to the
upper end of that band. Verify in the RunPod console before flipping
on a long-running endpoint.

## Known risks / open items

- **5090 + 256 GiB** pod availability varies by region. Verify before
  committing the Network Volume to a region.
- `tilelang==0.1.8` is a manual pin. If PyPI yanks it or 0.2.x lands
  with breaking changes the image will need a rebuild.
- We override sglang-kt's `flashinfer==0.6.3` pin with `0.6.9` because
  V4-Flash imports symbols added in 0.6.9. If a future sglang-kt
  upgrade reverts those imports we will need to re-evaluate the override.
- Caddy's `/ping` probe assumes SGLang's `/v1/models` registration is
  late (vLLM-parity). If a future SGLang release registers it earlier
  the LB may route traffic to a half-loaded engine. Mitigation: switch
  the rewrite target in `Caddyfile` to a path that is verifiably late
  (e.g. a HEAD on the model name).

## License

MIT - see [LICENSE](./LICENSE).

Upstream `kvcache-ai/ktransformers` and the SGLang fork it bundles are
covered by their own licenses; the wheels are pulled into the image
unmodified.
