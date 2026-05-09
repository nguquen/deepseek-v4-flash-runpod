#!/usr/bin/env bash
# DeepSeek-V4-Flash launcher.
#
# Subcommands:
#   serve      - run hardware preflight, optional auto-download, then exec
#                sglang.launch_server with the V4-Flash flag set.
#   download   - idempotently fetch the model into $MODEL_DIR/$MODEL_REPO
#                and exit. Useful for pre-populating a RunPod Network Volume
#                from a throwaway pod.
#
# Auto-tune sentinel pattern: knobs are only adjusted at runtime when their
# current value still matches the value baked into the Dockerfile. If the
# operator overrides via env, we leave the override untouched.

set -euo pipefail

log()  { echo "[entrypoint] $*"; }
fail() { echo "[entrypoint][error] $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Defaults (must match Dockerfile ENVs for sentinel comparison to work)
# ---------------------------------------------------------------------------
: "${MODEL_DIR:=/data/models}"
: "${LOG_DIR:=/data/logs}"
: "${MODEL_REPO:=deepseek-ai/DeepSeek-V4-Flash}"
: "${PORT:=30000}"
: "${CONTEXT_LENGTH:=16384}"
: "${KT_METHOD:=MXFP4}"
: "${KT_NUM_GPU_EXPERTS:=10}"
: "${KT_CPUINFER:=60}"
: "${KT_THREADPOOL_COUNT:=2}"
: "${KT_GPU_PREFILL_TOKEN_THRESHOLD:=4096}"
: "${MEM_FRACTION_STATIC:=0.85}"
: "${CHUNKED_PREFILL_SIZE:=2048}"
: "${MAX_PREFILL_TOKENS:=2048}"
: "${MAX_RUNNING_REQUESTS:=2}"
: "${ATTENTION_BACKEND:=flashinfer}"
: "${WATCHDOG_TIMEOUT:=1200}"
: "${MTP_ENABLED:=0}"
: "${MTP_NUM_STEPS:=3}"
: "${MTP_EAGLE_TOPK:=1}"
: "${MTP_NUM_DRAFT_TOKENS:=4}"
: "${MTP_MOE_BACKEND:=auto}"
: "${MODEL_DOWNLOAD:=0}"
: "${EXTRA_SGLANG_ARGS:=}"

mkdir -p "$LOG_DIR" "$MODEL_DIR"
export HF_HOME="${HF_HOME:-$MODEL_DIR/.hf_cache}"
export TMPDIR="${TMPDIR:-$MODEL_DIR/.tmp}"
mkdir -p "$HF_HOME" "$TMPDIR"

# Required by V4-Flash for the MXFP4 MoE kernels.
export FLASHINFER_CUDA_ARCH_LIST="${FLASHINFER_CUDA_ARCH_LIST:-12.0a}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0+PTX}"
export SGLANG_DSV4_MODE="${SGLANG_DSV4_MODE:-2604}"
export SGLANG_DSV4_2604_SUBMODE="${SGLANG_DSV4_2604_SUBMODE:-2604B}"

# ---------------------------------------------------------------------------
# Hardware preflight
# ---------------------------------------------------------------------------
preflight() {
	log "running hardware preflight"

	# CPU features.
	if [[ -r /proc/cpuinfo ]]; then
		local flags
		flags=$(awk '/^flags/ {print; exit}' /proc/cpuinfo || true)
		if [[ -z "$flags" ]]; then
			log "could not read /proc/cpuinfo flags; skipping CPU feature checks"
		else
			grep -qw avx512f      <<<"$flags" || fail "CPU lacks avx512f (need Skylake-X/Ice Lake/Cascade Lake/Zen4 or newer)"
			grep -qw avx512_vbmi  <<<"$flags" || fail "CPU lacks avx512_vbmi (Ice Lake+ Intel / Zen4+ AMD required for FP8 MoE)"
			log "CPU OK: avx512f + avx512_vbmi present"
		fi
	fi

	# RAM (target >=256GB; warn-only at 200GB; fail under 200GB).
	if [[ -r /proc/meminfo ]]; then
		local mem_kb mem_gb
		mem_kb=$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo)
		mem_gb=$(( mem_kb / 1024 / 1024 ))
		if   (( mem_gb < 200 )); then
			fail "system RAM ${mem_gb} GiB < 200 GiB minimum (256 GiB recommended for V4-Flash)"
		elif (( mem_gb < 250 )); then
			log "WARN: system RAM ${mem_gb} GiB is below the 256 GiB tutorial baseline; expect tight memory or OOMs"
		else
			log "RAM OK: ${mem_gb} GiB"
		fi
	fi

	# GPU compute capability.
	if command -v nvidia-smi >/dev/null 2>&1; then
		local cc
		cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 || true)
		if [[ -z "$cc" ]]; then
			log "WARN: nvidia-smi present but no GPU detected; SGLang will fail at startup"
		else
			case "$cc" in
				8.0|8.6)
					fail "GPU compute capability $cc (Ampere A100/A6000) is NOT supported by V4-Flash MXFP4 MoE"
					;;
				8.9|9.0|10.0|12.0)
					log "GPU OK: compute capability $cc"
					;;
				*)
					log "WARN: GPU compute capability $cc is untested with V4-Flash; proceeding anyway"
					;;
			esac
		fi
	else
		log "WARN: nvidia-smi missing; cannot validate GPU"
	fi
}

# ---------------------------------------------------------------------------
# Auto-tune (only modifies env when value still equals the baked default)
# ---------------------------------------------------------------------------
autotune() {
	local nproc_n nodes
	nproc_n=$(nproc 2>/dev/null || echo 0)
	if [[ "$KT_CPUINFER" == "60" && "$nproc_n" -gt 0 && "$nproc_n" -lt 64 ]]; then
		local target=$(( nproc_n - 4 ))
		(( target < 4 )) && target=4
		log "autotune: KT_CPUINFER 60 -> $target (host nproc=$nproc_n)"
		KT_CPUINFER="$target"
	fi

	if [[ "$KT_THREADPOOL_COUNT" == "2" ]] && command -v numactl >/dev/null 2>&1; then
		nodes=$(numactl -H 2>/dev/null | awk '/^available:/ {print $2; exit}' || echo "")
		if [[ -n "$nodes" && "$nodes" =~ ^[0-9]+$ && "$nodes" -ge 1 && "$nodes" -le 8 ]]; then
			if [[ "$nodes" != "2" ]]; then
				log "autotune: KT_THREADPOOL_COUNT 2 -> $nodes (NUMA nodes detected)"
				KT_THREADPOOL_COUNT="$nodes"
			fi
		fi
	fi
}

# ---------------------------------------------------------------------------
# Model download (idempotent)
# ---------------------------------------------------------------------------
model_local_path() {
	# Convert "deepseek-ai/DeepSeek-V4-Flash" -> "$MODEL_DIR/DeepSeek-V4-Flash".
	local repo="$1"
	echo "$MODEL_DIR/${repo##*/}"
}

download_model() {
	local repo="$1"
	local dest
	dest=$(model_local_path "$repo")
	mkdir -p "$dest"

	# Fast path: skip if config.json already present.
	if [[ -f "$dest/config.json" ]]; then
		log "model already present at $dest (skipping download)"
		return 0
	fi

	log "downloading $repo -> $dest"
	huggingface-cli download "$repo" \
		--local-dir "$dest" \
		--local-dir-use-symlinks False \
		--resume-download
	log "download complete"
}

# ---------------------------------------------------------------------------
# Build the SGLang command line
# ---------------------------------------------------------------------------
build_serve_argv() {
	local model_path="$1"

	SGLANG_ARGV=(
		python3 -m sglang.launch_server
		--host 0.0.0.0
		--port "$PORT"
		--model "$model_path"
		--kt-weight-path "$model_path"
		--kt-method "$KT_METHOD"
		--kt-num-gpu-experts "$KT_NUM_GPU_EXPERTS"
		--kt-cpuinfer "$KT_CPUINFER"
		--kt-threadpool-count "$KT_THREADPOOL_COUNT"
		--kt-gpu-prefill-token-threshold "$KT_GPU_PREFILL_TOKEN_THRESHOLD"
		--kt-enable-dynamic-expert-update
		--tensor-parallel-size 1
		--context-length "$CONTEXT_LENGTH"
		--attention-backend "$ATTENTION_BACKEND"
		--mem-fraction-static "$MEM_FRACTION_STATIC"
		--chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
		--max-prefill-tokens "$MAX_PREFILL_TOKENS"
		--max-running-requests "$MAX_RUNNING_REQUESTS"
		--watchdog-timeout "$WATCHDOG_TIMEOUT"
		--disable-shared-experts-fusion
		--trust-remote-code
		--cuda-graph-bs 1
		--cuda-graph-max-bs 1
		--disable-radix-cache
		--skip-server-warmup
	)

	if [[ "$MTP_ENABLED" == "1" ]]; then
		log "MTP enabled: EAGLE steps=$MTP_NUM_STEPS topk=$MTP_EAGLE_TOPK draft=$MTP_NUM_DRAFT_TOKENS backend=$MTP_MOE_BACKEND"
		SGLANG_ARGV+=(
			--speculative-algorithm EAGLE
			--speculative-num-steps "$MTP_NUM_STEPS"
			--speculative-eagle-topk "$MTP_EAGLE_TOPK"
			--speculative-num-draft-tokens "$MTP_NUM_DRAFT_TOKENS"
			--speculative-moe-runner-backend "$MTP_MOE_BACKEND"
		)
	fi

	if [[ -n "$EXTRA_SGLANG_ARGS" ]]; then
		# shellcheck disable=SC2206
		local extra=( $EXTRA_SGLANG_ARGS )
		SGLANG_ARGV+=( "${extra[@]}" )
	fi
}

# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------
cmd_download() {
	preflight || true
	download_model "$MODEL_REPO"
}

cmd_serve() {
	preflight
	autotune

	local model_path
	model_path=$(model_local_path "$MODEL_REPO")

	if [[ ! -f "$model_path/config.json" ]]; then
		if [[ "$MODEL_DOWNLOAD" == "1" ]]; then
			log "MODEL_DOWNLOAD=1 and weights missing; fetching now"
			download_model "$MODEL_REPO"
		else
			fail "model not found at $model_path; either set MODEL_DOWNLOAD=1 or pre-populate the volume via the 'download' subcommand"
		fi
	fi

	build_serve_argv "$model_path"

	log "launching: numactl --interleave=all ${SGLANG_ARGV[*]}"
	# exec so SGLang inherits PID 1 of this script and the supervisor can
	# signal it directly. Stdout/stderr land in `docker logs` / the RunPod
	# log viewer; mount $LOG_DIR if you want on-disk persistence.
	exec numactl --interleave=all "${SGLANG_ARGV[@]}"
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
SUBCMD="${1:-serve}"
shift || true

case "$SUBCMD" in
	serve)    cmd_serve "$@" ;;
	download) cmd_download "$@" ;;
	bash|sh)  exec "$SUBCMD" "$@" ;;
	*)        exec "$SUBCMD" "$@" ;;
esac
