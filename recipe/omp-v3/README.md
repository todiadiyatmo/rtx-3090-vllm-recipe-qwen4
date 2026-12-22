# omp-v3 LoRA + matched MTP head, three speculative tokens

This profile merges the [omp-v3 LoRA](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) into the official FP8 checkpoint and replaces the MTP head with the [matched head trained for it](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF), quantized to the checkpoint's own FP8 block-128 layout. It runs as the [omp-v3-mtp overlay](../qwen4-35b-a3b-fp8-tp4-omp-v3-mtp.yml) on the base file: KV FP8 with an 8 GB per-GPU pin, 8,192 tokens per scheduler step, up to 6 sequences, MTP K3, the same five [overlay files](../overlay/README.md) as the other profiles.

All 250 LoRA targets are unquantized BF16 tensors in the FP8 checkpoint, so the merge is exact (`W + (alpha/r) · B·A`, rounded once to BF16). No FP8 weight is touched by the LoRA. Only 7 of 33 shards are rewritten (~14.7 GB); the other 26 are hard links to the base snapshot when both directories are on the same filesystem, otherwise copies.

## Inputs and CPU build

Work from the repository root with clean directories outside Git. Check the upstream licenses (both omp-v3 repositories are Apache-2.0) before use.

```bash
export DATA=/absolute/path/to/workspace
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c --local-dir "$DATA/qwen"
hf download wolfiesch/Qwen4-35B-A3B-omp-v3-lora adapter_config.json adapter_model.safetensors --revision 06c6afa80e7f9954ed7d77d15aad0127a3293833 --local-dir "$DATA/lora"
hf download wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF mtp-v3t-mask.safetensors --revision 00ae303eb2ee33ef5d8cefe163ba13e22a83e609 --local-dir "$DATA/mtp"
IMAGE=vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0@sha256:4e7e3f07a5375eec055616e994157291656b5f87bbd008ad6d7c248901db4086
docker run --rm --network none --cpus 3 --memory 24g --user "$(id -u):$(id -g)" \
  -v "$DATA:/data" -v "$PWD/recipe/omp-v3:/work:ro" \
  --entrypoint python3 "$IMAGE" -B /work/build.py /data/qwen /data/lora /data/mtp/mtp-v3t-mask.safetensors /data/omp-v3
export OMP_V3_DIR="$DATA/omp-v3"
(cd "$OMP_V3_DIR" && sha256sum -c "$OLDPWD/recipe/omp-v3/checkpoint.sha256")
(cd recipe/overlay && sha256sum -c SHA256SUMS)
```

`$DATA` is mounted as one directory so the untouched shards can be hard links. `build.py` checks the SHA-256 of the adapter and the MTP file, requires 250 LoRA pairs whose targets exist unquantized in the base index, quantizes the fused MTP expert tensors per expert to E4M3 with 128×128 FP32 scales, and requires the 1,565 resulting `mtp.*` names, shapes and dtypes to equal the base index. `checkpoint.sha256` lists the seven rewritten shards plus the index and config; the build on the reference rig reproduced them byte for byte. A failed check means stop; use a fresh output directory for a retry.

## Run and verify

Prepare `.env` as in [setup](../../docs/setup-and-run.md) with `OMP_V3_DIR` pointing at the build output and a fresh `VLLM_API_KEY`. Leave `VLLM_IMAGE` unset. These commands assume Bash and idle GPUs.

```bash
mkdir -p cache/{huggingface,torch_compile-qwen4,triton,torch_kernels}
dc=(docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml -f recipe/qwen4-35b-a3b-fp8-tp4-omp-v3-mtp.yml)
"${dc[@]}" config -q
"${dc[@]}" up -d vllm
"${dc[@]}" exec -T vllm sh -c 'cd /usr/local/lib/python3.14/dist-packages && sha256sum -c -' < recipe/overlay/SHA256SUMS
set -a; . ./.env; set +a
curl -fsS "http://127.0.0.1:${HOST_PORT:-8000}/health"
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" "http://127.0.0.1:${HOST_PORT:-8000}/v1/models"
```

Boot to healthy took about 3 minutes with warm caches. Check the log for `GPU KV cache size: 1,194,634 tokens` (3.16× the 378,528-token limit), `GDN spec decode kernel: cuda`, `Using FlashInfer GDN prefill kernel` and no OOM or traceback lines. Then verify generation, tool calls and prefix-cache hits as in [setup](../../docs/setup-and-run.md#setup-and-run).

## Why K3 and not K4

On this checkpoint the fourth draft position was accepted 10–22% of the time in the benchmark below, while every verification step pays for it. K3 kept a slightly larger KV pool (1,194,634 vs 1,184,213 tokens) and was faster in five of six cells; see [Readme](../../Readme.md#omp-v3-k3-throughput).
