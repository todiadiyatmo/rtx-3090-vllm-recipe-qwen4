# ThinkingCap FP8 + Speedy M2, four speculative tokens

This checkpoint serves seven profiles: `speedy-offload` (recommended), `speedy-offload-kvfp8`, `speedy-hisparse`, `speedy-hisparse-kvfp8`, `speedy`, `dflash-offload` and `dflash`. The two DFlash profiles use a [separate drafter](../../Readme.md#dflash-and-kv-offload) instead of the M2 head. Keep the original K3 model directory and Compose file for rollback. Use the same four-GPU prerequisites as [setup](../../docs/setup-and-run.md). The image is pinned to `vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0@sha256:4e7e3f07a5375eec055616e994157291656b5f87bbd008ad6d7c248901db4086`. On that base, use the **finished files** in [overlay](../overlay/README.md), Apache-2.0, in place of reapplying moving PR heads. First the packed QSA/GDN port, then the literal closing-tag parser fix, then the CRLF helpers merged into it, then the tool-reference renderer, then the state cache fix for KV offload with MTP. [SHA256SUMS](../overlay/SHA256SUMS) pins the six files. All are mounted read-only. For other backbones see [head selection](../../docs/heads.md).

## Inputs and CPU build

From the repository root, obtain the following pinned inputs with `hf download` (check upstream licenses, storage and remote Python before use). Use clean directories outside Git. Allow ~60 GB for the output in addition to the inputs. The base reference only needs the index and shards 31–33. The complete ThinkingCap snapshot supplies the tokenizer, native encoding and backbone. The M2 conversion does not implement Speedy's vocabulary shortlist.

```bash
export DATA=/absolute/path/to/workspace
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c --include 'model.safetensors.index.json' 'model-0003[123]-*.safetensors' --local-dir "$DATA/ref"
hf download bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8 --revision df738b745ac0af65476a4fa50a1e19d474e7710a --local-dir "$DATA/think"
hf download DevDock-AI/Qwen4-35B-A3B-Speedy-MTP dense.bin dense.txt experts.bin --revision e4644e45e53b3e46ffdef4ad7208e65a9d20b808 --local-dir "$DATA/speedy"
mkdir -p "$DATA/out"
IMAGE=vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0@sha256:4e7e3f07a5375eec055616e994157291656b5f87bbd008ad6d7c248901db4086
docker run --rm --network none --cpus 3 --memory 16g --user "$(id -u):$(id -g)" \
  -v "$DATA:/inputs:ro" -v "$DATA/out:/out" -v "$PWD/recipe/speedy:/work:ro" \
  --entrypoint python3 "$IMAGE" -B /work/build.py /inputs/ref /inputs/think /inputs/speedy /out/M2
export SPEEDY_DIR="$DATA/out/M2"
(cd "$SPEEDY_DIR" && sha256sum -c "$OLDPWD/recipe/speedy/checkpoint.sha256")
(cd recipe/overlay && sha256sum -c SHA256SUMS)
```

`build.py` checks all three source blobs, dequantizes Q8_0, restores the reference indexer, adjusts norm offsets and requantizes 768 expert matrices to E4M3 with 128×128 FP32 scales. It checks 1,565 MTP tensors, strips old MTP from mixed shards 6–7, compares retained bytes, then rebuilds the 64,361-entry index and payload size. `order.json` preserves the reference shard order for reproducible index bytes. Expected head: 912,328,056 bytes, SHA256 `833bbbf9051a66121aa3755f8010432a3932f3467d9bbdad166e054f7dad9f6b`. A failed check means stop; use a fresh output directory for a retry.

## Multilingual LoRA

Optional, and part of the recommended setup. The [LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (Apache-2.0) changes only the `lm_head` and keeps stray Chinese characters out of answers in other languages. `merge_lora.py` writes a second checkpoint next to the first. It rewrites one shard of 9.1 GB, the others are hard links.

```bash
hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA peft/adapter_model.safetensors --revision 7aa8b663942e660f6b672b4584799778d4dac50c --local-dir "$DATA/lora"
docker run --rm --network none --cpus 3 --memory 24g --user "$(id -u):$(id -g)" \
  -v "$DATA:/data" -v "$PWD/recipe/speedy:/work:ro" \
  --entrypoint python3 "$IMAGE" -B /work/merge_lora.py /data/out/M2 /data/lora/peft/adapter_model.safetensors /data/out/M2-multilingual
export SPEEDY_DIR="$DATA/out/M2-multilingual"
echo "43c22caef51e12ffb6689593f03baa0266e8a0741afb93e1d36a5cd3bad51fee  $SPEEDY_DIR/model-00006-of-00007.safetensors" | sha256sum -c
```

The script checks the adapter's SHA-256 and that it fits the `lm_head`. The checksum above is for the ThinkingCap build of this guide. The other files keep the checksums in `checkpoint.sha256`.

## Run and verify

Prepare `.env` as in setup, with `SPEEDY_DIR` pointing at the K4 directory and a fresh `VLLM_API_KEY` also exported in your shell. Leave `VLLM_IMAGE` unset. Use idle GPUs. These commands assume Bash.

```bash
mkdir -p cache/{huggingface,torch_compile-qwen4,triton,torch_kernels}
dc=(docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-offload.yml)   # or -speedy-offload-kvfp8.yml, or -speedy.yml without offload
"${dc[@]}" config -q
"${dc[@]}" up -d vllm
"${dc[@]}" exec -T vllm sh -c 'cd /usr/local/lib/python3.14/dist-packages && sha256sum -c -' < recipe/overlay/SHA256SUMS
curl -fsS "http://127.0.0.1:${HOST_PORT:-8000}/health"
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" "http://127.0.0.1:${HOST_PORT:-8000}/v1/models"
```

Check context 378528, TP4, EP, six sequences, **8 GB KV per GPU**, 8192 batched tokens, native Qwen4 parsing (no Jinja), and four accepted positions in `/metrics` after generation. Confirm streaming, tool arguments, vision and real prefix reuse before routing traffic. To switch heads, drain, run `"${dc[@]}" down`, and start the base file alone (Qwen 1207 `MODEL_DIR`) per setup.
