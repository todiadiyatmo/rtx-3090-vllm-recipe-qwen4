# Pair a Qwen4 FP8 backbone with an MTP head

Use only the pinned [four snapshots](../Readme.md#recipe). Work from the repository root. Set `DATA` to an absolute directory outside the repository and `BACKBONE` to a complete, clean snapshot. Use Python 3.10+ for `graft.py`. Allow another ~60 GB for each new copy. Do not edit source shards or reuse a partial output.

## Original Qwen 1207 (K3)

Qwen, Swift and Cyber already contain the 1207 head. Set `MODEL_DIR` (base file) or `CYBER_DIR` (cyber overlay) to the original snapshot. For ThinkingCap, fetch the reference index and three mixed shards and replace the older head first:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c --include 'model.safetensors.index.json' 'model-0003[123]-*.safetensors' --local-dir "$DATA/ref"
hf download bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8 --revision df738b745ac0af65476a4fa50a1e19d474e7710a --local-dir "$DATA/think"
python3 recipe/speedy/graft.py "$DATA/think" "$DATA/ref" "$DATA/think-1207"
export MODEL_DIR="$DATA/think-1207"
```

Run [K3 setup](setup-and-run.md) with this `MODEL_DIR`. The donor must be the pinned official Qwen snapshot; schema compatibility alone does not identify a revision.

## Speedy M2 (K4)

Follow the [pinned CPU conversion](../recipe/speedy/README.md#inputs-and-cpu-build) once. This yields a ready-to-use ThinkingCap K4 directory and a standalone `model-mtp-fp8.safetensors` inside it. For Qwen, Swift or Cyber, reuse that exact head with the desired original snapshot:

```bash
python3 recipe/speedy/graft.py "$BACKBONE" "$DATA/out/M2/model-mtp-fp8.safetensors" "$DATA/selected-k4"
export SPEEDY_DIR="$DATA/selected-k4"
```

Run [K4 setup](../recipe/speedy/README.md#run-and-verify). The helper checks the converted head SHA-256, all 1,565 tensor names, types and shapes and reads back each copied range. It preserves the backbone's shard layout, so the ThinkingCap-only checksum manifest does not apply to other outputs. Omit the destination to check schema without writing weights. Verify generation, tool calls, vision, cache reuse and accepted positions on the target deployment before use.
