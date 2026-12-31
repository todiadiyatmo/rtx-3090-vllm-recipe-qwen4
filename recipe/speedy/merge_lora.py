"""Merge the multilingual LoRA into the lm_head of a Qwen4 FP8 checkpoint, on CPU.

    merge_lora.py <checkpoint> <adapter_model.safetensors> <new directory>

Only the bytes of `lm_head.weight` change. Shards without it are hard links when
both directories are on one filesystem, copies otherwise.
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ADAPTER = "44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7"
NAME = "lm_head.weight"
CHUNK = 8 << 20


def require(ok, message):
    if not ok:
        raise SystemExit(f"error: {message}")


def place(source, target):
    if source.suffix == ".safetensors":
        try:
            os.link(source.resolve(), target)
            return
        except OSError:
            pass
    shutil.copyfile(source, target)


def merged_head(shard, adapter):
    prefix = "base_model.model.lm_head.lora_"
    with safe_open(adapter, "pt") as f:
        a, b = (f.get_tensor(f"{prefix}{x}.weight").float() for x in "AB")
    with safe_open(shard, "pt") as f:
        head = f.get_tensor(NAME)
    require(head.dtype == torch.bfloat16, f"{NAME} is {head.dtype}, expected BF16")
    require(head.shape == (b.shape[0], a.shape[1]), "the LoRA does not fit this lm_head")
    # The adapter's alpha equals its rank, so the scale is 1.
    merged = (head.float() + b @ a).to(torch.bfloat16).contiguous()
    require(bool(torch.isfinite(merged).all()), "the merged head is not finite")
    return merged.view(torch.uint8).numpy().tobytes()


def main():
    require(len(sys.argv) == 4, __doc__)
    base, adapter, dest = map(Path, sys.argv[1:])
    with adapter.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(digest == ADAPTER, "unexpected adapter file")
    require(not dest.exists(), f"{dest} exists, use a new directory")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    require(all((base / name).is_file() for name in shards), "incomplete checkpoint")
    changed = index["weight_map"][NAME]
    head = merged_head(base / changed, adapter)

    dest.mkdir(parents=True)
    for path in sorted(base.iterdir()):
        if path.is_file() and path.name != changed:
            place(path, dest / path.name)
    with (base / changed).open("rb") as source, (dest / changed).open("xb") as target:
        size = int.from_bytes(source.read(8), "little")
        start, end = json.loads(source.read(size))[NAME]["data_offsets"]
        require(end - start == len(head), "the merged head has another size")
        source.seek(0)
        left = 8 + size + start
        while left:
            block = source.read(min(CHUNK, left))
            target.write(block)
            left -= len(block)
        target.write(head)
        source.seek(end - start, os.SEEK_CUR)
        shutil.copyfileobj(source, target, CHUNK)
    require(
        (dest / changed).stat().st_size == (base / changed).stat().st_size,
        "the new shard has another size",
    )
    print(f"{changed}: {NAME} merged, the other {len(shards) - 1} shards are unchanged")


if __name__ == "__main__":
    main()
