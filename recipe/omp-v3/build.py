"""Merge the omp-v3 LoRA into Qwen4-35B-A3B-FP8 and attach its matched MTP head as FP8.

Usage: python3 build.py BASE LORA_DIR MTP_FILE DEST

BASE      complete Qwen/Qwen4-35B-A3B-FP8 snapshot (revision aeea6b31)
LORA_DIR  wolfiesch/Qwen4-35B-A3B-omp-v3-lora (adapter_config.json, adapter_model.safetensors)
MTP_FILE  mtp-v3t-mask.safetensors from wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF
DEST      new directory; untouched shards are hard links to BASE when on the same filesystem
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

if not __debug__:
    raise RuntimeError("Validation requires assertions")
base, lora_dir, mtp_file, dest = map(Path, sys.argv[1:])
dest.mkdir(exist_ok=False)
torch.set_num_threads(3)

INPUTS = {
    lora_dir / "adapter_model.safetensors": "e90db3faf59d24b3ec7c3433565d5aa57d094ef824d2ad34aafeed8246cf66f4",
    mtp_file: "eb4dd8cf0438ac257c6485fd66459107c9dc449bd5461ab2d966f894f5985f84",
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for p, want in INPUTS.items():
    got = sha(p)
    assert got == want, f"{p}: sha256 {got} != {want}"

wm = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
cfg = json.loads((lora_dir / "adapter_config.json").read_text())
scale = float(cfg["lora_alpha"]) / float(cfg["r"])

pairs = {}
with safe_open(lora_dir / "adapter_model.safetensors", "pt", device="cpu") as lf:
    for k in lf.keys():
        for side in ("A", "B"):
            suffix = f".lora_{side}.weight"
            if k.endswith(suffix):
                pairs.setdefault(k[len("base_model.model."):-len(suffix)] + ".weight", {})[side] = k
                break
        else:
            raise AssertionError(f"unexpected LoRA key {k}")
assert len(pairs) == 250, len(pairs)
for k, p in pairs.items():
    assert set(p) == {"A", "B"} and k in wm, k
    assert k + "_scale_inv" not in wm, f"{k} is quantized in BASE"


def quant_block128(w):
    o, i = w.shape
    w = w.float()
    po, pi = (-o) % 128, (-i) % 128
    if po or pi:
        w = torch.nn.functional.pad(w, (0, pi, 0, po))
    b = w.view((o + po) // 128, 128, (i + pi) // 128, 128)
    s = (b.abs().amax(dim=(1, 3)).clamp_min(1e-12) / 448.0).float()
    q = (b / s[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(o + po, i + pi)[:o, :i].contiguous(), s


mtp = {}
with safe_open(mtp_file, "pt", device="cpu") as mf:
    for k in sorted(mf.keys()):
        t = mf.get_tensor(k)
        if k == "mtp.layers.0.mlp.experts.down_proj":
            assert t.shape[0] == 256
            for e in range(256):
                q, s = quant_block128(t[e])
                mtp[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"] = q
                mtp[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight_scale_inv"] = s
        elif k == "mtp.layers.0.mlp.experts.gate_up_proj":
            assert t.shape[0] == 256
            half = t.shape[1] // 2
            for e in range(256):
                for name, part in (("gate_proj", t[e, :half]), ("up_proj", t[e, half:])):
                    q, s = quant_block128(part)
                    mtp[f"mtp.layers.0.mlp.experts.{e}.{name}.weight"] = q
                    mtp[f"mtp.layers.0.mlp.experts.{e}.{name}.weight_scale_inv"] = s
        else:
            mtp[k] = t.contiguous()
want_mtp = {k for k in wm if k.startswith("mtp.")}
assert set(mtp) == want_mtp, (set(mtp) ^ want_mtp)
assert len(mtp) == 1565, len(mtp)

touched = sorted({wm[k] for k in pairs} | {wm[k] for k in want_mtp})
shards = sorted(set(wm.values()))
for s in shards:
    if s not in touched:
        try:
            os.link(base / s, dest / s)
        except OSError:
            shutil.copy2(base / s, dest / s)

merged = replaced = 0
with safe_open(lora_dir / "adapter_model.safetensors", "pt", device="cpu") as lf:
    for s in touched:
        out = {}
        with safe_open(base / s, "pt", device="cpu") as bf:
            for k in bf.keys():
                orig = bf.get_tensor(k)
                if k in pairs:
                    a = lf.get_tensor(pairs[k]["A"]).float()
                    b = lf.get_tensor(pairs[k]["B"]).float()
                    delta = scale * (b @ a)
                    assert delta.shape == orig.shape, k
                    out[k] = (orig.float() + delta).to(orig.dtype).contiguous()
                    assert torch.isfinite(out[k]).all(), k
                    merged += 1
                elif k in mtp:
                    assert mtp[k].shape == orig.shape and mtp[k].dtype == orig.dtype, k
                    out[k] = mtp[k]
                    replaced += 1
                else:
                    out[k] = orig
        save_file(out, dest / s, metadata={"format": "pt"})
        print(f"wrote {s} ({len(out)} tensors)", flush=True)
assert merged == 250 and replaced == 1565, (merged, replaced)

for p in base.iterdir():
    if p.name.endswith(".safetensors") or p.name.startswith("."):
        continue
    if p.is_dir():
        shutil.copytree(p, dest / p.name)
    else:
        shutil.copy2(p, dest / p.name)
print(f"done: {merged} LoRA merges, {replaced} MTP tensors, {len(touched)} rewritten / {len(shards)} shards", flush=True)
