"""Build Speedy M2 on CPU from three pinned input directories."""

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

import gguf
import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import save_file

if not __debug__:
    raise RuntimeError("Validation requires assertions")
base, src, speedy, dest = map(Path, sys.argv[1:])
dest.mkdir(exist_ok=False)
t.set_num_threads(3)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schema(p, only=""):
    with p.open("rb") as f:
        j = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return {
        k: (v["dtype"], v["shape"])
        for k, v in j.items()
        if k.startswith(only) and k != "__metadata__"
    }


idx = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
expected = {
    k: v
    for n in {v for k, v in idx.items() if k.startswith("mtp.")}
    for k, v in schema(base / n, "mtp.").items()
}


def quant(x, block):
    x = x.float()
    h, w = x.shape
    y = x.view(h // 128, 128, w // 128, 128) if block else x
    dims = (1, 3) if block else (1,)
    s = y.abs().amax(dims, keepdim=True).clamp_min(1e-12) / 448
    q = (y / s).clamp(-448, 448).to(t.float8_e4m3fn)
    z = q.float() * s
    err = float(t.linalg.vector_norm(z - y) / t.linalg.vector_norm(y).clamp_min(1e-10))
    assert err < 0.05 and t.isfinite(s).all() and (s > 0).all(), err
    errors.append(err)
    if len(errors) <= 3:
        a = t.linspace(-1, 1, w)
        u = x @ a
        v = z.reshape(h, w) @ a
        e = float((u - v).norm() / u.norm())
        assert e < 0.1
        outputs.append(e)
    return q.view(h, w), s[:, 0, :, 0].contiguous() if block else s


def expert(i, name, x):
    k = f"mtp.layers.0.mlp.experts.{i}.{name}_proj.weight"
    out[k], out[k + "_scale_inv"] = quant(x, True)


def ref(k, base):
    with safe_open(base / idx[k], framework="pt") as f:
        w = f.get_tensor(k).float()
        if ".experts." in k:
            w *= (
                f.get_tensor(k + "_scale_inv")
                .repeat_interleave(128, 0)
                .repeat_interleave(128, 1)
            )
        return w


out, errors, outputs = {}, [], []
for line in Path(__file__).with_name("inputs.sha256").read_text().splitlines():
    digest, name = line.split()
    assert sha(speedy / name) == digest


def put(name, x):
    k = (
        "mtp."
        + ("layers.0." if name.startswith(("mlp", "attn", "self")) else "")
        + name
        + ".weight"
    )
    y = ref(k, base)
    x = x.reshape(y.shape).float()
    if "norm" in name:
        x = x - 1
    e = float((x - y).norm() / y.norm())
    assert e < 0.55, (name, e)
    out[k] = x.bfloat16().contiguous()


p = speedy / "dense.bin"
with p.open("rb") as f:
    for line in p.with_suffix(".txt").read_text().splitlines():
        name, ty, h, w, o, n = line.split()
        if name.startswith(("token_embd", "output.")):
            continue
        f.seek(int(o))
        b = bytearray(f.read(int(n)))
        if ty == "q8_0":
            x = t.from_numpy(
                gguf.dequantize(
                    np.frombuffer(b, dtype=np.uint8).reshape(int(h), -1),
                    gguf.GGMLQuantizationType.Q8_0,
                )
            )
        else:
            x = t.frombuffer(b, dtype={"bf16": t.bfloat16, "f32": t.float32}[ty])
        put(name.removesuffix(".weight"), x)
for k in idx:
    if k.startswith("mtp.") and ".indexer." in k:
        out[k] = ref(k, base).bfloat16()
with p.with_name("experts.bin").open("rb") as f:
    for i in range(256):
        raw = np.frombuffer(f.read(3342336), dtype=np.uint8).reshape(-1, 2176)
        for n, x in zip(
            ["gate", "up", "down"],
            t.from_numpy(gguf.dequantize(raw, gguf.GGMLQuantizationType.Q8_0)).chunk(3),
        ):
            y = ref(f"mtp.layers.0.mlp.experts.{i}.{n}_proj.weight", base)
            x = x.reshape(y.shape)
            assert (x - y).norm() < 0.09 * y.norm()
            expert(i, n, x)
head = dest / "model-mtp-fp8.safetensors"
assert all(t.isfinite(v.float()).all() for v in out.values())
save_file(out, head, metadata={"format": "pt"})
assert schema(head) == expected and len(expected) == 1565


def header(p):
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        a = json.loads(f.read(n))
        a.pop("__metadata__", None)
        return n + 8, a


def copybody(p, q):
    offset, a = header(p)
    b = {}
    size = 0
    for k, entry in sorted(a.items(), key=lambda r: r[1]["data_offsets"]):
        if k.startswith("mtp."):
            continue
        i, j = entry["data_offsets"]
        b[k] = {**entry, "data_offsets": [size, size + j - i]}
        size += j - i
    h = json.dumps(b, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    if not q.exists():
        with q.open("xb") as g, p.open("rb") as f:
            g.write(struct.pack("<Q", len(h)) + h)
            for k in b:
                i, j = a[k]["data_offsets"]
                f.seek(offset + i)
                g.write(f.read(j - i))
    assert header(q)[1] == b and q.stat().st_size == 8 + len(h) + size
    with p.open("rb") as f, q.open("rb") as g:
        g.seek(8 + len(h))
        for k in b:
            i, j = a[k]["data_offsets"]
            f.seek(offset + i)
            assert f.read(j - i) == g.read(j - i)


name = "model.safetensors.index.json"
old = json.loads((src / name).read_text())
wm = old["weight_map"]
for n in {v for k, v in wm.items() if k.startswith("mtp.")}:
    copybody(src / n, dest / n)
for file in src.iterdir():
    if file.is_file() and file.name != name and not (dest / file.name).exists():
        shutil.copyfile(file, dest / file.name)
q = dest
new = {}
size = 0
for p in q.glob("*.safetensors"):
    i, a = header(p)
    size += p.stat().st_size - i
    assert not new.keys() & a.keys()
    new.update(dict.fromkeys(a, p.name))
assert new == {k: head.name if k.startswith("mtp.") else v for k, v in wm.items()}
index = {
    **old,
    "weight_map": new,
    "metadata": {**old.get("metadata", {}), "total_size": size},
}
assert len(new) == 64361
reference = Path(__file__).with_name("checkpoint.sha256")
order = json.loads(Path(__file__).with_name("order.json").read_text())
index["weight_map"] = {k: new[k] for n in order for k in header(q / n)[1]}
assert index["weight_map"] == new
(q / name).write_text(json.dumps(index, indent=1))
for line in reference.read_text().splitlines():
    digest, filename = line.split()
    assert sha(q / filename) == digest, filename
print("Verified", len(new), "tensors")
