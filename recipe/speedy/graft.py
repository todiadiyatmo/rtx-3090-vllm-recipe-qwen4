"""Replace only mtp.* in a pinned Qwen4 FP8 snapshot, using Python 3.10+."""
import argparse
import hashlib
import json
import shutil
import struct
from functools import lru_cache
from pathlib import Path

INDEX = 'model.safetensors.index.json'
SPEEDY = '833bbbf9051a66121aa3755f8010432a3932f3467d9bbdad166e054f7dad9f6b'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(None)
def header(path):
    with path.open('rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        require(0 < size < 100_000_000, path)
        data = json.loads(f.read(size))
    data.pop('__metadata__', None)
    return 8 + size, data


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def graft(src, donor, dest):
    index = json.loads((src / INDEX).read_text())
    wm = index['weight_map']
    if donor.is_file():
        require(digest(donor) == SPEEDY, 'unexpected Speedy head')
        head = dict.fromkeys(header(donor)[1], donor)
    else:
        ref = json.loads((donor / INDEX).read_text())['weight_map']
        head = {k: donor / n for k, n in ref.items() if k.startswith('mtp.')}
    require(len(wm) == 64361 and len(head) == 1565 and
            head.keys() == {k for k in wm if k.startswith('mtp.')}, 'incompatible index')
    for path in head.values():
        require(path.parent == (donor.parent if donor.is_file() else donor), 'invalid donor path')
    shards = set(wm.values())
    require(shards == {p.name for p in src.glob('*.safetensors')}, 'use a clean snapshot')
    require(dest is None or (not dest.exists() and src.resolve() not in dest.resolve().parents),
            'output must be new and outside the input snapshot')
    if dest:
        dest.mkdir()
    total = 0
    for name in sorted(shards):
        path = src / name
        start, tensors = header(path)
        require(tensors.keys() == {k for k, n in wm.items() if n == name}, name)
        total += path.stat().st_size - start
        if not tensors.keys() & head.keys():
            if dest:
                shutil.copyfile(path, dest / name)
            continue
        if dest:
            shutil.copyfile(path, dest / name)
        for k in tensors.keys() & head.keys():
            offset, entries = header(head[k])
            old, new = tensors[k], entries[k]
            i, j = old['data_offsets']
            a, b = new['data_offsets']
            require(old['dtype'] == new['dtype'] and old['shape'] == new['shape'] and
                    j-i == b-a and 0 <= i < j <= path.stat().st_size-start and
                    0 <= a < b <= head[k].stat().st_size-offset, k)
            if dest:
                with head[k].open('rb') as f, (dest / name).open('r+b') as g:
                    f.seek(offset + a)
                    data = f.read(b-a)
                    require(len(data) == b-a, k)
                    g.seek(start + i)
                    g.write(data)
                    g.seek(start + i)
                    require(g.read(j-i) == data, k)
    if dest:
        for path in src.iterdir():
            if path.is_file() and path.name not in shards | {INDEX}:
                shutil.copyfile(path, dest / path.name)
        index.setdefault('metadata', {})['total_size'] = total
        (dest / INDEX).write_text(json.dumps(index, indent=1))
    print('Built' if dest else 'Compatible schema:', src.name, '1565 MTP tensors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path, help='complete unmodified FP8 backbone')
    parser.add_argument('donor', type=Path, help='Qwen 1207 reference directory or Speedy M2 head file')
    parser.add_argument('dest', type=Path, nargs='?', help='new output directory; omit for schema check only')
    args = parser.parse_args()
    graft(args.src, args.donor, args.dest)
