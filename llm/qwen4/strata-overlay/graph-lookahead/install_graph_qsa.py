"""Apply the opt-in graph QSA+ overlay after the exact Strata 01..03 overlays.
Run only in a dedicated idle checkout. No build, launch or model operations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


TARGETS = {
    'engine/include/strata/core/verify.hpp',
    'engine/src/core/verify.cpp',
    'engine/src/program/generate.cpp',
    'engine/cmake/strata_gpu_engine.cmake',
    'engine/src/kernels/cuda/kv_stream.cu',
    'engine/src/kernels/cuda/htrc/attention_modules.hpp',
}
COPY_DIR = 'engine/src/kernels/cuda/htrc'
SHARED_NAMES = {'page_dma_batch.hpp', 'page_dma_submit.cuh'}
V2_NAMES = {'htrc_hot_v2.h', 'stream_pages_v2.hpp', 'stream_v2_contract.hpp', 'graph_leaf_stage.cuh', 'stream_v2_host.hpp', 'stream_v2_host.inc'}
COPY_NAMES = {
    'graph_qsa_options.hpp', 'graph_qsa_policy.hpp', 'graph_qsa_prefetch.hpp',
    'graph_qsa_prefetch.inc', 'graph_qsa_owner.inc',
    'graph_dma_plan.hpp', 'graph_dma_transport.cuh',
} | SHARED_NAMES | V2_NAMES


def copy_source(here, name):
    # Both standalone and graph stages use one canonical source; never copy
    # a second maintained implementation into this repository directory.
    if name in V2_NAMES:
        return here.parent.parent / 'streaming-module-v2' / name
    return here.parent.parent / 'kv-leaf-stream' / name if name in SHARED_NAMES else here / name


def blob(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def prepare(root, here, manifest):
    if set(manifest['targets']) != TARGETS or set(manifest['copies']) != COPY_NAMES:
        raise ValueError('unexpected manifest file set')
    writes = []
    for name, spec in manifest['targets'].items():
        path = root / name
        raw = path.read_bytes()
        if blob(raw) != spec['before']:
            raise ValueError('preimage mismatch: ' + name)
        text = raw.decode('utf-8')
        for before, after in spec['edits']:
            if not before or text.count(before) != 1:
                raise ValueError('non-unique source anchor: ' + name)
            text = text.replace(before, after, 1)
        new = text.encode('utf-8')
        if blob(new) != spec['after']:
            raise ValueError('postimage mismatch: ' + name)
        writes.append((path, raw, new))
    for name, want in manifest['copies'].items():
        source = copy_source(here, name).read_bytes()
        if blob(source) != want:
            raise ValueError('overlay source mismatch: ' + name)
        path = root / COPY_DIR / name
        if path.exists():
            raise ValueError('refuse existing overlay file: ' + str(path))
        if not path.parent.is_dir():
            raise ValueError('existing overlay include directory required')
        writes.append((path, None, source))
    return writes


def atomic_replace(path, data):
    fd, name = tempfile.mkstemp(prefix='.graph-qsa-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def install(writes):
    # Preflight all paths again. Requires exclusive checkout ownership; this
    # is not a cross-file transaction against concurrent external writers.
    for path, old, _ in writes:
        if (path.read_bytes() if path.exists() else None) != old:
            raise ValueError('source moved after check: ' + str(path))
    done = []
    try:
        for path, old, new in writes:
            if old is None:
                with path.open('xb') as f:
                    done.append((path, old))
                    f.write(new)
            else:
                atomic_replace(path, new)
                done.append((path, old))
        for path, _, new in writes:
            if path.read_bytes() != new:
                raise ValueError('installed readback mismatch: ' + str(path))
    except Exception:
        for path, old in reversed(done):
            if old is None:
                path.unlink()
            else:
                atomic_replace(path, old)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('check', 'install'))
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'graph_qsa_integration.json').read_text(encoding='utf-8'))
    writes = prepare(a.root.resolve(), here, manifest)
    print('PASS exact preimages, unique edits, postimages and new source files')
    if a.mode == 'install':
        install(writes)
        print('PASS installed readback; compile/runtime still unverified')


if __name__ == '__main__':
    main()
