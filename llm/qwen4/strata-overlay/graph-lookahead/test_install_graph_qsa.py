import tempfile
from pathlib import Path
from install_graph_qsa import TARGETS, COPY_DIR, COPY_NAMES, copy_source, blob, prepare, install


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('invalid install was accepted')


with tempfile.TemporaryDirectory() as td:
    root = Path(td) / 'strata'
    here = Path(td) / 'overlay' / 'strata-overlay' / 'graph-lookahead'
    here.mkdir(parents=True)
    manifest = {'targets': {}, 'copies': {}}
    for name in TARGETS:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'before\n')
        manifest['targets'][name] = {'before': blob(b'before\n'), 'after': blob(b'after\n'),
                                     'edits': [['before', 'after']]}
    for name in COPY_NAMES:
        source = copy_source(here, name)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'header\n')
        manifest['copies'][name] = blob(b'header\n')
    writes = prepare(root, here, manifest)
    assert len(writes) == len(TARGETS) + len(COPY_NAMES)
    name = sorted(TARGETS)[0]
    path = root / name
    path.write_bytes(b'concurrent edit\n')
    reject(lambda: install(writes))
    reject(lambda: prepare(root, here, manifest))
    path.write_bytes(b'before\n')
    new = root / COPY_DIR / sorted(COPY_NAMES)[0]
    new.write_bytes(b'existing\n')
    reject(lambda: prepare(root, here, manifest))
    new.unlink()
    writes = prepare(root, here, manifest)
    install(writes)
    assert all((root / x).read_bytes() == b'after\n' for x in TARGETS)
    assert all((root / COPY_DIR / x).read_bytes() == b'header\n' for x in COPY_NAMES)
    reject(lambda: prepare(root, here, manifest))
print('PASS: installer fixture, stale preimage, existing file, readback and reinstall refusal')
