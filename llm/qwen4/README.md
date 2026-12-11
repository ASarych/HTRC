# Qwen4 streaming HTRC V2 / QSA+

The curated operator snapshot targets Qwen4-35B-A3B-UD-Q4_K_M and native QSA layers in Strata. See [live results](../results/QWEN4.md) before enabling. Native QSA is faster in the recorded 8K–32K fast profile.

## Layout

- streaming-module-v2/: L64 forest, tiered readers, V2 ABI, capacity and graph tests.
- strata-overlay/: integration patches, base host headers and native graph/QSA+ stage.
- kv-leaf-stream/: shared page-DMA helpers plus [four-format streaming fixture](kv-leaf-stream/RESULTS_RTX5070TI_20261208.md).
- tree512/: [parallel hierarchical selector](tree512/README.md) and optional older host integration.
- hot-kernel-v1/l64/: compatibility source for the existing V1 host interface (not another benchmark variant).

## Build

Use Windows x64 MSVC developer shell with CUDA 13.2, target SM120. From streaming-module-v2:

```sh
nvcc -O3 -arch=sm_120 -std=c++17 -shared -Xcompiler=/MD forest.cu module.cu -o htrc-stream-l64-v2.dll
```

## Host integration

Use a dedicated idle compatible Strata checkout. The overlay manifest pins upstream commit `209be8e612f987e3f1ccb76f74e2dd16368106eb` and requires exact preimages. Preserve LF line endings (Windows autocrlf can invalidate blob checks).

1. Copy the overlay engine/ files into Strata at corresponding paths.
2. Apply 01-strata-integrated.patch, 02-strata-hot-host.patch and 03-strata-runtime-context.patch in order, following the upstream hot-host build procedure. Supply hot-kernel-v1/l64/htrc_hot_v1.h on the host include path.
3. Run the manifest installer from strata-overlay/graph-lookahead/:

```sh
python install_graph_qsa.py check --root PATH_TO_STRATA
python install_graph_qsa.py install --root PATH_TO_STRATA
```

4. Build Strata with STRATA_HTRC_PREFILL=ON. Rebuild all affected ABI consumers, including verify.cpp, generate.cpp, kv_stream.cu, prefill.cpp and modular_prefill.cu; stale object layouts can crash. Use the host's active-v2.txt DLL selector for the V2 module.
5. Keep native QSA as default. Opt into qsa_plus, htrc_stream_exact, htrc_stream or htrc_plus per request with compatible serial decode and cache geometry; see the recorded profiles in the report.

The installer refuses mismatched preimages; do not force application. Full external host checkout, tokenizer and model weights are not included. This is a source snapshot, not a standalone executable or newly reproduced build. The one-million-cell representation bound is not a measured model context.

## Tests

CPU example from streaming-module-v2:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic test_stream_pages.cpp -o test_stream_pages
./test_stream_pages
```

Additional capacity, ABI, graph, transport and installer fixtures are retained. Run the graph registry fixture against the manifest-applied attention_modules.hpp, not the base overlay header. CUDA compilation and GPU execution are needed for GPU fixtures. Live INT8 was measured; other KV formats have fixture coverage, not live-model parity.
