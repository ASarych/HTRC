# Tree512 selector (research snapshot)

Optional decode-only module, not the default Qwen4 implementation. Source: ComfyNodes 9cd30481c39d998ef5467be4f61a6e00e702bce6.

Best-first tree of 64-cell leaves, seven distant leaves and 64 recent tokens for contexts over 512; bounded expansion with fallback. 512 selected IDs is not a bound on all subsequent KV reads. Exact parity refers to the reference selector, not globally optimal token top-k.

## Isolated tests (CUDA 13.2 / MSVC x64, SM120)
```sh
g++ -O2 -std=c++20 tests/tree_selector.cpp -o tree-selector
./tree-selector
nvcc -O3 -arch=sm_120 -std=c++20 -DHTRC_VALIDATE -DHTRC_BUDGET=8 tests/tree_selector_smoke.cu -o tree-selector-smoke.exe
nvcc -O3 -arch=sm_120 -std=c++20 -DHTRC_VALIDATE -DHTRC_BUDGET=8 tests/tree_selector_bench.cu -o tree-selector-bench.exe
```
Run CUDA executables on compatible hardware; repeat with -DHTRC_FP16_SUMMARY. See [recorded GPU results](RESULTS_RTX5070TI_20261208.md). Fresh execution: UNRUN.

## Optional host integration
Final DLL source is already in source/. From source/:
```sh
nvcc -shared -arch=sm_120 -std=c++20 -O2 -DHTRC_VALIDATE -DHTRC_BUDGET=8 -Xcompiler=/MD --cudart=shared far_attention.cu module.cu -o htrc-l64-tree512.dll
```
The optional host patch targets Strata 209be8e612f987e3f1ccb76f74e2dd16368106eb after archived overlays 01, 02, 03 (verify.cpp preimage 16c4fb344e94d7426dcc4cb229396428f8eb713b). Check with git apply --check; do not apply blindly over newer graph-QSA overlays. Requires resident FP16, single-position non-speculative decode. Windows full host integration and live model speed/quality UNRUN. Native QSA remains default.
