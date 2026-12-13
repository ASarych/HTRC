# Bonsai Live / elastic KV (experimental)

Engine base: [PrismML-Eng/llama.cpp at cefef7c9d1415814ef2d00ca721ee1b8a6984d55](https://github.com/PrismML-Eng/llama.cpp/commit/cefef7c9d1415814ef2d00ca721ee1b8a6984d55), MIT. The patch contains the combined local HTRC, elastic KV, prompt-mask, YaRN and live-server changes. It is a standalone overlay against this exact upstream base, not an incremental patch against another HTRC package.

On a separate pinned checkout, use LF and run:

    git -c core.autocrlf=false apply --check /path/to/upstream.patch
    git -c core.autocrlf=false apply /path/to/upstream.patch
    cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_SERVER=ON
    cmake --build build --config Release --target llama-server

Use a compatible MTP GGUF already on disk. Bind the server to 127.0.0.1 only and set a strong, session-local BONSAI_LIVE_KEY in the environment. Never publish that key, put it in a shared launcher or expose this prototype server externally. GET /bonsai/settings reports settings; authenticated-by-key POST applies them between requests. Incompatible changes can clear or recompute the saved prefix. The minimal smoke test test-bonsai-live.py expects a running local server on port 18097, configured with eligible MTP, adaptive draft 0..8, initial Q4/Q4 KV and the same local key. It sends only synthetic counting/arithmetic requests; do not run it on an active unrelated session.

The local application of the prototype was tested on real Bonsai 2.5 27B: logical window 1,048,576 -> 262,144 -> 524,288 -> 1,048,576 in one process with one logged model load, cache clear/recompute on small requests, Chained Drafts, and a two-branch final synthesis. Bonsai's prototype runs those branches sequentially, unlike the Strata batch design. An earlier RAM-offload smoke test found both controls in inputs of 10,435 and 10,835 tokens; decode was measured for only six output tokens per prompt. This does not validate full 1M usage, long-context quality or sustained decode. The consolidated overlay was verified to apply and reproduce the 28 local edited/added source files (normalized LF); a fresh full CUDA build of this published overlay was not run.

No binary, weights, benchmark books or articles, conversation data, or credentials are included.
