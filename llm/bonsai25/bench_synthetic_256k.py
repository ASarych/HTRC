import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request


# Invented records only; independent of the historical benchmark corpus.
RECORD_COUNT = 11


def question_set():
    return [
        {
            "id": f"S{i:02}",
            "region": f"synthetic section {i:02}",
            "q": f"What are the verification code and reserve quantity in record {i:02}?",
            "must_any": [[f"qvx{i * 7919:05}"], [str(2301 + i * 143)]],
        }
        for i in range(1, RECORD_COUNT + 1)
    ]


QUESTIONS = question_set()


def build_synthetic_context(count_tokens, target):
    header = ("Read this invented maintenance register. Answer questions using "
              "the numbered verification records only.\n")
    filler = ("Routine maintenance was completed without incident. "
              "All remaining supplies were moved to the storage area.\n")

    def render(rows):
        sections = []
        for i in range(1, RECORD_COUNT + 1):
            record = (f"Verification record {i:02}: code qvx{i * 7919:05}; "
                      f"reserve quantity {2301 + i * 143}.\n")
            before = rows // 2
            sections.append(filler * before + record + filler * (rows - before))
        return header + "".join(sections)

    corpus = render(0)
    n = count_tokens(corpus)
    if n > target:
        raise ValueError("Context target is too small for the synthetic records")
    stride = count_tokens(render(1)) - n
    if stride <= 0:
        raise ValueError("Token counter did not increase when adding padding")
    rows = max(0, (target - n) // stride)
    while rows:
        text = render(rows)
        measured = count_tokens(text)
        if measured <= target:
            return text, measured
        rows = max(0, rows - max(1, (measured - target + stride - 1) // stride))
    return corpus, n


def http_json(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(base_url, proc, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            r = http_json(f"{base_url}/health", timeout=2)
            if r.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


def tokenize_len(base_url, text):
    r = http_json(f"{base_url}/tokenize", {"content": text, "add_special": False}, timeout=120)
    return len(r["tokens"])


def score_answer(text, must_any):
    low = text.lower().replace("ё", "е")
    hits = 0
    for grp in must_any:
        if any(re.search(r"(?<!\w)" + re.escape(tok.lower()) + r"(?!\w)", low) for tok in grp):
            hits += 1
    return hits == len(must_any), f"{hits}/{len(must_any)}"


def run_mode(args, htrc_enabled):
    port = args.port
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["LLAMA_HTRC"] = "1" if htrc_enabled else "0"
    if htrc_enabled:
        env["LLAMA_HTRC_PAGE"] = str(args.htrc_page)
        env["LLAMA_HTRC_BUDGET"] = str(args.htrc_budget)
        env["LLAMA_HTRC_RECENT"] = str(args.htrc_recent)
        env["LLAMA_HTRC_SINK"] = str(args.htrc_sink)
        env["LLAMA_HTRC_LAMBDA"] = str(args.htrc_lambda)
        env["LLAMA_HTRC_HALO"] = str(args.htrc_halo)
        if args.htrc_macro_k > 0:
            env["LLAMA_HTRC_MACRO_K"] = str(args.htrc_macro_k)

    cmd = [
        args.server,
        "-m", args.model,
        "-ngl", "99",
        "-fa", "on",
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "-c", str(args.ctx),
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "--cache-ram", "0",
        "--reasoning", args.reasoning,
        "--reasoning-budget", str(args.reasoning_budget),
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
    log_path = args.out.replace(".json", f"_{'htrc' if htrc_enabled else 'base'}.server.log")
    log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    print(f"\n=== Launching {'HTRC' if htrc_enabled else 'BASELINE'} (ctx={args.ctx}, kv={args.ctk}/{args.ctv}, reasoning={args.reasoning}) ===", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t_load0 = time.time()
        wait_ready(base_url, proc)
        load_s = time.time() - t_load0
        print(f"Server ready in {load_s:.1f}s", flush=True)

        target = min(args.corpus_tokens, args.ctx - args.max_tokens - 512)
        corpus, tok_total = build_synthetic_context(
            lambda text: tokenize_len(base_url, text), target
        )
        print(f"Synthetic corpus: {tok_total} tokens (target {target})", flush=True)

        results = []
        n_pass = 0
        total_gen_tok = 0
        total_gen_ms = 0.0
        prefill_info = None

        for idx, item in enumerate(QUESTIONS):
            payload = {
                "messages": [
                    {"role": "system", "content": corpus},
                    {"role": "user", "content": item["q"]},
                ],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "cache_prompt": True,
            }
            t0 = time.time()
            resp = http_json(f"{base_url}/v1/chat/completions", payload, timeout=1800)
            wall_s = time.time() - t0
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning_c = msg.get("reasoning_content") or ""
            timings = resp.get("timings") or {}
            prompt_n = timings.get("prompt_n", 0)
            cache_n = timings.get("cache_n", 0)
            prompt_ms = timings.get("prompt_ms", 0.0)
            pred_n = timings.get("predicted_n", 0)
            pred_ms = timings.get("predicted_ms", 0.0)
            pred_tps = timings.get("predicted_per_second", 0.0)
            prompt_tps = timings.get("prompt_per_second", 0.0)

            if idx == 0:
                prefill_info = {
                    "prompt_n": prompt_n,
                    "cache_n": cache_n,
                    "prompt_ms": prompt_ms,
                    "prompt_tps": prompt_tps,
                    "wall_s": wall_s,
                }
            total_gen_tok += pred_n
            total_gen_ms += pred_ms

            ok, frac = score_answer(content + "\n" + reasoning_c, item["must_any"])
            ok_content, frac_c = score_answer(content, item["must_any"])
            if ok_content:
                n_pass += 1

            print(
                f"  [{idx+1:2d}/{len(QUESTIONS)}] {item['id']} ({item['region']}): "
                f"content={frac_c} ({'PASS' if ok_content else 'FAIL'}) | "
                f"pf={prompt_n} (+{cache_n} cache, {prompt_tps:.1f} t/s) | "
                f"gen={pred_n} tok @ {pred_tps:.2f} tok/s | wall={wall_s:.1f}s",
                flush=True,
            )
            print(f"       ANS: {content.strip()[:220]}", flush=True)

            results.append({
                "id": item["id"],
                "region": item["region"],
                "question": item["q"],
                "content": content,
                "reasoning": reasoning_c,
                "pass_content": ok_content,
                "frac_content": frac_c,
                "pass_with_reasoning": ok,
                "timings": timings,
                "wall_s": wall_s,
            })

        avg_gen_tps = (total_gen_tok / (total_gen_ms / 1000.0)) if total_gen_ms > 0 else 0.0
        summary = {
            "mode": "htrc" if htrc_enabled else "baseline",
            "ctx": args.ctx,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "reasoning": args.reasoning,
            "htrc_cfg": {
                "page": args.htrc_page,
                "budget": args.htrc_budget,
                "recent": args.htrc_recent,
                "sink": args.htrc_sink,
                "lambda": args.htrc_lambda,
                "macro_k": args.htrc_macro_k,
                "halo": args.htrc_halo,
            } if htrc_enabled else None,
            "corpus_tokens": tok_total,
            "fixture": "synthetic-maintenance-register-v1",
            "load_s": load_s,
            "prefill": prefill_info,
            "pass_count": n_pass,
            "total_questions": len(QUESTIONS),
            "avg_gen_tps": avg_gen_tps,
            "total_gen_tok": total_gen_tok,
            "results": results,
        }
        print(
            f"=== SUMMARY {'HTRC' if htrc_enabled else 'BASELINE'}: "
            f"{n_pass}/{len(QUESTIONS)} PASS | avg decode {avg_gen_tps:.2f} tok/s | "
            f"corpus={tok_total} tok ===",
            flush=True,
        )
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus-tokens", type=int, default=244988)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q4_0")
    ap.add_argument("--reasoning", default="on")
    ap.add_argument("--reasoning-budget", type=int, default=384)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--htrc-page", type=int, default=32)
    ap.add_argument("--htrc-budget", type=int, default=8192)
    ap.add_argument("--htrc-recent", type=int, default=1024)
    ap.add_argument("--htrc-sink", type=int, default=128)
    ap.add_argument("--htrc-lambda", type=float, default=1.0)
    ap.add_argument("--htrc-halo", type=float, default=0.12)
    ap.add_argument("--htrc-macro-k", type=int, default=160)
    ap.add_argument("--modes", default="htrc,base", help="Comma-separated: htrc,base")
    ap.add_argument("--out", default="results_synthetic_256k.json")
    args = ap.parse_args()

    out_data = {}
    for m in [x.strip() for x in args.modes.split(",") if x.strip()]:
        res = run_mode(args, htrc_enabled=(m == "htrc"))
        out_data[m] = res
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
