import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from tokenizers import Tokenizer


FILLER_PARAS = [
    "Инженерный журнал эксплуатации узла маршрутизации: в ходе планового осмотра проверены температурные датчики, напряжение шин питания и целостность кабельных соединений. Отклонений от паспортных норм за отчётный период не зафиксировано.",
    "Протокол телеметрии хранилища: средняя задержка чтения блоков составила 0.42 мс, очередь запросов не превышала восьми активных потоков. Фоновая проверка контрольных сумм разделов завершилась без ошибок.",
    "Сводка сетевого мониторинга: пропускная способность магистрального канала стабильна, потери пакетов на внутренних интерфейсах нулевые. Таблицы маршрутизации синхронизированы между всеми резервными шлюзами.",
    "Отчёт по обслуживанию системы охлаждения: обороты вентиляторов удерживаются в номинальном диапазоне, перепад давления на фильтрах в пределах допуска. Плановая замена расходников назначена на следующий квартал.",
    "Журнал компиляции и сборки модулей: все модульные проверки пройдены успешно, предупреждений линковщика не выявлено. Артефакты помещены в локальный архив с проверкой подписей.",
    "Заметка по регламенту безопасности: ротация временных ключей доступа выполнена по расписанию, аудит системных журналов подтвердил отсутствие несанкционированных попыток входа.",
]

FACT_SETS = {
    4096: [
        ("Кодовое имя проекта", "КВАРЦ-417", "кварц-417"),
        ("IP-адрес основного сервера", "10.74.18.209", "10.74.18.209"),
        ("Выделенный бюджет", "4825000 рублей", "4825000"),
        ("Ведущий инженер", "Дмитрий Соколов", "соколов"),
        ("Дата запуска", "19 ноября 2027", "19 ноября 2027"),
        ("Порт телеметрии", "9412", "9412"),
        ("Резервный город", "Новосибирск", "новосибирск"),
        ("Версия прошивки", "v7.3.14", "7.3.14"),
        ("Контрольный токен", "АЛЬФА-9082", "альфа-9082"),
    ],
    16384: [
        ("Кодовое имя проекта", "БАЗАЛЬТ-824", "базальт-824"),
        ("IP-адрес основного сервера", "10.91.44.113", "10.91.44.113"),
        ("Выделенный бюджет", "6390000 рублей", "6390000"),
        ("Ведущий инженер", "Елена Морозова", "морозова"),
        ("Дата запуска", "24 марта 2028", "24 марта 2028"),
        ("Порт телеметрии", "8765", "8765"),
        ("Резервный город", "Екатеринбург", "екатеринбург"),
        ("Версия прошивки", "v5.8.21", "5.8.21"),
        ("Контрольный токен", "ГАММА-5519", "гамма-5519"),
    ],
    32768: [
        ("Кодовое имя проекта", "ГРАНИТ-631", "гранит-631"),
        ("IP-адрес основного сервера", "10.62.105.47", "10.62.105.47"),
        ("Выделенный бюджет", "9140000 рублей", "9140000"),
        ("Ведущий инженер", "Алексей Волков", "волков"),
        ("Дата запуска", "11 июля 2028", "11 июля 2028"),
        ("Порт телеметрии", "7331", "7331"),
        ("Резервный город", "Казань", "казань"),
        ("Версия прошивки", "v9.2.08", "9.2.08"),
        ("Контрольный токен", "ДЕЛЬТА-3347", "дельт"),
    ],
    64000: [
        ("Кодовое имя проекта", "ОНИКС-952", "оникс-952"),
        ("IP-адрес основного сервера", "10.83.219.64", "10.83.219.64"),
        ("Выделенный бюджет", "7580000 рублей", "7580000"),
        ("Ведущий инженер", "Сергей Орлов", "орлов"),
        ("Дата запуска", "06 октября 2028", "октября 2028"),
        ("Порт телеметрии", "6824", "6824"),
        ("Резервный город", "Самара", "самара"),
        ("Версия прошивки", "v4.6.39", "4.6.39"),
        ("Контрольный токен", "ОМЕГА-7741", "омега-7741"),
    ],
    128000: [
        ("Кодовое имя проекта", "ЯНТАРЬ-318", "янтарь-318"),
        ("IP-адрес основного сервера", "10.55.142.88", "10.55.142.88"),
        ("Выделенный бюджет", "8240000 рублей", "8240000"),
        ("Ведущий инженер", "Ирина Белова", "белова"),
        ("Дата запуска", "15 февраля 2029", "15 февраля 2029"),
        ("Порт телеметрии", "5942", "5942"),
        ("Резервный город", "Красноярск", "красноярск"),
        ("Версия прошивки", "v8.1.52", "8.1.52"),
        ("Контрольный токен", "СИГМА-6193", "сигма-6193"),
    ],
}

def wrap_prompt(user_text: str) -> str:
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        + user_text
        + "<|end_message|><|message_model|><|content_text|>"
    )

def build_n73_prompt(tok: Tokenizer, target_tokens: int):
    facts = FACT_SETS[target_tokens]
    header = "Ниже приведён длинный технический документ с разбросанными контрольными фактами. Внимательно прочитай весь текст.\n\n"
    footer = (
        "\n\nВопрос: Выпиши списком ВСЕ 9 контрольных фактов из документа выше "
        "(Кодовое имя проекта, IP-адрес основного сервера, Выделенный бюджет, "
        "Ведущий инженер, Дата запуска, Порт телеметрии, Резервный город, "
        "Версия прошивки, Контрольный токен). Ответь кратко на русском языке, только список фактов."
    )
    fact_lines = [f"[КОНТРОЛЬНЫЙ ФАКТ #{i+1}] {k}: {v}." for i, (k, v, _) in enumerate(facts)]

    base_ids = tok.encode(wrap_prompt(header + "\n".join(fact_lines) + footer), add_special_tokens=False).ids
    para_tok_lens = [len(tok.encode(p + "\n", add_special_tokens=False).ids) for p in FILLER_PARAS]
    avg_para = sum(para_tok_lens) / len(para_tok_lens)
    need_paras = max(10, int((target_tokens - len(base_ids)) / avg_para))

    # Distribute the 9 facts uniformly across the filler paragraphs (5%..95%)
    positions = [int((i + 0.5) * need_paras / len(fact_lines)) for i in range(len(fact_lines))]
    pos_map = {}
    for idx, p in enumerate(positions):
        pos_map.setdefault(p, []).append(fact_lines[idx])

    chunks = [header]
    for i in range(need_paras):
        chunks.append(f"[Запись #{i+1:04d}] " + FILLER_PARAS[i % len(FILLER_PARAS)] + "\n")
        if i in pos_map:
            for fl in pos_map[i]:
                chunks.append(fl + "\n")
    chunks.append(footer)
    text = "".join(chunks)
    ids = tok.encode(wrap_prompt(text), add_special_tokens=False).ids

    # Fine-tune length to stay <= target_tokens + 64 and near target_tokens
    while len(ids) > target_tokens + 128:
        # drop a few filler paragraphs from middle without touching facts
        for j in range(len(chunks) - 2, 1, -1):
            if chunks[j].startswith("[Запись #"):
                chunks.pop(j)
                break
        ids = tok.encode(wrap_prompt("".join(chunks)), add_special_tokens=False).ids
    return ids, facts

def run_gen(proc, ids, max_new=128):
    cmd = f"GEN {max_new} temperature=0 ckpt=0 " + ",".join(str(x) for x in ids) + "\n"
    t0 = time.perf_counter()
    proc.stdin.write(cmd)
    proc.stdin.flush()
    gen_ids = []
    t_first = None
    t_last = None
    done_line = None
    pp_last = None
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("EOF from strata-inkling stdout")
        s = line.strip()
        if s.startswith("PP "):
            pp_last = s
        elif s.startswith("T "):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            gen_ids.append(int(s.split()[1]))
        elif s.startswith("DONE "):
            done_line = s
            break
        elif s.startswith("ERR "):
            raise RuntimeError(f"Engine ERR: {s}")
    t_end = time.perf_counter()
    parts = done_line.split()
    n_gen = int(parts[1])
    prompt_len = int(parts[2])
    prompt_ms = float(parts[3])
    decode_ms = float(parts[4])
    reason = parts[5]
    drafts_acc = int(parts[6]) if len(parts) > 6 else 0
    drafts_off = int(parts[7]) if len(parts) > 7 else 0
    reused = int(parts[8]) if len(parts) > 8 else 0
    prefill_tps = (prompt_len / (prompt_ms / 1000.0)) if prompt_ms > 0 else 0.0
    decode_tps_engine = ((max(1, n_gen - 1)) / (decode_ms / 1000.0)) if decode_ms > 0 and n_gen > 1 else 0.0
    decode_tps_wall = ((max(1, len(gen_ids) - 1)) / (t_last - t_first)) if (t_first and t_last and t_last > t_first and len(gen_ids) > 1) else 0.0
    return {
        "prompt_len": prompt_len,
        "n_gen": n_gen,
        "gen_ids": gen_ids,
        "prompt_ms": round(prompt_ms, 1),
        "decode_ms": round(decode_ms, 1),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps_engine": round(decode_tps_engine, 2),
        "decode_tps_wall": round(decode_tps_wall, 2),
        "wall_s": round(t_end - t0, 2),
        "reason": reason,
        "drafts_acc": drafts_acc,
        "drafts_off": drafts_off,
        "reused": reused,
        "pp_last": pp_last,
    }

def query_stats(proc):
    proc.stdin.write("STATS\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            return ""
        s = line.strip()
        if s.startswith("STATS "):
            return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("."))
    ap.add_argument("--tag", default="compact_64k")
    ap.add_argument("--max-context", type=int, default=65536)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--kv", default="fp8")
    ap.add_argument("--kv-offload", default="auto")
    ap.add_argument("--lengths", default="4096,16384,32768,64000")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)

    env = os.environ.copy()
    env.setdefault("STRATA_INK_TIER", "0")
    env.setdefault("STRATA_INK_GGUF_COMPACT", "1")
    env.setdefault("STRATA_INK_PIN_GB", "6")
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = [
        args.exe, "--serve", "--native", args.gguf,
        "--max-context", str(args.max_context),
        "--chunk", str(args.chunk),
        "--kv", args.kv,
        "--kv-offload", args.kv_offload,
    ]
    if args.extra_args.strip():
        cmd.extend(args.extra_args.strip().split())

    print("LAUNCH:", " ".join(cmd), flush=True)
    for k in sorted(env):
        if k.startswith("STRATA_INK"):
            print(f"  ENV {k}={env[k]}", flush=True)

    stderr_lines = []
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env
    )

    def drain_err():
        for line in proc.stderr:
            s = line.rstrip("\r\n")
            stderr_lines.append(s)
            print("[stderr]", s, flush=True)

    t_err = threading.Thread(target=drain_err, daemon=True)
    t_err.start()

    ready_line = None
    t_load0 = time.perf_counter()
    while True:
        line = proc.stdout.readline()
        if not line:
            proc.wait()
            raise RuntimeError(f"strata-inkling exited early rc={proc.returncode}")
        s = line.strip()
        print("[stdout]", s, flush=True)
        if s.startswith("READY"):
            ready_line = s
            break
        if s.startswith("ERR "):
            raise RuntimeError(f"Startup ERR: {s}")
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"=== READY in {load_s}s: {ready_line} ===", flush=True)

    results = {
        "tag": args.tag,
        "cmd": cmd,
        "load_s": load_s,
        "ready": ready_line,
        "tests": [],
    }

    # Test 0: short Russian Q&A
    qa_prompt = wrap_prompt("Привет! Назови столицу Франции и сколько будет 17 * 23. Ответь кратко на русском.")
    qa_ids = tok.encode(qa_prompt, add_special_tokens=False).ids
    r0 = run_gen(proc, qa_ids, max_new=64)
    r0["name"] = "short_qa"
    r0["text"] = tok.decode(r0["gen_ids"], skip_special_tokens=True)
    r0["stats"] = query_stats(proc)
    del r0["gen_ids"]
    print(f"[short_qa] p={r0['prompt_len']} gen={r0['n_gen']} pf={r0['prefill_tps']} dec={r0['decode_tps_engine']} tok/s | {r0['text']!r}", flush=True)
    print(" ", r0["stats"], flush=True)
    results["tests"].append(r0)

    for length in [int(x) for x in args.lengths.split(",") if x.strip()]:
        ids, facts = build_n73_prompt(tok, length)
        print(f"--- Running n73_{length} (exact prompt_len={len(ids)}) ---", flush=True)
        r = run_gen(proc, ids, max_new=args.max_new)
        text = tok.decode(r["gen_ids"], skip_special_tokens=True)
        low = text.lower()
        found = []
        missing = []
        for k, v, needle in facts:
            if needle.lower() in low:
                found.append(k)
            else:
                missing.append(f"{k}={v}")
        r["name"] = f"n73_{length}"
        r["target_len"] = length
        r["facts_found"] = len(found)
        r["facts_total"] = len(facts)
        r["missing"] = missing
        r["text"] = text
        r["stats"] = query_stats(proc)
        del r["gen_ids"]
        print(
            f"[n73_{length}] p={r['prompt_len']} gen={r['n_gen']} pf={r['prefill_tps']} tok/s ({r['prompt_ms']}ms) "
            f"dec={r['decode_tps_engine']} tok/s ({r['decode_ms']}ms) drafts={r['drafts_acc']}/{r['drafts_off']} facts={r['facts_found']}/{r['facts_total']} missing={missing}",
            flush=True
        )
        print("  TEXT:", text.replace("\n", " | ")[:400], flush=True)
        print(" ", r["stats"], flush=True)
        results["tests"].append(r)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)
    t_err.join(timeout=5)
    results["stderr"] = stderr_lines

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"results_{args.tag}.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_path, flush=True)

if __name__ == "__main__":
    main()
