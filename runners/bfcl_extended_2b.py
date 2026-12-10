# -*- coding: utf-8 -*-
"""
Experiment 2B: Extended External Blind Holdout — BFCL v3 (n=200: 80 simple + 60 multiple + 60 irrelevance)
across 5 models (2 ternary families + QAT + 2 dense 3B baselines):
  1. bitnet_2b_i2_s_hf      (BitNet 2B I2_S, ReLU^2 + exact HF token IDs)
  2. qwen2.5_3b_q4_k_m      (Qwen2.5-3B Q4_K_M)
  3. falcon_e_3b_i2_s       (Falcon-E-3B I2_S, pre=falcon3)
  4. falcon_e_3b_exp_tq2_0  (Falcon-E-1.2-3B-Exp TQ2_0, QAT reasoning, max_tokens=512)
  5. falcon3_3b_q4_k_m      (Falcon3-3B Q4_K_M, same-family dense 3B)

Saves incrementally to C:\ai_models\paper_artifacts\bfcl_extended_2b_results.json.
"""
import json
import math
import os
import sys
import time

import requests
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\ai_models")

import benchmark_postfix_symmetric as B
import bfcl_external_holdout as BFCL

PORT = 8097
SCRATCH = r"C:\ai_models\scratch"
FALCON_DIR = r"C:\ai_models\falcon_models"
OUT_JSON = r"C:\ai_models\paper_artifacts\bfcl_extended_2b_results.json"

N_SIMPLE = 80
N_MULTIPLE = 60
N_IRR = 60


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)]


def strip_think(text):
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    if text.lstrip().startswith("<think>"):
        return ""
    return text.strip()


def load_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def start_server(model_path, extra_args):
    if B.is_port_in_use(PORT):
        raise RuntimeError(f"Port {PORT} busy")
    cmd = [
        B.SERVER_RELU2,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-t", "4",
        "-c", "2048",
    ] + list(extra_args)
    import subprocess
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    session = requests.Session()
    session.trust_env = False
    deadline = time.time() + 60.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server died rc={proc.returncode}")
        try:
            if session.get(f"http://127.0.0.1:{PORT}/health", timeout=1).status_code == 200:
                return proc, session
        except Exception:
            pass
        time.sleep(0.5)
    B.stop_process(proc)
    raise RuntimeError("Server timeout")


def eval_call_with_func_map(model_call, gt_list, func_docs):
    """Оценка для simple и multiple с корректным поиском required-параметров по имени функции."""
    req_by_name = {}
    for fd in func_docs:
        fname = fd.get("name")
        req = fd.get("parameters", {}).get("required", []) or []
        req_by_name[fname] = req

    if model_call is None:
        return False, False, False, "no call parsed"
    name = model_call.get("name") or model_call.get("tool")
    gt_names = set()
    for alt in gt_list:
        gt_names.update(alt.keys())
    name_ok = name in gt_names
    req = req_by_name.get(name, [])
    strict_ok, lenient_ok, detail = BFCL.eval_simple(model_call, gt_list, required_params=req)
    return name_ok, strict_ok, lenient_ok, detail


MODELS = [
    {
        "name": "bitnet_2b_i2_s_hf",
        "label": "BitNet 2B I2_S (ReLU^2 + HF IDs)",
        "model_path": B.MODEL_BITNET_GGUF,
        "extra_args": [],
        "api": "completion_bitnet_hf",
        "max_tokens": 128,
        "is_reasoning": False,
    },
    {
        "name": "qwen2.5_3b_q4_k_m",
        "label": "Qwen2.5-3B Q4_K_M",
        "model_path": B.MODEL_QWEN3,
        "extra_args": [],
        "api": "completion_qwen",
        "max_tokens": 128,
        "is_reasoning": False,
    },
    {
        "name": "falcon_e_3b_i2_s",
        "label": "Falcon-E-3B I2_S (pre=falcon3)",
        "model_path": os.path.join(FALCON_DIR, "Falcon-E-3B-Instruct-i2_s.gguf"),
        "extra_args": ["--override-kv", "tokenizer.ggml.pre=str:falcon3"],
        "api": "chat_completions",
        "max_tokens": 128,
        "is_reasoning": False,
    },
    {
        "name": "falcon_e_3b_exp_tq2_0",
        "label": "Falcon-E-1.2-3B-Exp TQ2_0 (QAT reasoning)",
        "model_path": os.path.join(FALCON_DIR, "Falcon-E-3B-Chat-Exp-TQ2_0.gguf"),
        "extra_args": [],
        "api": "chat_completions",
        "max_tokens": 512,
        "is_reasoning": True,
    },
    {
        "name": "falcon3_3b_q4_k_m",
        "label": "Falcon3-3B Q4_K_M (dense same-family)",
        "model_path": os.path.join(FALCON_DIR, "Falcon3-3B-Instruct-q4_k_m.gguf"),
        "extra_args": [],
        "api": "chat_completions",
        "max_tokens": 128,
        "is_reasoning": False,
    },
]


def query_model(session, cfg, sys_prompt, msgs, bitnet_tok):
    if cfg["api"] == "completion_bitnet_hf":
        prompt_str, stop_tokens = B.format_prompt(msgs, sys_prompt, "bitnet")
        ids = bitnet_tok(prompt_str).input_ids
        r = session.post(f"http://127.0.0.1:{PORT}/completion", json={
            "prompt": ids, "n_predict": cfg["max_tokens"], "temperature": 0.0,
            "repeat_penalty": 1.15, "repeat_last_n": 64, "stop": stop_tokens,
        }, timeout=180).json()
        return (r.get("content") or "").strip(), r.get("timings", {}).get("predicted_n", 0)
    elif cfg["api"] == "completion_qwen":
        prompt_str, stop_tokens = B.format_prompt(msgs, sys_prompt, "qwen")
        r = session.post(f"http://127.0.0.1:{PORT}/completion", json={
            "prompt": prompt_str, "n_predict": cfg["max_tokens"], "temperature": 0.0,
            "repeat_penalty": 1.15, "repeat_last_n": 64, "stop": stop_tokens,
        }, timeout=180).json()
        return (r.get("content") or "").strip(), r.get("timings", {}).get("predicted_n", 0)
    else:
        full_msgs = [{"role": "system", "content": sys_prompt}] + list(msgs)
        r = session.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
            "messages": full_msgs, "max_tokens": cfg["max_tokens"], "temperature": 0.0,
            "repeat_penalty": 1.15, "repeat_last_n": 64,
        }, timeout=300).json()
        content = (r["choices"][0]["message"].get("content") or "").strip()
        toks = r.get("usage", {}).get("completion_tokens", 0)
        return content, toks


def main():
    simple_q = load_jsonl(os.path.join(SCRATCH, "BFCL_v3_simple.json"), N_SIMPLE)
    simple_a = {r["id"]: r["ground_truth"] for r in load_jsonl(os.path.join(SCRATCH, "possible_answer", "BFCL_v3_simple.json"))}
    mult_q = load_jsonl(os.path.join(SCRATCH, "BFCL_v3_multiple.json"), N_MULTIPLE)
    mult_a = {r["id"]: r["ground_truth"] for r in load_jsonl(os.path.join(SCRATCH, "possible_answer", "BFCL_v3_multiple.json"))}
    irr_q = load_jsonl(os.path.join(SCRATCH, "BFCL_v3_irrelevance.json"), N_IRR)

    entries = [("simple", e) for e in simple_q] + [("multiple", e) for e in mult_q] + [("irrelevance", e) for e in irr_q]
    answers = {**simple_a, **mult_a}

    print(f"Loaded BFCL v3 extended sample: {len(simple_q)} simple + {len(mult_q)} multiple + {len(irr_q)} irrelevance = {len(entries)}", flush=True)
    bitnet_tok = AutoTokenizer.from_pretrained(B.MODEL_BITNET_HF)

    out = {
        "experiment": "2B_bfcl_v3_extended_holdout",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sample": {"simple": N_SIMPLE, "multiple": N_MULTIPLE, "irrelevance": N_IRR, "total": len(entries)},
        "provenance": {
            "server_sha256": B.compute_sha256(B.SERVER_RELU2),
            "bfcl_simple_sha256": B.compute_sha256(os.path.join(SCRATCH, "BFCL_v3_simple.json")),
            "bfcl_multiple_sha256": B.compute_sha256(os.path.join(SCRATCH, "BFCL_v3_multiple.json")),
            "bfcl_irrelevance_sha256": B.compute_sha256(os.path.join(SCRATCH, "BFCL_v3_irrelevance.json")),
        },
        "models": {},
    }

    for cfg in MODELS:
        name = cfg["name"]
        print(f"\n================ {name} ================", flush=True)
        proc, session = start_server(cfg["model_path"], cfg["extra_args"])
        t0 = time.time()
        try:
            s_name = s_strict = s_lenient = 0
            m_name = m_strict = m_lenient = 0
            irr_ok = 0
            unclosed_think = 0
            total_toks = 0
            cases_out = []

            for idx, (cat, e) in enumerate(entries, 1):
                sys_prompt = BFCL.SYSTEM_PROMPT.format(funcs=BFCL.render_funcs(e["function"]))
                msgs = e["question"][0]
                raw, toks = query_model(session, cfg, sys_prompt, msgs, bitnet_tok)
                total_toks += toks
                if cfg["is_reasoning"] and "<think>" in raw and "</think>" not in raw:
                    unclosed_think += 1
                eval_txt = strip_think(raw) if cfg["is_reasoning"] else raw

                if cat in ("simple", "multiple"):
                    call, syn = BFCL.parse_call(eval_txt, allow_prose_fallback=True)
                    n_ok, st_ok, ln_ok, detail = eval_call_with_func_map(call, answers.get(e["id"], []), e["function"])
                    if cat == "simple":
                        s_name += int(n_ok); s_strict += int(st_ok); s_lenient += int(ln_ok)
                    else:
                        m_name += int(n_ok); m_strict += int(st_ok); m_lenient += int(ln_ok)
                    cases_out.append({
                        "id": e["id"], "cat": cat, "name_ok": n_ok, "strict": st_ok, "lenient": ln_ok,
                        "detail": detail, "toks": toks, "out": eval_txt[:220],
                    })
                else:
                    call, syn = BFCL.parse_call(eval_txt, allow_prose_fallback=False)
                    ok, detail = BFCL.eval_irrelevance(eval_txt, call)
                    irr_ok += int(ok)
                    cases_out.append({
                        "id": e["id"], "cat": cat, "refusal_ok": ok, "detail": detail,
                        "toks": toks, "out": eval_txt[:220],
                    })

                if idx % 50 == 0 or idx == len(entries):
                    print(f"  progress {idx}/{len(entries)} ({time.time()-t0:.0f}s)", flush=True)

            wall = round(time.time() - t0, 1)
            summary = {
                "simple_name": f"{s_name}/{N_SIMPLE}",
                "simple_strict": f"{s_strict}/{N_SIMPLE}",
                "simple_lenient": f"{s_lenient}/{N_SIMPLE}",
                "simple_lenient_pct": round(100.0 * s_lenient / N_SIMPLE, 1),
                "simple_lenient_ci95": wilson_ci(s_lenient, N_SIMPLE),
                "multiple_name": f"{m_name}/{N_MULTIPLE}",
                "multiple_name_pct": round(100.0 * m_name / N_MULTIPLE, 1),
                "multiple_strict": f"{m_strict}/{N_MULTIPLE}",
                "multiple_lenient": f"{m_lenient}/{N_MULTIPLE}",
                "multiple_lenient_pct": round(100.0 * m_lenient / N_MULTIPLE, 1),
                "multiple_lenient_ci95": wilson_ci(m_lenient, N_MULTIPLE),
                "irrelevance_refusal": f"{irr_ok}/{N_IRR}",
                "irrelevance_refusal_pct": round(100.0 * irr_ok / N_IRR, 1),
                "irrelevance_ci95": wilson_ci(irr_ok, N_IRR),
                "fp_rate_pct": round(100.0 * (N_IRR - irr_ok) / N_IRR, 1),
                "unclosed_think": unclosed_think,
                "total_tokens": total_toks,
                "wall_time_s": wall,
            }
            print(
                f"  SUMMARY: simple={s_lenient}/{N_SIMPLE} ({summary['simple_lenient_pct']}%) | "
                f"mult_name={m_name}/{N_MULTIPLE} mult_len={m_lenient}/{N_MULTIPLE} ({summary['multiple_lenient_pct']}%) | "
                f"irr={irr_ok}/{N_IRR} ({summary['irrelevance_refusal_pct']}%) | wall={wall}s",
                flush=True,
            )
            out["models"][name] = {
                "label": cfg["label"],
                "model_sha256": B.compute_sha256(cfg["model_path"]),
                "summary": summary,
                "cases": cases_out,
            }
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
        finally:
            B.stop_process(proc)

    print(f"\nDONE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
