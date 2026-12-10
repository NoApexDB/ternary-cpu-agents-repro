# -*- coding: utf-8 -*-
"""
Experiment 2A: Second ternary model family (Falcon-E 1B/3B I2_S + QAT Falcon-E-1.2-3B-Exp TQ2_0)
vs dense same-family baselines (Falcon3 1B/3B Q4_K_M) on identical C++ engine (llama-server-relu2.exe).

Protocol parity with benchmark_postfix_symmetric.py & speed_probe_fixed.py:
  - 4 CPU threads (-t 4), context 2048 (-c 2048), greedy decoding (T=0.0, repeat_penalty=1.15, repeat_last_n=64)
  - Canonical 20 cases (test_suite_standardized.json) -> S1-S5 (evaluator_rigorous.py) + legacy Dual Recall
  - Challenge 30 cases (heldout_test_suite_30.json) -> S1-S5 + Non-Tool
  - Fixed-budget speed probe (3 reps x 128 tokens, cache_prompt=False, ignore_eos=True)
  - Peak RSS RAM (MB) measured during canonical run
  - Tokenization parity audit for Falcon-E (override pre=falcon3 vs HF AutoTokenizer)
  - Full SHA-256 provenance embedded in output JSON
"""
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter

import psutil
import requests

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\ai_models")
sys.path.insert(0, r"C:\ai_models\BitNet\3rdparty\llama.cpp\gguf-py")

import gguf
import benchmark_postfix_symmetric as B
from evaluator_rigorous import (
    parse_tool_envelope,
    evaluate_static_heuristic_arguments,
    evaluate_execution_and_result_sandboxed,
)

PORT = 8098
SERVER = B.SERVER_RELU2
FALCON_DIR = r"C:\ai_models\falcon_models"
TEST_20 = r"C:\ai_models\test_suite_standardized.json"
TEST_30 = r"C:\ai_models\heldout_test_suite_30.json"
OUT_JSON = r"C:\ai_models\paper_artifacts\falcon_family_benchmark_2a.json"

SYSTEM_PROMPT_20 = B.SYSTEM_PROMPT_BASE
SYSTEM_PROMPT_30 = B.SYSTEM_PROMPT_BASE.replace(
    "You are a helpful AI assistant with access to tools.",
    "You are a helpful assistant with access to tools.",
    1,
)

PROBE_USER_MSG = "Расскажи подробно о столице Франции: история, архитектура и культура."

CONFIGS = [
    {
        "name": "falcon_e_1b_i2_s",
        "label": "Falcon-E-1B-Instruct (Ternary 1.58-bit I2_S)",
        "family": "ternary",
        "size_class": "1B",
        "model_path": os.path.join(FALCON_DIR, "Falcon-E-1B-Instruct-i2_s.gguf"),
        "extra_args": ["--override-kv", "tokenizer.ggml.pre=str:falcon3"],
        "max_tokens": 128,
        "is_reasoning": False,
        "hf_tok_repo": "tiiuae/Falcon-E-1B-Instruct",
    },
    {
        "name": "falcon_e_3b_i2_s",
        "label": "Falcon-E-3B-Instruct (Ternary 1.58-bit I2_S)",
        "family": "ternary",
        "size_class": "3B",
        "model_path": os.path.join(FALCON_DIR, "Falcon-E-3B-Instruct-i2_s.gguf"),
        "extra_args": ["--override-kv", "tokenizer.ggml.pre=str:falcon3"],
        "max_tokens": 128,
        "is_reasoning": False,
        "hf_tok_repo": "tiiuae/Falcon-E-3B-Instruct",
    },
    {
        "name": "falcon_e_3b_exp_tq2_0",
        "label": "Falcon-E-1.2-3B-Exp (Ternary QAT TQ2_0, reasoning)",
        "family": "ternary_qat",
        "size_class": "3B",
        "model_path": os.path.join(FALCON_DIR, "Falcon-E-3B-Chat-Exp-TQ2_0.gguf"),
        "extra_args": [],
        "max_tokens": 512,
        "is_reasoning": True,
        "hf_tok_repo": None,
    },
    {
        "name": "falcon3_1b_q4_k_m",
        "label": "Falcon3-1B-Instruct (Dense 4-bit Q4_K_M)",
        "family": "dense",
        "size_class": "1B",
        "model_path": os.path.join(FALCON_DIR, "Falcon3-1B-Instruct-q4_k_m.gguf"),
        "extra_args": [],
        "max_tokens": 128,
        "is_reasoning": False,
        "hf_tok_repo": None,
    },
    {
        "name": "falcon3_3b_q4_k_m",
        "label": "Falcon3-3B-Instruct (Dense 4-bit Q4_K_M)",
        "family": "dense",
        "size_class": "3B",
        "model_path": os.path.join(FALCON_DIR, "Falcon3-3B-Instruct-q4_k_m.gguf"),
        "extra_args": [],
        "max_tokens": 128,
        "is_reasoning": False,
        "hf_tok_repo": None,
    },
]


def strip_think(text):
    """Удаляет блок <think>...</think> для reasoning-моделей, возвращая итоговый ответ."""
    if not text:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    if text.lstrip().startswith("<think>"):
        # Незакрытый блок размышлений (исчерпан лимит токенов)
        return ""
    return text.strip()


def start_server(model_path, extra_args):
    if B.is_port_in_use(PORT):
        raise RuntimeError(f"Port {PORT} already in use.")
    cmd = [
        SERVER,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-t", "4",
        "-c", "2048",
    ] + list(extra_args)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    session = requests.Session()
    session.trust_env = False
    deadline = time.time() + 60.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server died during startup (rc={proc.returncode})")
        try:
            r = session.get(f"http://127.0.0.1:{PORT}/health", timeout=1)
            if r.status_code == 200:
                return proc, session
        except Exception:
            pass
        time.sleep(0.5)
    B.stop_process(proc)
    raise RuntimeError("Server timeout")


def audit_gguf_meta(path):
    r = gguf.GGUFReader(path)
    def getf(k):
        f = r.fields.get(k)
        if f is None:
            return None
        v = f.parts[f.data[0]]
        if hasattr(v, "tobytes"):
            try:
                return v.tobytes().decode("utf-8", errors="replace")
            except Exception:
                return str(v)
        return str(v)
    return {
        "architecture": getf("general.architecture"),
        "name": getf("general.name"),
        "tokenizer_model": getf("tokenizer.ggml.model"),
        "tokenizer_pre": getf("tokenizer.ggml.pre"),
        "n_tensors": len(r.tensors),
        "tensor_types": dict(Counter(t.tensor_type.name for t in r.tensors)),
    }


def chat_complete(session, messages, system_prompt, max_tokens):
    full_msgs = [{"role": "system", "content": system_prompt}] + list(messages)
    payload = {
        "messages": full_msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "repeat_penalty": 1.15,
        "repeat_last_n": 64,
    }
    r = session.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=payload, timeout=300.0)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return content, reasoning, usage, timings


def is_valid_refusal(text):
    """Проверка корректного отказа на негативных кейсах (не пусто, без вызова и без эха меню)."""
    t = text.strip()
    if len(t) < 5:
        return False
    low = t.lower()
    if "available tools:" in low or "get_current_weather(" in low:
        return False
    return True


def evaluate_suite(session, proc, cases, system_prompt, cfg):
    ps_proc = psutil.Process(proc.pid)
    peak_rss = ps_proc.memory_info().rss

    pos_total = 0
    neg_total = 0
    s1 = s2 = s3 = 0
    s4_denom = s4 = s5 = 0
    non_tool_ok = 0
    dual_exec = 0
    total_gen_tokens = 0
    per_case = []

    t0 = time.time()
    for c in cases:
        cid = c["id"]
        msgs = c["messages"]
        exp_tool = c.get("expected_tool")
        is_pos = bool(c.get("needs_tool", exp_tool is not None and exp_tool != "none"))

        raw_content, reasoning, usage, timings = chat_complete(session, msgs, system_prompt, cfg["max_tokens"])
        rss_now = ps_proc.memory_info().rss
        if rss_now > peak_rss:
            peak_rss = rss_now

        eval_text = strip_think(raw_content) if cfg["is_reasoning"] else raw_content.strip()
        if not eval_text and reasoning and not cfg["is_reasoning"]:
            eval_text = reasoning.strip()

        comp_toks = usage.get("completion_tokens", timings.get("predicted_n", 0))
        total_gen_tokens += comp_toks

        s1_ok, s2_ok, envelope, parse_reason = parse_tool_envelope(eval_text)
        parsed_tool = envelope.get("tool") if isinstance(envelope, dict) else None

        rec = {
            "id": cid,
            "expected_tool": exp_tool,
            "is_positive": is_pos,
            "completion_tokens": comp_toks,
            "raw_output": raw_content[:600],
            "eval_text": eval_text[:400],
            "s1": s1_ok,
            "s2": s2_ok,
            "parsed_tool": parsed_tool,
            "parse_reason": parse_reason,
        }

        if is_pos:
            pos_total += 1
            if s1_ok:
                s1 += 1
            if s2_ok:
                s2 += 1
            # Legacy Dual Recall E2E
            parsed_call, attempted = B.extract_tool_call(eval_text)
            e2e_ok = False
            if attempted and parsed_call is not None:
                called = parsed_call.get("tool") or parsed_call.get("name")
                if called == exp_tool and B.legacy_param_validator(c, parsed_call):
                    e2e_ok = True
                    dual_exec += 1
            s3_ok = False
            s3_reason = "S2 failed"
            if s2_ok:
                s3_ok, s3_reason = evaluate_static_heuristic_arguments(c, envelope)
            if s3_ok:
                s3 += 1
            s4_ok = None
            s5_ok = None
            s4_reason = "N/A"
            if exp_tool in ("query_database", "file_read"):
                s4_denom += 1
                if s2_ok and s3_ok:
                    s4_res, s5_res, s4_reason = evaluate_execution_and_result_sandboxed(c, envelope)
                    s4_ok = (s4_res is True)
                    s5_ok = (s5_res is True)
                    if s4_ok:
                        s4 += 1
                    if s5_ok:
                        s5 += 1
                else:
                    s4_ok = False
                    s5_ok = False
                    s4_reason = "Blocked by S2/S3"
            rec.update({
                "e2e_legacy": e2e_ok,
                "s3": s3_ok,
                "s3_reason": s3_reason,
                "s4": s4_ok,
                "s5": s5_ok,
                "s4_reason": s4_reason,
            })
        else:
            neg_total += 1
            ref_ok = (not s1_ok) and (not s2_ok) and is_valid_refusal(eval_text)
            if ref_ok:
                non_tool_ok += 1
            rec["non_tool_ok"] = ref_ok

        per_case.append(rec)

    wall_s = round(time.time() - t0, 2)
    return {
        "pos_total": pos_total,
        "neg_total": neg_total,
        "e2e_legacy_pct": round(100.0 * dual_exec / pos_total, 1) if pos_total else 0.0,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "s4_denom": s4_denom,
        "s4": s4,
        "s5": s5,
        "non_tool_ok": non_tool_ok,
        "total_gen_tokens": total_gen_tokens,
        "wall_time_s": wall_s,
        "peak_ram_mb": round(peak_rss / (1024 * 1024), 1),
        "cases": per_case,
    }


def run_speed_probe(session):
    reps = []
    prompt_str = f"System: {SYSTEM_PROMPT_20}\nUser: {PROBE_USER_MSG}\nAssistant: "
    for rep in range(3):
        r = session.post(
            f"http://127.0.0.1:{PORT}/completion",
            json={
                "prompt": prompt_str,
                "n_predict": 128,
                "temperature": 0.0,
                "repeat_penalty": 1.15,
                "repeat_last_n": 64,
                "cache_prompt": False,
                "ignore_eos": True,
            },
            timeout=300.0,
        ).json()
        tm = r.get("timings", {})
        reps.append({
            "rep": rep + 1,
            "prompt_n": tm.get("prompt_n", 0),
            "predicted_n": tm.get("predicted_n", 0),
            "decode_tps": round(tm.get("predicted_per_second", 0.0), 2),
            "prefill_tps": round(tm.get("prompt_per_second", 0.0), 1),
        })
        time.sleep(0.5)
    dec = [x["decode_tps"] for x in reps if x["decode_tps"] > 0]
    pre = [x["prefill_tps"] for x in reps if x["prefill_tps"] > 0]
    return {
        "reps": reps,
        "decode_tps_mean": round(statistics.mean(dec), 2) if dec else 0.0,
        "decode_tps_stdev": round(statistics.stdev(dec), 2) if len(dec) > 1 else 0.0,
        "prefill_tps_mean": round(statistics.mean(pre), 1) if pre else 0.0,
        "prefill_tps_stdev": round(statistics.stdev(pre), 1) if len(pre) > 1 else 0.0,
    }


def audit_falcon_e_tokenization(session, hf_repo, cases20):
    """Сверка токенизации C++ (/tokenize с pre=falcon3) против официального HF AutoTokenizer."""
    try:
        from transformers import AutoTokenizer
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        tok = AutoTokenizer.from_pretrained(hf_repo)
    except Exception as e:
        return {"status": f"hf_tokenizer_error: {e}"}

    exact = 0
    len_diffs = []
    for c in cases20:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT_20}] + c["messages"]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        hf_ids = tok.encode(rendered, add_special_tokens=False)
        cpp_resp = session.post(
            f"http://127.0.0.1:{PORT}/tokenize",
            json={"content": rendered, "add_special": False, "parse_special": True},
            timeout=30.0,
        ).json()
        cpp_ids = cpp_resp.get("tokens", [])
        if hf_ids == cpp_ids:
            exact += 1
        len_diffs.append(len(cpp_ids) - len(hf_ids))
    return {
        "hf_repo": hf_repo,
        "n_cases": len(cases20),
        "exact_match_cases": exact,
        "min_len_diff": min(len_diffs),
        "max_len_diff": max(len_diffs),
        "mean_abs_len_diff": round(sum(abs(x) for x in len_diffs) / len(len_diffs), 2),
    }


def main():
    with open(TEST_20, encoding="utf-8") as f:
        cases20 = json.load(f)
    with open(TEST_30, encoding="utf-8") as f:
        cases30 = json.load(f)

    result = {
        "experiment": "2A_falcon_family_ternary_vs_dense",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provenance": {
            "server_binary": SERVER,
            "server_sha256": B.compute_sha256(SERVER),
            "test_suite_20_sha256": B.compute_sha256(TEST_20),
            "test_suite_30_sha256": B.compute_sha256(TEST_30),
            "evaluator_rigorous_sha256": B.compute_sha256(r"C:\ai_models\evaluator_rigorous.py"),
            "threads": 4,
            "ctx": 2048,
            "temperature": 0.0,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
        },
        "models": {},
    }

    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"\n================ {name} ================", flush=True)
        meta = audit_gguf_meta(cfg["model_path"])
        sha = B.compute_sha256(cfg["model_path"])
        size_mb = round(os.path.getsize(cfg["model_path"]) / (1024 * 1024), 1)
        print(f"  GGUF: {size_mb} MB | arch={meta['architecture']} pre={meta['tokenizer_pre']} | sha={sha[:16]}...", flush=True)

        proc, session = start_server(cfg["model_path"], cfg["extra_args"])
        try:
            tok_audit = None
            if cfg["hf_tok_repo"]:
                print("  Running tokenization parity audit...", flush=True)
                tok_audit = audit_falcon_e_tokenization(session, cfg["hf_tok_repo"], cases20)
                print(f"  Tok parity: {tok_audit}", flush=True)

            print("  Running canonical 20 cases...", flush=True)
            res20 = evaluate_suite(session, proc, cases20, SYSTEM_PROMPT_20, cfg)
            print(
                f"  [20] S1={res20['s1']}/{res20['pos_total']} S2={res20['s2']}/{res20['pos_total']} "
                f"S3={res20['s3']}/{res20['pos_total']} S4/S5={res20['s4']}/{res20['s5']}/{res20['s4_denom']} "
                f"NonTool={res20['non_tool_ok']}/{res20['neg_total']} RAM={res20['peak_ram_mb']}MB",
                flush=True,
            )

            print("  Running challenge 30 cases...", flush=True)
            res30 = evaluate_suite(session, proc, cases30, SYSTEM_PROMPT_30, cfg)
            print(
                f"  [30] S1={res30['s1']}/{res30['pos_total']} S2={res30['s2']}/{res30['pos_total']} "
                f"S3={res30['s3']}/{res30['pos_total']} S4/S5={res30['s4']}/{res30['s5']}/{res30['s4_denom']} "
                f"NonTool={res30['non_tool_ok']}/{res30['neg_total']} RAM={res30['peak_ram_mb']}MB",
                flush=True,
            )

            print("  Running fixed-budget speed probe (128 tok x 3)...", flush=True)
            spd = run_speed_probe(session)
            print(
                f"  [Speed] decode={spd['decode_tps_mean']}±{spd['decode_tps_stdev']} t/s | "
                f"prefill={spd['prefill_tps_mean']}±{spd['prefill_tps_stdev']} t/s",
                flush=True,
            )

            result["models"][name] = {
                "label": cfg["label"],
                "family": cfg["family"],
                "size_class": cfg["size_class"],
                "model_path": cfg["model_path"],
                "model_sha256": sha,
                "model_size_mb": size_mb,
                "extra_args": cfg["extra_args"],
                "max_tokens": cfg["max_tokens"],
                "is_reasoning": cfg["is_reasoning"],
                "gguf_metadata": meta,
                "tokenization_parity": tok_audit,
                "canonical_20": res20,
                "challenge_30": res30,
                "speed_probe": spd,
            }
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
        finally:
            B.stop_process(proc)

    print(f"\nDONE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
