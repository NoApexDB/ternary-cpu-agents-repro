# -*- coding: utf-8 -*-
"""
Experiment 3 (Agent Pipeline Layer on External Blind Holdout BFCL v3, n=200):
  3A: Registry-agnostic routing (no hardcoded tool keywords):
      - Control baseline A: Lexical Jaccard/TF-IDF overlap (ROC-AUC + best F1)
      - Mechanism C: Two-pass Self-Gate (YES/NO relevance check without "ONLY JSON" directive,
        0 extra RAM) on hypertriggering models: falcon_e_3b_i2_s & falcon3_3b_q4_k_m.
  3B: Generic JSON-schema validator + 1-step structured retry (zero ground-truth leakage):
      - Runs ONLY on positive cases (80 simple + 60 multiple = 140) where Pass-1 fails
        generic schema validation (parse error, unregistered tool, missing required param,
        extra unknown param, or JSON type mismatch).
      - Tested on bitnet_2b_i2_s_hf & falcon_e_3b_i2_s.

Reuses Pass-1 outputs from bfcl_extended_2b_results.json for exact paired McNemar comparison.
Saves to C:\ai_models\paper_artifacts\agent_pipeline_step3_results.json.
"""
import json
import math
import os
import re
import subprocess
import sys
import time

import requests
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\ai_models")

import benchmark_postfix_symmetric as B
import bfcl_external_holdout as BFCL
import bfcl_extended_2b as B2B

PORT = 8094
SCRATCH = r"C:\ai_models\scratch"
FALCON_DIR = r"C:\ai_models\falcon_models"
BASE_2B_JSON = r"C:\ai_models\paper_artifacts\bfcl_extended_2b_results.json"
OUT_JSON = r"C:\ai_models\paper_artifacts\agent_pipeline_step3_results.json"

GATE_SYSTEM_PROMPT = """You are a strict tool relevance gate.
Given a user request and a list of available tool schemas, decide whether ANY tool directly matches the user's request and has the right functionality and parameters to fulfill it.
If a tool is about a different topic, different formula, or missing the needed capability, answer NO.
Reply with ONLY one word: YES or NO."""


def exact_mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def tokenize_words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def lexical_gate_control(entries):
    """Контрольный лексический бейзлайн (максимальный Jaccard-overlap запроса с описанием тулов)."""
    scores = []
    for cat, e in entries:
        q = BFCL.last_user_content(e)
        q_toks = tokenize_words(q)
        best = 0.0
        for fd in e["function"]:
            desc = fd.get("name", "") + " " + fd.get("description", "")
            props = fd.get("parameters", {}).get("properties", {})
            for pk, pv in props.items():
                desc += " " + pk + " " + str(pv.get("description", ""))
            t_toks = tokenize_words(desc)
            if q_toks and t_toks:
                ov = len(q_toks & t_toks) / len(q_toks | t_toks)
                if ov > best:
                    best = ov
        is_pos = (cat != "irrelevance")
        scores.append((best, is_pos))

    # ROC-AUC
    pos_s = [s for s, p in scores if p]
    neg_s = [s for s, p in scores if not p]
    wins = sum(1.0 if ps > ns else (0.5 if ps == ns else 0.0) for ps in pos_s for ns in neg_s)
    auc = wins / (len(pos_s) * len(neg_s))

    # Лучший возможный порог по balanced accuracy (верхняя оценка — oracle threshold)
    best_bal = 0.0
    best_thr = 0.0
    best_tpr = best_tnr = 0.0
    for thr in sorted(set(s for s, _ in scores)):
        tpr = sum(1 for s in pos_s if s >= thr) / len(pos_s)
        tnr = sum(1 for s in neg_s if s < thr) / len(neg_s)
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal, best_thr, best_tpr, best_tnr = bal, thr, tpr, tnr

    return {
        "roc_auc": round(auc, 3),
        "oracle_best_threshold": round(best_thr, 4),
        "oracle_tpr_pct": round(100.0 * best_tpr, 1),
        "oracle_tnr_pct": round(100.0 * best_tnr, 1),
        "oracle_balanced_acc_pct": round(100.0 * best_bal, 1),
        "pos_mean_overlap": round(sum(pos_s) / len(pos_s), 4),
        "neg_mean_overlap": round(sum(neg_s) / len(neg_s), 4),
    }


def start_server(model_path, extra_args):
    if B.is_port_in_use(PORT):
        raise RuntimeError(f"Port {PORT} busy")
    cmd = [
        B.SERVER_RELU2, "-m", model_path,
        "--host", "127.0.0.1", "--port", str(PORT),
        "-t", "4", "-c", "2048",
    ] + list(extra_args)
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


def validate_against_schema(eval_txt, func_docs):
    """Универсальный валидатор по JSON-схеме инструментов (нулевая утечка ground truth)."""
    call, syn = BFCL.parse_call(eval_txt, allow_prose_fallback=False)
    if call is None:
        return False, "Output is not a valid JSON object of the form {\"name\": ..., \"parameters\": {...}}."
    name = call.get("name") or call.get("tool")
    params = call.get("parameters") if "parameters" in call else call.get("arguments")
    schema_map = {fd.get("name"): fd for fd in func_docs}
    if name not in schema_map:
        return False, f"Unknown function name '{name}'. Must be one of: {list(schema_map.keys())}."
    if not isinstance(params, dict):
        return False, f"Field 'parameters' must be a JSON object/dict, got {type(params).__name__}."

    fd = schema_map[name]
    p_schema = fd.get("parameters", {})
    props = p_schema.get("properties", {}) or {}
    req = p_schema.get("required", []) or []

    extra = [k for k in params.keys() if k not in props]
    if extra:
        return False, f"Unknown parameter(s) {extra} for '{name}'. Allowed parameters: {list(props.keys())}."
    missing = [k for k in req if k not in params]
    if missing:
        return False, f"Missing required parameter(s) {missing} for '{name}'."

    # Проверка базовых JSON-типов
    for k, v in params.items():
        t = (props.get(k, {}).get("type") or "").lower()
        if t in ("integer", "int") and (isinstance(v, bool) or not isinstance(v, int)):
            return False, f"Parameter '{k}' must be an integer, got {type(v).__name__} ({v!r})."
        elif t in ("float", "number") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return False, f"Parameter '{k}' must be a number, got {type(v).__name__} ({v!r})."
        elif t == "boolean" and not isinstance(v, bool):
            return False, f"Parameter '{k}' must be a boolean, got {type(v).__name__} ({v!r})."
        elif t == "array" and not isinstance(v, list):
            return False, f"Parameter '{k}' must be a JSON array/list, got {type(v).__name__} ({v!r})."
        elif t == "string" and not isinstance(v, str):
            return False, f"Parameter '{k}' must be a string, got {type(v).__name__} ({v!r})."
    return True, "ok"


def run_self_gate(model_name, model_path, extra_args, entries, base_cases_by_id):
    print(f"\n=== 3A Self-Gate: {model_name} ===", flush=True)
    proc, session = start_server(model_path, extra_args)
    t0 = time.time()
    try:
        gate_yes_pos = 0
        gate_no_irr = 0
        e2e_base = 0
        e2e_gated = 0
        flips_gain = 0
        flips_loss = 0
        per_case = []

        for idx, (cat, e) in enumerate(entries, 1):
            cid = e["id"]
            funcs_str = BFCL.render_funcs(e["function"])
            user_q = BFCL.last_user_content(e)
            msgs = [
                {"role": "system", "content": GATE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Available tools:\n{funcs_str}\n\nUser request:\n{user_q}\n\nCan one of these tools directly fulfill the request? Answer YES or NO."},
            ]
            r = session.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
                "messages": msgs, "max_tokens": 8, "temperature": 0.0,
                "repeat_penalty": 1.15, "repeat_last_n": 64,
            }, timeout=120).json()
            ans = (r["choices"][0]["message"].get("content") or "").strip()
            decision_yes = ans.upper().startswith("YES")

            bc = base_cases_by_id[cid]
            if cat != "irrelevance":
                base_ok = bool(bc["lenient"])
                if decision_yes:
                    gate_yes_pos += 1
                gated_ok = base_ok if decision_yes else False
            else:
                base_ok = bool(bc["refusal_ok"])
                if not decision_yes:
                    gate_no_irr += 1
                # При gate=NO запрос идёт без схемы тулов (10/10 чистых отказов в §5.5)
                gated_ok = True if (not decision_yes) else base_ok

            e2e_base += int(base_ok)
            e2e_gated += int(gated_ok)
            if gated_ok and not base_ok:
                flips_gain += 1
            elif base_ok and not gated_ok:
                flips_loss += 1

            per_case.append({
                "id": cid, "cat": cat, "gate_raw": ans[:30], "gate_yes": decision_yes,
                "base_ok": base_ok, "gated_ok": gated_ok,
            })
            if idx % 50 == 0 or idx == len(entries):
                print(f"  gate progress {idx}/{len(entries)} ({time.time()-t0:.0f}s)", flush=True)

        p_val = exact_mcnemar_p(flips_gain, flips_loss)
        n_pos = sum(1 for c, _ in entries if c != "irrelevance")
        n_irr = sum(1 for c, _ in entries if c == "irrelevance")
        # Разбивка по категориям
        cat_stats = {}
        for c_name in ("simple", "multiple", "irrelevance"):
            sub = [x for x in per_case if x["cat"] == c_name]
            cat_stats[c_name] = {
                "base": f"{sum(x['base_ok'] for x in sub)}/{len(sub)}",
                "gated": f"{sum(x['gated_ok'] for x in sub)}/{len(sub)}",
                "base_pct": round(100.0 * sum(x["base_ok"] for x in sub) / len(sub), 1),
                "gated_pct": round(100.0 * sum(x["gated_ok"] for x in sub) / len(sub), 1),
            }
        summary = {
            "gate_tpr_pos": f"{gate_yes_pos}/{n_pos} ({100.0*gate_yes_pos/n_pos:.1f}%)",
            "gate_tnr_irr": f"{gate_no_irr}/{n_irr} ({100.0*gate_no_irr/n_irr:.1f}%)",
            "total_base": f"{e2e_base}/200 ({e2e_base/2:.1f}%)",
            "total_gated": f"{e2e_gated}/200 ({e2e_gated/2:.1f}%)",
            "mcnemar_gain_loss": f"{flips_gain}:{flips_loss}",
            "mcnemar_p": p_val,
            "by_category": cat_stats,
            "wall_time_s": round(time.time() - t0, 1),
        }
        print(f"  RESULT {model_name}: {summary['total_base']} -> {summary['total_gated']} | TPR={summary['gate_tpr_pos']} TNR={summary['gate_tnr_irr']} | McNemar {flips_gain}:{flips_loss} p={p_val:.3e}", flush=True)
        return {"summary": summary, "cases": per_case}
    finally:
        B.stop_process(proc)


def run_validator_retry(model_name, model_path, extra_args, api_mode, pos_entries, answers, base_cases_by_id, bitnet_tok):
    print(f"\n=== 3B Schema-Validator + 1-Step Retry: {model_name} ===", flush=True)
    proc, session = start_server(model_path, extra_args)
    t0 = time.time()
    try:
        triggered = 0
        base_ok_cnt = 0
        after_ok_cnt = 0
        gain = 0
        loss = 0
        per_case = []

        for cat, e in pos_entries:
            cid = e["id"]
            bc = base_cases_by_id[cid]
            base_ok = bool(bc["lenient"])
            base_ok_cnt += int(base_ok)

            pass1_out = bc["out"]
            valid, err_msg = validate_against_schema(pass1_out, e["function"])

            if valid:
                after_ok = base_ok
                per_case.append({
                    "id": cid, "cat": cat, "retry_triggered": False,
                    "base_ok": base_ok, "after_ok": after_ok,
                })
                after_ok_cnt += int(after_ok)
                continue

            triggered += 1
            sys_prompt = BFCL.SYSTEM_PROMPT.format(funcs=BFCL.render_funcs(e["function"]))
            orig_msgs = list(e["question"][0])
            retry_msgs = orig_msgs + [
                {"role": "assistant", "content": pass1_out},
                {
                    "role": "user",
                    "content": (
                        f"Schema validation error on your previous output: {err_msg}\n"
                        "Fix the error and respond ONLY with the corrected JSON object "
                        "{\"name\": \"function_name\", \"parameters\": {...}}."
                    ),
                },
            ]
            if api_mode == "completion_bitnet_hf":
                prompt_str, stop_tokens = B.format_prompt(retry_msgs, sys_prompt, "bitnet")
                ids = bitnet_tok(prompt_str).input_ids
                r = session.post(f"http://127.0.0.1:{PORT}/completion", json={
                    "prompt": ids, "n_predict": 128, "temperature": 0.0,
                    "repeat_penalty": 1.15, "repeat_last_n": 64, "stop": stop_tokens,
                }, timeout=180).json()
                retry_out = (r.get("content") or "").strip()
            else:
                full_msgs = [{"role": "system", "content": sys_prompt}] + retry_msgs
                r = session.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
                    "messages": full_msgs, "max_tokens": 128, "temperature": 0.0,
                    "repeat_penalty": 1.15, "repeat_last_n": 64,
                }, timeout=180).json()
                retry_out = (r["choices"][0]["message"].get("content") or "").strip()

            call, _ = BFCL.parse_call(retry_out, allow_prose_fallback=True)
            _, _, after_ok, detail = B2B.eval_call_with_func_map(call, answers.get(cid, []), e["function"])
            after_ok = bool(after_ok)
            after_ok_cnt += int(after_ok)
            if after_ok and not base_ok:
                gain += 1
            elif base_ok and not after_ok:
                loss += 1

            per_case.append({
                "id": cid, "cat": cat, "retry_triggered": True,
                "validator_error": err_msg, "retry_out": retry_out[:220],
                "base_ok": base_ok, "after_ok": after_ok, "detail": detail,
            })

        p_val = exact_mcnemar_p(gain, loss)
        n_pos = len(pos_entries)
        summary = {
            "n_positive": n_pos,
            "retries_triggered": triggered,
            "base_lenient": f"{base_ok_cnt}/{n_pos} ({100.0*base_ok_cnt/n_pos:.1f}%)",
            "after_retry_lenient": f"{after_ok_cnt}/{n_pos} ({100.0*after_ok_cnt/n_pos:.1f}%)",
            "mcnemar_gain_loss": f"{gain}:{loss}",
            "mcnemar_p": p_val,
            "wall_time_s": round(time.time() - t0, 1),
        }
        print(f"  RESULT {model_name}: triggered={triggered}/{n_pos} | {summary['base_lenient']} -> {summary['after_retry_lenient']} | McNemar {gain}:{loss} p={p_val:.3e}", flush=True)
        return {"summary": summary, "cases": per_case}
    finally:
        B.stop_process(proc)


def main():
    with open(BASE_2B_JSON, encoding="utf-8") as f:
        base_2b = json.load(f)

    simple_q = B2B.load_jsonl(os.path.join(SCRATCH, "BFCL_v3_simple.json"), B2B.N_SIMPLE)
    simple_a = {r["id"]: r["ground_truth"] for r in B2B.load_jsonl(os.path.join(SCRATCH, "possible_answer", "BFCL_v3_simple.json"))}
    mult_q = B2B.load_jsonl(os.path.join(SCRATCH, "BFCL_v3_multiple.json"), B2B.N_MULTIPLE)
    mult_a = {r["id"]: r["ground_truth"] for r in B2B.load_jsonl(os.path.join(SCRATCH, "possible_answer", "BFCL_v3_multiple.json"))}
    irr_q = B2B.load_jsonl(os.path.join(SCRATCH, "BFCL_v3_irrelevance.json"), B2B.N_IRR)

    entries = [("simple", e) for e in simple_q] + [("multiple", e) for e in mult_q] + [("irrelevance", e) for e in irr_q]
    pos_entries = [("simple", e) for e in simple_q] + [("multiple", e) for e in mult_q]
    answers = {**simple_a, **mult_a}

    out = {
        "experiment": "3_agent_pipeline_router_and_retry_bfcl200",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provenance": {
            "base_2b_json_sha256": B.compute_sha256(BASE_2B_JSON),
            "server_sha256": B.compute_sha256(B.SERVER_RELU2),
        },
        "exp_3a_lexical_control": lexical_gate_control(entries),
        "exp_3a_self_gate": {},
        "exp_3b_schema_retry": {},
    }
    print("3A Lexical Control:", out["exp_3a_lexical_control"], flush=True)

    # 3A: Self-Gate on hypertriggering models
    for m_name, m_path, extra in [
        ("falcon_e_3b_i2_s", os.path.join(FALCON_DIR, "Falcon-E-3B-Instruct-i2_s.gguf"), ["--override-kv", "tokenizer.ggml.pre=str:falcon3"]),
        ("falcon3_3b_q4_k_m", os.path.join(FALCON_DIR, "Falcon3-3B-Instruct-q4_k_m.gguf"), []),
    ]:
        base_map = {c["id"]: c for c in base_2b["models"][m_name]["cases"]}
        out["exp_3a_self_gate"][m_name] = run_self_gate(m_name, m_path, extra, entries, base_map)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    # 3B: Schema-Validator + 1-Step Retry
    bitnet_tok = AutoTokenizer.from_pretrained(B.MODEL_BITNET_HF)
    for m_name, m_path, extra, api_mode in [
        ("bitnet_2b_i2_s_hf", B.MODEL_BITNET_GGUF, [], "completion_bitnet_hf"),
        ("falcon_e_3b_i2_s", os.path.join(FALCON_DIR, "Falcon-E-3B-Instruct-i2_s.gguf"), ["--override-kv", "tokenizer.ggml.pre=str:falcon3"], "chat_completions"),
    ]:
        base_map = {c["id"]: c for c in base_2b["models"][m_name]["cases"]}
        out["exp_3b_schema_retry"][m_name] = run_validator_retry(
            m_name, m_path, extra, api_mode, pos_entries, answers, base_map, bitnet_tok
        )
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nDONE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
