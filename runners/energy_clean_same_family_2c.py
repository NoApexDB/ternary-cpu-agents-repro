# -*- coding: utf-8 -*-
"""
Experiment 2C: Clean-system fixed-budget socket energy benchmark across 8 models
(both same-family Falcon-E vs Falcon3 1B/3B AND BitNet 2B vs Qwen2.5 1.5B/3B).

Protocol:
  - Quiet system (noisy tray apps closed)
  - Identical binary (llama-server-relu2.exe), -t 4, -c 2048
  - 1 short warmup request (16 tok) to fault model pages into RAM
  - 10s quiet idle window BEFORE reps + 5s idle AFTER reps (1 Hz PDH RAPL_Package0_PKG)
  - 5 reps x exactly 256 generated tokens (ignore_eos=True, cache_prompt=False, T=0.0)
  - Exact timestamp-aligned energy integration per rep -> gross mJ/tok & net mJ/tok (mean +- stdev)
  - Saves incrementally to C:\ai_models\paper_artifacts\energy_clean_same_family_2c.json
"""
import csv
import datetime
import json
import math
import os
import statistics
import subprocess
import sys
import time

import psutil
import requests

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\ai_models")

import benchmark_postfix_symmetric as B

PORT = 8095
FALCON_DIR = r"C:\ai_models\falcon_models"
OUT_JSON = r"C:\ai_models\paper_artifacts\energy_clean_same_family_2c.json"
TEMP_CSV = r"C:\ai_models\rapl_clean_2c_tmp.csv"

REPS = 5
N_PREDICT = 256
PROMPT_STR = (
    "System: You are a helpful AI assistant.\n"
    "User: Расскажи подробно о столице Франции: история, архитектура, культура и наука.\n"
    "Assistant: "
)

CONFIGS = [
    {"name": "falcon_e_1b_i2_s",      "family": "ternary",     "size": "1B",   "path": os.path.join(FALCON_DIR, "Falcon-E-1B-Instruct-i2_s.gguf"),      "extra": ["--override-kv", "tokenizer.ggml.pre=str:falcon3"]},
    {"name": "falcon3_1b_q4_k_m",     "family": "dense",       "size": "1B",   "path": os.path.join(FALCON_DIR, "Falcon3-1B-Instruct-q4_k_m.gguf"),     "extra": []},
    {"name": "falcon_e_3b_i2_s",      "family": "ternary",     "size": "3B",   "path": os.path.join(FALCON_DIR, "Falcon-E-3B-Instruct-i2_s.gguf"),      "extra": ["--override-kv", "tokenizer.ggml.pre=str:falcon3"]},
    {"name": "falcon_e_3b_exp_tq2_0", "family": "ternary_qat", "size": "3B",   "path": os.path.join(FALCON_DIR, "Falcon-E-3B-Chat-Exp-TQ2_0.gguf"),     "extra": []},
    {"name": "falcon3_3b_q4_k_m",     "family": "dense",       "size": "3B",   "path": os.path.join(FALCON_DIR, "Falcon3-3B-Instruct-q4_k_m.gguf"),     "extra": []},
    {"name": "bitnet_2b_i2_s",        "family": "ternary",     "size": "2B",   "path": B.MODEL_BITNET_GGUF,                                             "extra": []},
    {"name": "qwen2.5_1.5b_q4_k_m",   "family": "dense",       "size": "1.5B", "path": B.MODEL_QWEN15,                                                  "extra": []},
    {"name": "qwen2.5_3b_q4_k_m",     "family": "dense",       "size": "3B",   "path": B.MODEL_QWEN3,                                                   "extra": []},
]


def start_server(model_path, extra_args):
    if B.is_port_in_use(PORT):
        raise RuntimeError(f"Port {PORT} busy")
    cmd = [B.SERVER_RELU2, "-m", model_path, "--host", "127.0.0.1", "--port", str(PORT), "-t", "4", "-c", "2048"] + list(extra_args)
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
    raise RuntimeError("Server startup timeout")


def parse_pdh_csv(path):
    """Возвращает список (epoch_ts, power_watts)."""
    samples = []
    if not os.path.exists(path):
        return samples
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            ts_str, val_str = row[0].strip(), row[1].strip()
            try:
                dt = datetime.datetime.strptime(ts_str, "%m/%d/%Y %H:%M:%S.%f")
                w = float(val_str.replace(",", ".")) / 1000.0
                samples.append((dt.timestamp(), w))
            except Exception:
                pass
    return samples


def slice_power(samples, t_start, t_end):
    vals = [w for ts, w in samples if t_start <= ts <= t_end]
    if not vals:
        # fallback: nearest samples
        vals = [w for ts, w in samples if (t_start - 1.0) <= ts <= (t_end + 1.0)]
    return vals


def measure_model(cfg):
    proc, session = start_server(cfg["path"], cfg["extra"])
    ps_proc = psutil.Process(proc.pid)
    try:
        # Warmup so model pages are faulted in
        session.post(f"http://127.0.0.1:{PORT}/completion", json={
            "prompt": PROMPT_STR, "n_predict": 16, "temperature": 0.0,
            "cache_prompt": False, "ignore_eos": True,
        }, timeout=120)
        peak_ram_mb = round(ps_proc.memory_info().rss / (1024 * 1024), 1)
        time.sleep(2.0)

        if os.path.exists(TEMP_CSV):
            os.remove(TEMP_CSV)
        tp = subprocess.Popen(
            ["typeperf", r"\Energy Meter(RAPL_Package0_PKG)\Power", "-si", "1", "-o", TEMP_CSV, "-y"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(2.0)

        # Pre-idle 10s
        t_idle1_s = time.time()
        time.sleep(10.0)
        t_idle1_e = time.time()

        rep_windows = []
        for rep in range(1, REPS + 1):
            t0 = time.time()
            r = session.post(f"http://127.0.0.1:{PORT}/completion", json={
                "prompt": PROMPT_STR, "n_predict": N_PREDICT, "temperature": 0.0,
                "repeat_penalty": 1.15, "repeat_last_n": 64,
                "cache_prompt": False, "ignore_eos": True,
            }, timeout=240).json()
            t1 = time.time()
            rss_now = round(ps_proc.memory_info().rss / (1024 * 1024), 1)
            if rss_now > peak_ram_mb:
                peak_ram_mb = rss_now
            tm = r.get("timings", {})
            rep_windows.append({
                "rep": rep, "t0": t0, "t1": t1, "wall_s": round(t1 - t0, 3),
                "prompt_n": tm.get("prompt_n", 0),
                "predicted_n": tm.get("predicted_n", 0),
                "decode_tps": round(tm.get("predicted_per_second", 0.0), 2),
                "prefill_tps": round(tm.get("prompt_per_second", 0.0), 1),
            })
            time.sleep(2.0)

        # Post-idle 5s
        t_idle2_s = time.time()
        time.sleep(5.0)
        t_idle2_e = time.time()

        tp.terminate()
        try:
            tp.wait(timeout=5)
        except Exception:
            tp.kill()
        time.sleep(0.5)
    finally:
        B.stop_process(proc)

    samples = parse_pdh_csv(TEMP_CSV)
    idle_pre = slice_power(samples, t_idle1_s, t_idle1_e)
    idle_post = slice_power(samples, t_idle2_s, t_idle2_e)
    p_idle_pre = statistics.mean(idle_pre) if idle_pre else 0.0
    p_idle_post = statistics.mean(idle_post) if idle_post else 0.0
    p_idle_all = statistics.mean(idle_pre + idle_post) if (idle_pre or idle_post) else 0.0

    reps_out = []
    for rw in rep_windows:
        load_w = slice_power(samples, rw["t0"], rw["t1"])
        mean_w = statistics.mean(load_w) if load_w else 0.0
        gross_j = mean_w * rw["wall_s"]
        net_j = max(0.0, (mean_w - p_idle_all) * rw["wall_s"])
        n_tok = rw["predicted_n"] or N_PREDICT
        reps_out.append({
            "rep": rw["rep"],
            "wall_s": rw["wall_s"],
            "predicted_n": n_tok,
            "decode_tps": rw["decode_tps"],
            "prefill_tps": rw["prefill_tps"],
            "mean_load_w": round(mean_w, 2),
            "n_power_samples": len(load_w),
            "gross_j": round(gross_j, 2),
            "net_j": round(net_j, 2),
            "gross_mj_per_tok": round(gross_j / n_tok * 1000.0, 1),
            "net_mj_per_tok": round(net_j / n_tok * 1000.0, 1),
        })

    net_vals = [x["net_mj_per_tok"] for x in reps_out]
    gross_vals = [x["gross_mj_per_tok"] for x in reps_out]
    dec_vals = [x["decode_tps"] for x in reps_out]
    load_vals = [x["mean_load_w"] for x in reps_out]

    return {
        "family": cfg["family"],
        "size": cfg["size"],
        "model_sha256": B.compute_sha256(cfg["path"]),
        "peak_ram_mb": peak_ram_mb,
        "idle_pre_w": round(p_idle_pre, 2),
        "idle_post_w": round(p_idle_post, 2),
        "idle_all_w": round(p_idle_all, 2),
        "idle_stdev_w": round(statistics.stdev(idle_pre + idle_post), 2) if len(idle_pre + idle_post) > 1 else 0.0,
        "load_w_mean": round(statistics.mean(load_vals), 2),
        "decode_tps_mean": round(statistics.mean(dec_vals), 2),
        "decode_tps_stdev": round(statistics.stdev(dec_vals), 2),
        "gross_mj_tok_mean": round(statistics.mean(gross_vals), 1),
        "gross_mj_tok_stdev": round(statistics.stdev(gross_vals), 1),
        "net_mj_tok_mean": round(statistics.mean(net_vals), 1),
        "net_mj_tok_stdev": round(statistics.stdev(net_vals), 1),
        "reps": reps_out,
    }


def main():
    out = {
        "experiment": "2C_clean_fixed_budget_energy_8models",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "protocol": {
            "counter": r"\Energy Meter(RAPL_Package0_PKG)\Power",
            "sampling_hz": 1,
            "reps": REPS,
            "n_predict": N_PREDICT,
            "cache_prompt": False,
            "ignore_eos": True,
            "threads": 4,
            "ctx": 2048,
            "server_sha256": B.compute_sha256(B.SERVER_RELU2),
        },
        "models": {},
    }

    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"=== Measuring {name} ===", flush=True)
        res = measure_model(cfg)
        out["models"][name] = res
        print(
            f"  idle={res['idle_all_w']}±{res['idle_stdev_w']}W | load={res['load_w_mean']}W | "
            f"dec={res['decode_tps_mean']}±{res['decode_tps_stdev']} t/s | "
            f"gross={res['gross_mj_tok_mean']}±{res['gross_mj_tok_stdev']} mJ/tok | "
            f"net={res['net_mj_tok_mean']}±{res['net_mj_tok_stdev']} mJ/tok",
            flush=True,
        )
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nDONE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
