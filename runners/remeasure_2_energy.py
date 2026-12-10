# -*- coding: utf-8 -*-
"""Тихий перезамер ровно 2 проблемных моделей (falcon_e_3b_i2_s, bitnet_2b_i2_s) с контролем idle <= 13.5 Вт."""
import json
import os
import shutil
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"C:\ai_models")
import energy_clean_same_family_2c as E

TARGET_NAMES = ["falcon_e_3b_i2_s", "bitnet_2b_i2_s"]


def main():
    assert os.path.exists(E.OUT_JSON), f"Missing {E.OUT_JSON}"
    bak = E.OUT_JSON + f".backup_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(E.OUT_JSON, bak)
    print("Backup created:", bak, flush=True)

    data = json.load(open(E.OUT_JSON, encoding="utf-8"))
    cfg_map = {c["name"]: c for c in E.CONFIGS}

    for name in TARGET_NAMES:
        cfg = cfg_map[name]
        best = None
        for attempt in range(1, 4):
            print(f"\n=== Re-measuring {name} (attempt {attempt}/3) ===", flush=True)
            time.sleep(3.0)
            res = E.measure_model(cfg)
            print(
                f"  -> idle_pre={res['idle_pre_w']}W idle_post={res['idle_post_w']}W idle_all={res['idle_all_w']}W | "
                f"load={res['load_w_mean']}W | dec={res['decode_tps_mean']} t/s | "
                f"gross={res['gross_mj_tok_mean']}±{res['gross_mj_tok_stdev']} | "
                f"net={res['net_mj_tok_mean']}±{res['net_mj_tok_stdev']}",
                flush=True,
            )
            if best is None or res["idle_all_w"] < best["idle_all_w"]:
                best = res
            if res["idle_all_w"] <= 13.5 and res["idle_pre_w"] <= 14.0:
                break
            print("  [WARN] idle spike detected, waiting 8s before retry...", flush=True)
            time.sleep(8.0)
        data["models"][name] = best

    # Пересчёт парных статистик Уэлча, если есть функция в E
    if hasattr(E, "compute_comparisons"):
        data["comparisons"] = E.compute_comparisons(data["models"])

    with open(E.OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("\n=== UPDATED 8-MODEL ENERGY SUMMARY ===")
    for c in E.CONFIGS:
        m = data["models"][c["name"]]
        print(
            f"{c['name']:24s} | idle={m['idle_all_w']:5.2f}W | load={m['load_w_mean']:5.2f}W | "
            f"dec={m['decode_tps_mean']:5.2f} t/s | gross={m['gross_mj_tok_mean']:6.1f}±{m['gross_mj_tok_stdev']:4.1f} | "
            f"net={m['net_mj_tok_mean']:6.1f}±{m['net_mj_tok_stdev']:4.1f}"
        )


if __name__ == "__main__":
    main()
