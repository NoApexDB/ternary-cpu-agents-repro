# Local AI Agents on 1.58-Bit Ternary LLMs: Inference Diagnostics, CPU Efficiency, and Lightweight Routing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25298301.svg)](https://doi.org/10.5281/zenodo.25298301)

Replication code, raw JSON artifacts, figures, and integrity manifests for the study on running autonomous tool-calling agents on consumer x86 CPUs using 1.58-bit ternary models (`BitNet-b1.58-2B-4T`, `Falcon-E 1B/3B`, `Falcon-E-1.2-3B-Exp`) compared against 4-bit dense `Q4_K_M` baselines (`Qwen2.5 1.5B/3B`, `Falcon3 1B/3B`).

*(The full manuscript `.docx` is maintained separately for journal/conference submission; this repository hosts the complete reproduction guide, raw experiment logs, and plots.)*

---

## Key Findings

1. **Root Cause of Tool-Calling Failure in `bitnet.cpp`:**
   - All 210 quantized tensors in `ggml-model-i2_s.gguf` match the HF checkpoint `{-1, 0, +1}` codes 100% (`paper_artifacts/all_210_tensors_weight_audit.json`).
   - Failure (`S2 = 0/15`) was caused by two unresolved upstream runtime/metadata bugs (quantitatively isolated on agentic tool calling via a 2×2 factorial design):
     - **Graph bug (`microsoft/BitNet` Issues #588, #602):** `3rdparty/llama.cpp/src/models/bitnet.cpp:133` hardcodes `LLM_FFN_SILU` instead of `LLM_FFN_RELU_SQR` (previously reported for perplexity degradation, still unpatched at `microsoft/BitNet` HEAD `0b341e582afb` on 2026-12-08; see `docs/UPSTREAM_ISSUE_v2.md` for tool-calling reproduction).
     - **Pre-tokenizer mismatch (`microsoft/BitNet` Issue #684):** `BitNet 2B` GGUF lacks `tokenizer.ggml.pre` (+39–43 tokens); official `Falcon-E 1B/3B` GGUFs crash on load with `unknown pre-tokenizer type: 'falcon_e'`, fixed via `--override-kv tokenizer.ggml.pre=str:falcon3` (20/20 exact HF token-ID parity).
   - Fixing both raises `BitNet 2B` valid JSON schemas from **0/15 to 14/15** (tokenization contribution: 5/15 → 14/15, exact McNemar *p* = 0.0039) and reproduces PyTorch FP32 (18/20 = 18/20 on the 30-case challenge set).

![2x2 Factorial Experiment](figures/fig1_factorial.png)

2. **Same-Family CPU Efficiency (8 Models, Quiet Consumer PC, `idle = 11.86–12.75 W`):**
   - At equal parameter class inside the Falcon family (`Falcon-E` vs `Falcon3`, 4 threads on AMD Ryzen 5 5500, 5 reps × 256 tokens), ternary models achieve **2.6–3.1× lower peak RAM**, **+56% to +114% faster decode**, and **1.76–1.95× lower net socket energy per token** (Welch *t* = −18.54…−18.90, *p* < 10⁻⁵) via **race-to-idle** at comparable socket load power (~29.6–37.2 W).
   - *Measurement note:* measurements were collected on a personal Windows 11 PC via Windows PDH (`\Energy Meter(RAPL_Package0_PKG)\Power`, 1 Hz, excluding DDR4), validating relative differences across 5-rep series rather than absolute laboratory wattage.

![Clean 8-Model RAPL Energy Benchmark](figures/fig6_clean_energy_8models.png)

3. **Blind External Holdout BFCL v3 (*n* = 200) and Lightweight Agent Scaffolding:**

| Model (out of the box) | Format | `simple` (80) | `multiple` (60) | `irrelevance` (60) | **Total (200)** |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-3B` | Dense `Q4_K_M` | 74 (92.5%) | 53 (88.3%) | 43 (71.7%) | **170 (85.0%)** |
| `Falcon-E-1.2-3B-Exp` | Ternary QAT (`TQ2_0`) | 59 (73.8%) | 39 (65.0%) | 53 (88.3%) | **151 (75.5%)** |
| `Falcon3-3B` | Dense `Q4_K_M` | 72 (90.0%) | 54 (90.0%) | 4 (6.7%) | 130 (65.0%) |
| `BitNet b1.58 2B` | Ternary `I2_S` (`ReLU²`+HF) | 37 (46.2%) | 33 (55.0%) | 57 (95.0%) | 127 (63.5%) |
| `Falcon-E-3B` | Ternary `I2_S` (`pre=falcon3`) | 50 (62.5%) | 28 (46.7%) | 18 (30.0%) | 96 (48.0%) |

   - **Two-pass Self-Gate (0 extra RAM):** `Falcon3-3B` 65.0% → **88.5%** (47:0, *p* = 1.42 × 10⁻¹⁴, TPR 99.3%); `Falcon-E-3B` 48.0% → **59.0%** (38:16, *p* = 0.0038, with conservative TPR 72.9%).
   - **Generic Schema Validator + 1 Retry:** zero regressions (`BitNet 2B` 5:0, *p* = 0.0625; `Falcon-E-3B` 6:0, *p* = 0.0313), fixing only +3.6…+4.3 pp — ~90% of residual errors are semantic and require QAT fine-tuning (see companion repository `ternary-qat-agents-repro`).

![Self-Gate and Schema Retry](figures/fig7_self_gate_and_retry.png)

---

## Step-by-Step Reproduction Guide

### 1. Build the Fixed `bitnet.cpp` Engine
```bash
git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet
git checkout 0b341e582afbf9e1011f24744b554c96a3477eb5
git submodule update --init --recursive
# Patch 3rdparty/llama.cpp/src/models/bitnet.cpp line 133:
#   LLM_FFN_SILU -> LLM_FFN_RELU_SQR
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server
```

### 2. Run the Local Server
```bash
# BitNet 2B
./build/bin/llama-server -m BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -t 4 -c 2048 --port 8080

# Falcon-E 1B / 3B (required pre-tokenizer override on bitnet.cpp 390c3077)
./build/bin/llama-server -m Falcon-E-3B-Instruct-i2_s.gguf -t 4 -c 2048 --port 8080 --override-kv tokenizer.ggml.pre=str:falcon3
```

### 3. Run Benchmarks
```bash
# 2x2 factorial (20 canonical & 30 challenge cases)
python runners/run_2x2_factorial_benchmark.py
python runners/run_heldout_factorial_benchmark.py

# Same-family Falcon-E vs Falcon3 benchmark
python runners/benchmark_falcon_family.py

# Blind BFCL v3 (n=200) and Self-Gate / schema retry
python runners/bfcl_extended_2b.py
python runners/agent_pipeline_step3.py

# Quiet-system 8-model RAPL energy benchmark (Windows PDH)
python runners/energy_clean_same_family_2c.py
```

### 4. Verify Artifact Integrity
All hosted files are stored without line-ending normalization (`.gitattributes: * -text`) and indexed in `SHA256_MANIFEST.json`.
```bash
python -c "import hashlib,json; m=json.load(open('SHA256_MANIFEST.json')); ok=sum(hashlib.sha256(open(e['path'],'rb').read()).hexdigest()==e['sha256'] for e in m['files']); print(f'{ok}/{m["count"]} files SHA-256 verified')"
```

---

## Repository Layout
- `figures/` — 5 publication PNG figures (`fig1`, `fig3`, `fig5`, `fig6`, `fig7`).
- `paper_artifacts/` — raw JSON benchmark outputs, weight/tokenizer audits, and patched `bitnet.cpp`.
- `runners/` — evaluation, benchmarking, and telemetry scripts.
- `data/` — canonical (20) and challenge (30) test suites.
- `docs/` — upstream bug reproduction report (`UPSTREAM_ISSUE_v2.md`).
- `SHA256_MANIFEST.json` — byte-exact SHA-256 checksums for all files.
