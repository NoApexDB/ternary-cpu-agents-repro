# [Bug]: FFN activation mismatch in `bitnet.cpp` (`LLM_FFN_SILU` instead of `LLM_FFN_RELU_SQR`) breaks tool calling and structured generation in BitNet-b1.58-2B-4T

## Description

> **Related upstream issues:** `microsoft/BitNet` **#588** and **#602** previously reported perplexity degradation (~99.8 vs. ~17.1) from the `LLM_FFN_SILU` vs. `LLM_FFN_RELU_SQR` mismatch, and **#684** reported the missing `tokenizer.ggml.pre` key in the official `BitNet-b1.58-2B-4T` GGUF. Both defects remain unresolved on `origin/main` (`0b341e582afb`). This report provides a controlled, SHA-256-verified tool-calling reproduction (0/10 → 10/10 valid JSON schemas) under aligned HF token IDs.

In `microsoft/BitNet`, the C++ computational graph for BitNet architecture in `3rdparty/llama.cpp/src/models/bitnet.cpp` (line 133) configures gated FFN activation as `LLM_FFN_SILU`:

```cpp
// 3rdparty/llama.cpp/src/models/bitnet.cpp:133
cur = llm_build_ffn(ctx0, lctx, cur,
        model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        NULL,                      NULL, NULL,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
```

However, the official model architecture and configuration for `microsoft/BitNet-b1.58-2B-4T` on Hugging Face explicitly defines:
```json
"hidden_act": "relu2"
```

Because the trained weights correspond to squared ReLU activation ($\text{ReLU}^2(x) = (\max(0, x))^2$) rather than Swish/SiLU ($x \cdot \sigma(x)$), executing inference with the `LLM_FFN_SILU` graph introduces severe intermediate activation distortion. In structured generation tasks (such as JSON tool calling), this causes generation breakdown: the model fails to output valid parameter schemas, hallucinates keys, or degenerates into looping prompt fragments.

Changing this single token to `LLM_FFN_RELU_SQR` immediately restores structured JSON tool calling from **0/10 (0%) to 10/10 (100%)** on identical tokenized inputs under greedy decoding ($T=0.0$).

---

## Environment

- **Repository:** `microsoft/BitNet`
- **Upstream Commit:** `0b341e582afbf9e1011f24744b554c96a3477eb5` (HEAD of `origin/main`)
- **Submodule `3rdparty/llama.cpp` Commit:** `390c307752ab78fd8189f359d6954c9ba1be74af`
- **Model:** `microsoft/BitNet-b1.58-2B-4T` (quantized to `I2_S` GGUF, SHA-256: `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`)
- **Platform:** Windows 11 x86_64, AMD Ryzen 5 5500 (4 threads), MSVC 19 / LLVM Clang / Ninja
- **Inference Flags:** `-t 4 -c 2048 --temp 0.0 --repeat-penalty 1.15 --repeat-last-n 64`

---

## Steps to Reproduce

1. Clone `microsoft/BitNet` at commit `0b341e5` with submodules.
2. Build `llama-server` without modifications (`build/bin/llama-server.exe`).
3. Convert or load `BitNet-b1.58-2B-4T` in `I2_S` format.
4. Run inference on canonical tool calling queries using aligned Hugging Face token IDs (to rule out tokenization artifacts).
5. Edit line 133 of `3rdparty/llama.cpp/src/models/bitnet.cpp`:
   ```diff
   - LLM_FFN_SILU, LLM_FFN_PAR, il);
   + LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
   ```
6. Rebuild `llama-server` and rerun the exact same benchmark inputs.

---

## Empirical Benchmark Results (10 Canonical Cases, Greedy T=0.0)

| Case ID | Task Category | Expected Tool | Upstream SiLU (`LLM_FFN_SILU`) | Fixed ReLU² (`LLM_FFN_RELU_SQR`) |
|:---:|:---|:---|:---:|:---:|
| 1 | Weather lookup | `get_current_weather` | FAIL (schema invalid, dummy keys) | **PASS** (valid JSON schema & arguments) |
| 2 | Multi-turn Weather | `get_current_weather` | FAIL (schema invalid) | **PASS** (valid JSON schema & arguments) |
| 3 | Web Search | `web_search` | FAIL (schema invalid) | **PASS** (valid JSON schema & arguments) |
| 4 | Entity Search | `web_search` | FAIL (schema invalid) | **PASS** (valid JSON schema & arguments) |
| 5 | Python Math | `python_interpreter` | FAIL (schema invalid, loops) | **PASS** (valid JSON schema & syntax) |
| 6 | Python Fibonacci | `python_interpreter` | FAIL (schema invalid, loops) | **PASS** (valid JSON schema & syntax) |
| 7 | File Read | `file_read` | FAIL (schema invalid) | **PASS** (valid JSON schema & arguments) |
| 8 | File Inspection | `file_read` | FAIL (schema invalid) | **PASS** (valid JSON schema & arguments) |
| 9 | SQLite Count | `query_database` | FAIL (prompt echo) | **PASS** (valid SQL query & execution) |
| 10 | SQLite Filter | `query_database` | FAIL (prompt echo) | **PASS** (valid SQL query & execution) |
| **Total** | **Valid Schema (S2)** | | **0/10 (0.0%)** | **10/10 (100.0%)** |

### Response Example (Case 1: "What is the weather in Tokyo?")

- **Upstream SiLU output:**
  ```text
  {"tool": "weather", "parameters": {"param1": "value1"}}
  {"tool": "weather", "parameters": {"param1": "value1"}
  The weather in Tokyo is sunny...
  ```
  *(Model outputs non-existent tool name `weather`, fabricated placeholder parameters `param1`, and loops until token limit).*

- **Fixed ReLU² output:**
  ```json
  {"tool": "get_current_weather", "parameters": {"location": "Tokyo"}}
  ```
  *(Clean, valid, registered tool schema matching exact specifications).*

---

## Suggested Fix

In `3rdparty/llama.cpp/src/models/bitnet.cpp`, replace `LLM_FFN_SILU` with `LLM_FFN_RELU_SQR` on line 133:

```diff
diff --git a/src/models/bitnet.cpp b/src/models/bitnet.cpp
index 985c8d6fc..ec5dc3a6b 100644
--- a/src/models/bitnet.cpp
+++ b/src/models/bitnet.cpp
@@ -130,7 +130,7 @@ llama_model_bitnet::graph::graph(const llama_model & model, const llm_graph_para
                 model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                 NULL,                      NULL, NULL,
                 NULL,
-                LLM_FFN_SILU, LLM_FFN_PAR, il);
+                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
         cb(cur, "ffn_sub_out", il);
 
         cur = build_norm(cur,
```

Full reproducible benchmark JSON artifact: `upstream_silu_relu2_repro.json` (SHA-256 verified).


---

## Re-verification & Public Reproducibility Package (2026-12-08)

- **Re-verified on 2026-12-08:** `origin/main` `HEAD` is still `0b341e582afbf9e1011f24744b554c96a3477eb5`, and `3rdparty/llama.cpp/src/models/bitnet.cpp:133` still uses `LLM_FFN_SILU`.
- **Full reproduction package (SHA-256 manifest, scripts, pre/post-fix binaries, and raw JSON artifacts):** https://github.com/NoApexDB/bitnet-toolcalling-repro (tag `v1.0-submission`).
- **Related secondary note (ecosystem compatibility):** Official TII ternary GGUFs (`tiiuae/Falcon-E-1B-Instruct-GGUF` and `tiiuae/Falcon-E-3B-Instruct-GGUF`) fail to load on the pinned `llama.cpp` submodule (`390c3077`) with `unknown pre-tokenizer type: 'falcon_e'`. Passing `--override-kv tokenizer.ggml.pre=str:falcon3` resolves loading and yields 20/20 exact token ID parity against Hugging Face `AutoTokenizer`.
