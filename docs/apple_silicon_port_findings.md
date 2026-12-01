# Apple Silicon port: measurements and decisions

> **Note.** This report describes the measured Apple Silicon port, when section 5 used Kai and D3 ran in a vllm-metal server. Section 5 now uses the official D3 nano in the notebook kernel. The Kai and D3-server numbers below are kept as a record. D3 lite (`vllm-sr/d3-lite`, BF16) in the kernel on MPS, both full test sets, with the PyTorch reference kernels of `transformers`: spam 0.765, routing 0.828; p50 270 ms and 859 ms per item; 9.2 minutes in total; 1.7 GB after loading and 2.9 GB at the peak.

This file records what was measured when the workshop notebook was ported from a Colab T4 GPU to an Apple Silicon Mac, and why each setting was chosen.

- Date: 2026-11-30.
- Machine: MacBook Pro, M5 Pro, 24 GB of unified memory, macOS 26.7.
- Libraries: Python 3.13, `torch` 2.15.0 (MPS, the PyTorch GPU backend on a Mac), `transformers` 5.24.0, `vllm` 0.34.0 with the `vllm-metal` 0.34.0 plugin (MLX 0.32.4).
- Tasks: spam (400 test emails, `max_len=512`) and routing (500 test messages, 21 options, `max_len=64`).
- Goals, in this order: low memory, then speed. Limits: each experiment under 15 minutes, all experiments within 50-60 minutes, no swap.

"MPS driver memory" below is `torch.mps.driver_allocated_memory()`. It includes the buffers that the allocator keeps in its cache.

## 1. Final result: the full notebook on the Mac

`RUN_MODE = "full"`, full test sets, one run.

| Step | Time | Accuracy on the Mac | T4 reference accuracy |
|---|---|---|---|
| ModernBERT label curve, routing (k = 8 / 16 / 32 / 64 / 150) | 26 / 39 / 60 / 84 / 128 s | 0.578 / 0.716 / 0.804 / 0.826 / 0.876 | 0.866 at k=150 |
| ModernBERT on spam | 228 s | 0.925 | 0.930 |
| Kai, both test sets and 300 validation items | 280 s | spam 0.848, routing 0.722 | spam 0.855, routing 0.720 |
| Kai, two robustness probes | 38 s and 31 s | - | - |
| D3 nano, both test sets | 108 s | spam 0.805, routing 0.822 | not measured |

- All model steps together: about 18 minutes.
- Peak memory of the notebook kernel: 9.3 GB. The D3 server adds about 5 GB while it runs.
- Swap use did not grow during the run.
- This run was made before Qwen3.5 was added to the Mac path. Section 8 has the Qwen3.5 results.

Batch-1 latency (p50) on the Mac against the T4 reference:

| Model | Spam, Mac | Spam, T4 | Routing, Mac | Routing, T4 |
|---|---|---|---|---|
| ModernBERT (fine-tuned) | 16.5 ms | 25.0 ms | 7.4 ms | 21.5 ms |
| Kai 0.6B | 65 ms | 183 ms | 314 ms | 772 ms |
| D3 nano 2.2B (8-bit) | 55 ms | not measured | 165 ms | not measured |

## 2. ModernBERT: dtype

20 training steps on spam, batch 16, `max_len=512`.

| dtype | Seconds per step | MPS driver memory peak |
|---|---|---|
| bf16 autocast | 2.54 | 22.6 GB |
| fp32 | 1.45 | 17.3 GB |

Decision: fp32 on MPS. bf16 autocast is slower and needs more memory there. The T4 path keeps fp16 autocast with gradient scaling.

## 3. ModernBERT: memory settings on MPS

The MPS allocator keeps a buffer for every batch shape. Spam batches have many different padded lengths, so the cache grows to many times the memory that the model really needs. Three settings bound it:

- micro-batches with gradient accumulation (the effective batch size stays 16),
- padding to length buckets (`pad_to_multiple_of`), so that only a few batch shapes exist,
- clearing the cache after each micro-batch (`torch.mps.empty_cache()`).

Spam, fp32, effective batch 16, 20-40 training steps:

| Micro-batch | Padding bucket | Cache clearing | Seconds per step | MPS driver memory peak |
|---|---|---|---|---|
| 16 | none | yes | 1.43 | 16.1 GB |
| 8 | none | yes | 1.38 | 11.8 GB |
| 4 | none | yes | 1.28 | 8.6 GB |
| 4 | none | no | 1.13 | 13.2 GB |
| 4 | 64 | no | 1.15 | 10.0 GB |
| 4 | 128 | no | 1.25 | 8.8 GB |
| 4 | 128 | yes | 1.39 | 7.5 GB |
| 2 | 128 | yes | 1.33 | 5.4 GB |
| 4 | 512 (fixed length) | yes | 1.60 | 6.5 GB |

Decision for long inputs (`max_len` above 128): micro-batch 2, bucket 128, cache clearing. This is the lowest memory at about the same speed.

The same settings must not be used for short inputs. Routing has `max_len=64`:

| Routing step | Full batches, no cache clearing | Micro-batch 2 with cache clearing |
|---|---|---|
| k = 8 / 16 / 32 / 64 / 150 | 26 / 39 / 60 / 84 / 128 s | 82 / 128 / 197 / 296 / 473 s |
| Label curve in total | 5.6 min | 19.6 min |

Decision: `get_micro_batch_size()` and `get_padding_bucket()` in `gpu.py` switch the settings on only for long inputs on MPS. On CUDA they change nothing, so the T4 path is numerically the same as before.

Whole-notebook kernel peak for the three variants: 14.0 GB (micro-batch 4, no other setting), 6.3 GB (all settings for all inputs, too slow), 9.3 GB (final: settings for long inputs only).

## 4. Kai: device

`vllm-sr/Decision-2.0-Kai-0.6B`, 40 items per task. The accuracy is identical on both devices.

| Device | p50 spam | p50 routing | Memory |
|---|---|---|---|
| `mps` | 80 ms | 317 ms | 2.8 GB MPS driver memory |
| `cpu` (fp32) | 323 ms | 1165 ms | 3.8 GB process peak |

Decision: `device="mps"`. The remote code of Kai accepts it, although its documentation names only CUDA and CPU.

## 5. D3: engine, weights and server memory

D3 (Decision 3.0) is a Qwen3.5 backbone with a readout layer. `vllm-metal` runs it on MLX and serves it at `/v1/systemone`. A `choice` question returns one probability per option, like Kai.

No FP8 or MXFP4 build of a D3 model with 1-4B parameters was found on the Hugging Face Hub. The publisher ships quantized builds only for its 26B models.

Full test sets, server with a 256 MB cache:

| Build | Loads in `vllm-metal` | Spam accuracy | Routing accuracy | p50 spam / routing | Engine memory |
|---|---|---|---|---|---|
| `vllm-sr/d3-nano` (BF16, official) | yes | 0.807 | 0.826 | 50 / 156 ms | 5.3 GB |
| `Jundot/d3-nano-oQ8e` (MLX 8-bit, third party) | yes | 0.805 | 0.822 | 52 / 166 ms | 3.9 GB |
| `thoddnn/d3-nano-q4` (MLX 4-bit, third party) | no ("No safetensors found") | - | - | - | - |

- The API server process adds about 1.1 GB to the engine memory.
- The longest request has 1,194 tokens. The limit of `vllm-metal` for D3 is 2,048 tokens.
- Decision: the 8-bit build is the default (`D3_REPO` in `config.py`, pinned to a commit). It saves 1.4 GB at the same accuracy. To use the official build, change `D3_REPO` and its revision.

Server cache: with the default settings the engine process grew to 17 GB (4.3 GB of weights and a 12 GB cache pool). D3 needs no cache between requests. `scripts/serve_d3.py` therefore sets `--kv-cache-memory-bytes` to 256 MB and `--max-num-seqs 1`. Speed and accuracy did not change.

## 6. Quantized formats on MLX

Read from the installed `mlx-lm` and `vllm-metal` code, not measured:

- MXFP4, MXFP8, NVFP4 and AWQ weights stay packed in memory.
- FP8 with 32x32 blocks and power-of-two scales is loaded as MXFP8 and stays packed.
- Qwen-style FP8 (128x128 blocks) is converted to bf16 at load time. It saves disk space, not memory.

## 7. Notes from the colleague's control package

A colleague provided the data splits, result tables and research code of the T4 runs. Points that matter for the Mac path:

- Qwen3.5-4B is measured on the T4: routing accuracy 0.752, spam accuracy 0.850. The two `Qwen3.5 (zero-shot)` rows of `reference_results.csv` are still placeholders.
- Laya (421M) was fine-tuned and evaluated on a Mac (MPS, fp32). Zero-shot, it is the best spam model (0.968) and a poor router (0.288). It is not in the notebook code. Section 10 measures it again: the 0.288 comes from a wider option budget than the default.
- The package marks ModernBERT and Kai as "unverified off CUDA". Sections 2-4 above close this gap.
- The package contains the exact data splits. They can remove the known spam md5 difference outside Colab.

## 8. Qwen3.5-4B in MXFP4 and MXFP8

### 8.1 Builds, measured with mlx-lm in one process

This is a measurement with `mlx-lm` 0.32 (the engine inside `vllm-metal`), in one process, with the same prompts as the notebook (reference prompt, thinking off). It reads the next-token logits of the option letters, one item per forward pass, on the full test sets.

| Build | Spam accuracy (400) | Routing accuracy (500) | p50 spam / routing | Time for both sets | Peak MLX memory |
|---|---|---|---|---|---|
| `mlx-community/Qwen3.5-4B-mxfp4` | 0.930 | 0.700 | 122 / 406 ms | 4.9 min | 3.7 GB |
| `mlx-community/Qwen3.5-4B-mxfp8` | 0.897 | 0.758 | 138 / 444 ms | 5.1 min | 5.7 GB |
| `Qwen/Qwen3.5-4B`, fp16 on the T4 (reference) | 0.850 | 0.752 | 230 / 810 ms per item in batches of 4 | about 11 min | 8.5 GB |

- Both builds fit the memory and the 15-minute limit.
- MXFP8 reproduces the T4 routing accuracy (0.758 against 0.752). MXFP4 loses about 6 points on routing (0.700).
- On spam, both builds score higher than the T4 run. The spam test set has only 40 spam emails, so these differences are within the noise.
- On routing, D3 nano (0.822 at 3.9 GB, 165 ms) is better than both Qwen builds.
- System swap use grew by about 1 GB during this measurement (3.7 GB to 4.7 GB). The 4.5 GB download of the MXFP8 weights ran at the same time, so the cause is not clear.

### 8.2 Two ways to run it: vllm-metal server or mlx-lm in the kernel

MXFP8 build, first 100 items per task:

| Path | Routing accuracy | p50 routing | p50 spam | Memory |
|---|---|---|---|---|
| `mlx-lm` in the notebook kernel | 0.758 (full set) | 444 ms | 138 ms | 5.7 GB |
| `vllm-metal` server | 0.760 | 68 ms | 134 ms | 7.1 GB engine (7.8 GB peak) plus about 1.1 GB API server |

- The server is about 6 times faster on routing because of its prefix cache. All routing prompts share their first 4,733 characters (the question and the 21 options, 98% of a median prompt), so the server computes only the end of each prompt. Spam prompts share 33%, so the server is not faster there. The server log showed a prefix-cache hit rate of up to 65%.
- The gain depends on the prompt order: the options must come before the item text.
- The server returns at most 20 token log-probabilities by default, and routing has 21 option letters. `scripts/serve_model.py` sets `--max-logprobs 32`. In 200 test requests no letter was missing.
- With `structured_outputs: {"choice": [...]}` the server masks the output to the letters and the returned log-probabilities sum to 1.0. Without it the letters hold 0.9998 of the probability. The notebook does not use the constraint: the participants' `letter_probs` (TODO 6.2) does the masking and the re-normalization, as on the T4.

Decision: the server is the default on a Mac (`make serve-qwen`, MXFP8). `make serve-qwen QWEN_BUILD=mxfp4` is for a Mac with 18 GB of memory or less. `MAC_LLM = "mxfp8"` or `"mxfp4"` in the notebook runs the model inside the kernel with `mlx-lm` (`MlxLLM` in `mlx_llm.py`), for the lowest memory.

The D3 server and the Qwen3.5 server use the same port, so only one of them can run at a time.

### 8.3 Qwen3.5 in the notebook (`RUN_MODE = "full"`, MXFP8, server)

| Step | Time | Accuracy on the Mac | T4 accuracy (fp16) |
|---|---|---|---|
| Qwen3.5-4B, both test sets and the reversed-order probe | 106 s | spam 0.905, routing 0.758 | spam 0.850, routing 0.752 |

- Order-flip rate on routing: 0.18 (T4: 0.19).
- Kernel peak in this run: 9.3 GB. The D3 step was skipped in this run, because the Qwen3.5 server held the port.
- `MlxLLM` with the MXFP4 build, first 100 items: spam 0.910, routing 0.680, 0.16 s and 0.44 s per item, 3.7 GB peak. The memory is free again after `release_models`.

## 9. LiteLLM as the one client (test of four calls)

Date: 2026-12-01. LiteLLM 1.111.0. The goal is one client library for the local servers and for hosted APIs.

| Model | Call | Result |
|---|---|---|
| D3 nano on the local `vllm-metal` server | `litellm.systemone(model="hosted_vllm/d3", api_base=...)` | works; 53 / 167 ms per item, the same as a direct HTTP call |
| Gemini Decision 1 (Gemini API) | `litellm.systemone(model="gemini/gemini-decision-1")` | works; the answer has the same shape as for D3; 20 items: spam 1.00, routing 0.85, about 240 ms per item |
| Qwen3.5-4B on the local `vllm-metal` server | `litellm.completion(model="hosted_vllm/qwen", top_logprobs=32, extra_body=...)` | works; all 21 letters are returned; 100 items: routing 0.77 at 0.07 s per item (the prefix cache still works) |
| Gemini 3.5 Flash Lite (Gemini API) | `litellm.completion(model="gemini/gemini-3.5-flash-lite", response_format=...)` | works for the label only; 20 items: spam 1.00, routing 0.80, about 0.5 s per item |

- Gemini 3.5 Flash Lite returns no log-probabilities: the API answers "Logprobs is not enabled for this model". It also does not accept `temperature`. With a JSON schema (an enum of the option letters) it returns the chosen letter, so accuracy and macro-F1 can be measured. Calibration (ECE), selective accuracy and the threshold exercise need probabilities, so they cannot use this model.
- LiteLLM downloads a price list from GitHub when it is imported. `model_server.py` sets `LITELLM_LOCAL_MODEL_COST_MAP=True` before the import, so the copy inside the package is used.
- Decision: every model outside the notebook kernel is called through LiteLLM, with three helpers in `model_server.py`: `ask_decision_model` (D3, Gemini Decision 1), `get_next_token_logprobs` (Qwen3.5 on the local server) and `choose_option` (Gemini 3.5 Flash Lite).
- The table above shows that the calls work (20 or 100 items). The table below has the full test sets.

### 9.1 The hosted Gemini models on the full test sets

Measured with the same calls, outside the notebook, one request at a time:

| Model | Spam accuracy (400) | Routing accuracy (500) | p50 per item | Time for both sets |
|---|---|---|---|---|
| Gemini Decision 1 | 0.975 | 0.796 | about 215 ms | 3.4 min |
| Gemini 3.5 Flash Lite (labels only), minimal reasoning | 0.965 | 0.780 | about 550 ms | 8.6 min |
| Gemini 3.5 Flash Lite (labels only), default reasoning | 0.963 | 0.790 | about 500 ms | about 7.5 min |

- For comparison, on the same test sets: D3 nano 0.805 / 0.822, Kai 0.848 / 0.722, Qwen3.5-4B MXFP8 0.905 / 0.758, ModernBERT fine-tuned 0.925 / 0.876.
- Gemini 3.5 Flash Lite gave a valid option letter for all 900 items, in both runs.
- The notebook uses minimal reasoning (`reasoning_effort: "minimal"` in `GEMINI_CHAT_MODEL`; LiteLLM sends it as `thinkingLevel: "minimal"`). For this prompt the API reported no reasoning tokens with either setting, and the two runs agree within the noise of one run (5 routing items of 500 differ).
- A routing request has about 1,170 tokens, a spam request about 270 (Flash Lite) to 330 (Decision 1).
- In the notebook both models are steps of sections 5 and 6. They run on every platform and need the API key `GEMINI_API_KEY` (Colab secrets, the environment, or a `.env` file). They use the first `api_n` items per task (200 in `"full"` mode), because a workshop shares the rate limit of one key.
- In a notebook run in `"subset"` mode (50 items per task): Gemini Decision 1 took 29 s and Gemini 3.5 Flash Lite 55 s.

## 10. Laya on Apple Silicon

Laya (`convaiinnovations/laya` at the reviewed revision `55cf4c4e`, ModernBERT-large + a 2-layer decision head, 421M) was measured again on an M5 Pro (24 GB) with `scripts/benchmark_laya.py` (`uv run --extra gpu --extra mlx --extra laya python scripts/benchmark_laya.py --help`). It runs the official `laya` package (0.4.37) on PyTorch MPS, an own MLX port (`scripts/laya_mlx.py`) on the GPU, and a Core ML export on the Neural Engine (ANE). All rows: full test sets (400 spam, 500 routing), batch size 1, order flip on the first 100 items, the package's temperatures.

The spam test set md5 differs from the reference on this Mac (known difference, see section 7). The spam numbers still match the colleague's row exactly.

### 10.1 Why routing failed: the option budget

Laya puts all options into a budget of `head_max_len` = 192 tokens (`max_len` = 512 for the whole sequence). If the options do not fit, every option is cut to `(192 - 16) / n` tokens. Our 21 routing options have 1,054 tokens together, so each option keeps 8 tokens (the marker and about 7 tokens of `name: Handles customer requests about ...`). Two options get the same 8 tokens (20 of 21 distinct).

Official package, PyTorch MPS:

| Budget (`max_len` / `head_max_len`) | Option text | Tokens per option | Spam acc | Routing acc | Routing macro-F1 | Routing order flip | p50 routing |
|---|---|---|---|---|---|---|---|
| 512 / 192 (default) | full | 8 (cut) | 0.968 | 0.534 | 0.527 | 0.37 | 37 ms |
| 512 / 192 | first sentence | 8 (cut) | 0.968 | 0.534 | 0.527 | 0.37 | 36 ms |
| 512 / 192 | **name only** | not cut (130 tokens in total) | - | **0.598** | **0.606** | **0.19** | 33 ms |
| 1024 / 512 | full | 23 (cut) | 0.968 | 0.290 | 0.228 | 0.68 | 80 ms |
| 1024 / 512 | first sentence | not cut (361 tokens) | - | 0.234 | 0.087 | 0.06 | 65 ms |
| 2048 / 1100 | full | not cut | 0.968 | 0.072 | 0.025 | 0.62 | 141 ms |

- The colleague's reference row (routing 0.288, order flip 0.68, none precision 0.233) matches the 1024 / 512 run (0.290, 0.68, 0.237), not the default budget. The reference row was most likely measured with a wider budget.
- A wider budget makes routing worse, not better. The model was trained with the 192-token budget. Longer option blocks are outside its training data.
- "First sentence" gives the same result as "full" at the default budget, because the cut keeps only the first 7 tokens of both.
- The best routing setup is option names only: 0.598 accuracy at the default budget. This is still far below D3 nano (0.826) and the fine-tuned models.
- Spam does not depend on the budget: its 2 options have 38 tokens.

### 10.2 Runtimes and weight formats

The checkpoint stores its weights in FP16 (842 MB). Default budget, full option text:

| Runtime | Weights | Spam acc | Routing acc | Routing order flip | p50 spam / routing | Memory |
|---|---|---|---|---|---|---|
| `laya` package, PyTorch MPS | package defaults | 0.968 | 0.534 | 0.37 | 42 / 37 ms | 2.07 GB MPS driver |
| MLX, GPU | FP16 | 0.968 | 0.534 | 0.38 | 18 / 11 ms | 1.41 GB peak |
| MLX, GPU | BF16 | 0.968 | 0.534 | 0.36 | 15 / 11 ms | 1.61 GB peak |
| MLX, GPU | MXFP8 (encoder linears) | 0.960 | 0.532 | 0.38 | 16 / 16 ms | 1.14 GB peak |
| MLX, GPU | affine 8-bit, group 64 (encoder linears) | 0.968 | 0.532 | 0.38 | 13 / 10 ms | 1.15 GB peak |
| Core ML, ANE (`CPU_AND_NE`) | FP16 | 0.968 | 0.534 | 0.38 | 58 / 59 ms | not measured (705 MB program on disk) |
| Core ML, GPU (`CPU_AND_GPU`) | FP16 | 0.968 | 0.536 | 0.38 | 18 / 19 ms | see section 10.5 |

Names-only routing: MLX FP16 0.598 (order flip 0.19, 10 ms), MLX MXFP8 0.596 (0.24, 13 ms), Core ML ANE 0.596 (0.20, 58 ms).

- MLX "peak" is `mx.get_peak_memory()` on the spam task, including the load. The MXFP8 and 8-bit builds keep the embeddings (51M parameters) and the decision head in FP16.
- Parity with the official model (fp32 on CPU, first 50 items per task, raw option logits): MLX fp32 and FP16 agree on 100% of the decisions (largest logit difference 0.16 / 0.04). BF16 and the 8-bit builds agree on 94-96% of the routing items.
- The MLX port is 3 times faster than the official package on MPS. The package does more work per call (hooks, act head, answer formatting); the split of the gain was not measured.
- MXFP8 does not pay off for this model. It saves about 0.3 GB but is not faster, and it loses a little accuracy (spam 0.960, routing order flip 0.24 with names only). The encoder pass over 200-500 tokens is limited by compute, not by reading the weights, so smaller weights do not help. Affine 8-bit has the same memory and keeps the FP16 accuracy.
- MLX does not use the ANE. Only Core ML can schedule work on it.

### 10.3 Core ML and the Neural Engine

- The `transformers` ModernBERT code does not convert (coremltools has no `new_ones` op, and it fails on the traced shape arithmetic). The script uses its own plain PyTorch forward over the same weights. It gives the same logits as the official model.
- With the token embedding table inside the model, the ANE compiler fails (`ANECCompile() FAILED`). All 905 operations then run on the CPU (750 ms per item). With the embedding lookup outside the model (in NumPy) and additive float masks, Core ML places 879-884 of 909 operations on the ANE. The compiler still logs one `ANECCompile() FAILED` per model load, so a part of the graph may run elsewhere.
- The Core ML model has a fixed input length, so every item is padded to 512 tokens. On the ANE, one item takes 58 ms. This is 5 times slower than MLX on the GPU, which computes only the real length (about 200-500 tokens). A model for shorter lengths, or `EnumeratedShapes`, could reduce this. This was not tested.
- The marker positions are a fixed-size input. The package code uses 32 slots: unused slots are padded and their logits are dropped, so one program serves both tasks.

### 10.4 Decision

- MXFP8 and the ANE give no benefit for this model.
- The package gets two runtimes (section 10.5): the official `laya` package (default, Colab) and Core ML on the GPU (Apple Silicon). The MLX port is a little faster (11-18 ms), but it is an own reimplementation of the model, so it stays an experiment in `scripts/laya_mlx.py`.
- Even the best setup (names only, 0.598) is a poor router for our 21-option task. On spam, Laya stays the best zero-shot model (0.968).
- The reference row `Laya 421M (zero-shot)` for routing (0.288) describes a wider budget than the default. It should be replaced with the default-budget or names-only result, or the row should state its budget. This needs a decision.

### 10.5 Laya in the package

- `laya_decision.py`: `load_laya_classifier()` returns the Core ML runtime on an Apple Silicon Mac (`laya_coreml.py`, `LAYA_COREML_COMPUTE_UNITS = "CPU_AND_GPU"`) and the official `laya` package elsewhere. Both have the `ZeroShotClassifier` call signature. Settings are in `config.py` (`LAYA_*`), the pinned revision in `reference_run.py`.
- Extras: `laya` is in `gpu` (Colab does not have it preinstalled), `coremltools` is in `mlx` (Apple Silicon).
- The first Core ML use exports the program (about 1 min) to `~/.cache/text-classification-workshop/laya-coreml/<revision>/`: one 705 MB program, the FP16 token embeddings (98 MB), the tokenizer and the temperatures. Later runs do not load the PyTorch model.
- Measured with the package code, full test sets, fresh process:

| Runtime | Spam acc | Routing acc (full / names only) | p50 spam / routing | Peak RSS, both tasks |
|---|---|---|---|---|
| `laya` package, PyTorch MPS | 0.968 | 0.534 / 0.598 | 40 / 37 ms | 3.36 GB |
| Core ML, GPU, cache present | 0.968 | 0.536 / 0.596 | 18 / 19 ms | 2.47 GB |
| Core ML, GPU, first run with export | 0.968 | 0.536 | 18 / 19 ms | 4.27 GB |

- The data loading and the imports alone take 0.82 GB of RSS, so the model's share is about 1.65 GB (Core ML) against 2.54 GB (package).
- An earlier version loaded one Core ML program per option count (3.33 GB for both tasks). The shared 32-slot program removed this.
- Not tested: the package runtime on a Colab T4 (CUDA).

## 11. Not done

- The hosted Gemini steps were not run on Colab, and the Colab secrets path of the key was not tested (it needs Colab).
- The hosted Gemini models have no reference rows, so `"results"` mode shows nothing for them.
- No single notebook run had both the D3 step and the Qwen3.5 step live. Each was live in its own full run.
- E5 (the other Qwen3.5 size) does not run on the Mac.
- No Colab T4 run was made after the changes. The CUDA path is written to give the same numbers, but only a T4 run confirms it.
- D3 has no Colab path and no T4 reference rows.
- All Mac numbers come from one run and one seed.
