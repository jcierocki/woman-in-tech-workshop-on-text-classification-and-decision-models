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
- Laya (421M) was fine-tuned and evaluated on a Mac (MPS, fp32). Zero-shot, it is the best spam model (0.968) and a poor router (0.288). It is not in the notebook code.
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

## 10. Not done

- The hosted Gemini steps were not run on Colab, and the Colab secrets path of the key was not tested (it needs Colab).
- The hosted Gemini models have no reference rows, so `"results"` mode shows nothing for them.
- No single notebook run had both the D3 step and the Qwen3.5 step live. Each was live in its own full run.
- E5 (the other Qwen3.5 size) does not run on the Mac.
- No Colab T4 run was made after the changes. The CUDA path is written to give the same numbers, but only a T4 run confirms it.
- D3 has no Colab path and no T4 reference rows.
- All Mac numbers come from one run and one seed.
