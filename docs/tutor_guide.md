# Tutor guide

## Agenda

| Section | Minutes | TODOs | Compute on a free T4 |
|---|---|---|---|
| 0-1 Why, setup | 4 | - | ~1 min + model downloads in the background |
| 2 Data | 3 | 2.1 | ~1.5 min |
| 3 Baselines and the right metric | 9 | 3.1 macro-F1 (3.2 cross-validation is given) | ~1.5 min (CPU) |
| 4 Labels decide: the label curve | 10 | 4.1 subsets, 4.2 your own naive Bayes (optional), 4.3 | ~6 min |
| 5 A zero-shot decision model (D3 lite) | 10 | 5.1 order flip, 5.2 the `none` description | not measured yet, launch, then keep working |
| 6 A small chat LLM as a classifier | 8 | 6.1 the prompt, 6.2 letters to probabilities | ~11 min, launch, then keep working |
| 7 Beyond accuracy: `none`, confidence, cost | 10 | 7.1 one ECE bin, 7.2 cost of a threshold | seconds |
| 8 Data quality and the ceiling | 3 | 8.1 | - |
| 9 Wrap-up | 3 | 9.1 | - |

Participants write plain Python (loops, `Counter`, `zip`), not numpy tricks. The long GPU cells are the time to write 4.2 (the label curve) and 5.2 (D3); their checks wait in the Colab queue until the GPU cell ends.

## Run modes

Set `RUN_MODE` in the second code cell. The limits of each mode are in `LIMITS` in `src/text_classification_workshop/config.py`.

- `"full"` (default on a T4): everything runs live.
- `"subset"`: fewer test items and Qwen3.5-2B, for a slow or small GPU.
- `"results"`: no model runs; the scoreboard uses the static reference results. The notebook selects it by itself when there is no GPU (no CUDA GPU and no Apple Silicon Mac).

The two hosted Gemini steps (Gemini Decision 1 in section 5, Gemini 3.5 Flash Lite in section 6) follow the run mode too. They also need the API key `GEMINI_API_KEY` and are skipped without it. Before the workshop:

- Give the participants the key, and tell them to add it to the Colab **Secrets** panel (key icon in the left sidebar) with notebook access switched on. Secrets belong to a Google account, so every participant does this once.
- One key means one shared rate limit. `api_n` in `config.py` sets how many test items per task these steps use (200 in `"full"`, 50 in `"subset"`). Lower it for a large room, or set it to `None` for a measured run on the full test sets.
- Delete the key after the workshop.

The environment variable `WORKSHOP_RUN_MODE` overrides the value in the notebook. The slow tests use it to force `"results"`.

On an Apple Silicon Mac (`mps` device), three things differ from the T4:

- ModernBERT trains in fp32. The T4 uses fp16 autocast. For long inputs (spam, `max_len=512`) it also uses micro-batches of 2 with gradient accumulation, to keep the memory low.
- D3 lite in section 5 runs in the kernel, like ModernBERT.
- Qwen3.5 in section 6 runs as a quantized MLX build of the 4B model, in every run mode. By default it runs in the vllm-metal server (`make serve-qwen`, or `make serve-qwen QWEN_BUILD=mxfp4` for a Mac with 18 GB or less). With `MAC_LLM = "mxfp8"` or `"mxfp4"` in the first code cell, it runs inside the kernel with mlx-lm (`make dev-mlx`): less memory, slower.
- Tell the participants to stop the Qwen3.5 server after section 6.
- E5 (the other Qwen3.5 size) is skipped.

## Before the workshop (dry run)

1. Set the GitHub organisation and the release tag in the install cell of `notebooks/workshop_tutor.ipynb` (`PACKAGE`) and in the Colab badges of `README.md`. Then run `make notebooks`.
2. Create the release tag, so that the notebook installs a fixed version of the package.
3. Open both notebooks from the tag on Colab with a free T4 and run all cells in `"full"` mode. Check:
   - Both test sets print `same as the reference test set` (md5).
   - The three TF-IDF accuracies print `same` (0.875 / 0.836 / 0.546).
   - The live numbers are close to the reference rows (`src/text_classification_workshop/resources/reference_results.csv`): ModernBERT k=8 / 32 / 150, D3 lite, Qwen3.5.
   - No cell prints `[failed]`. The teaching cells were restyled after the last measured run, and only a GPU run tests them.
   - The revisions in `MODEL_REVISIONS` and `DATASET_REVISIONS` (`reference_run.py`) are the versions you measured.
4. Fill the two `Qwen3.5 (zero-shot)` rows of `reference_results.csv` with the full-test-set metrics, so that `"results"` mode shows them. Do the same for the two `D3 lite` rows: they come from an Apple Silicon run (accuracy and latency only), so add the T4 metrics, the order flip and the opaque-name accuracy.
   - D3 runs in BF16, which a T4 emulates. Check the time of section 5 and the GPU memory on the T4, and that D3 is unloaded before Qwen3.5 (`memory checkpoint B`).
   - The remote code of D3 was validated with `transformers` 5.17.0 (model card), and Colab has another version. Check that the model loads there.
5. Run the participant notebook once in `"results"` mode (CPU runtime) to check the fallback path.

## Known issues

- **Spam test-set md5 outside Colab.** With other library versions than the measured Colab run (for example `datasets` 5.x and scikit-learn 1.9 locally), the spam test set fingerprint differs (`223bc8db...` instead of `6a9691e4...`). The original research code gives the same different value, so the package reproduces the notebook. The routing fingerprint and all three TF-IDF accuracies still match. In the same environment, cross-validation in TODO 3.2 picks C=100 instead of C=10.
- **`"zero labels"` for D3.** The option descriptions contain two training examples per agent, so "zero labels" is really "two examples in the text". The notebook says so in the tutor notes of section 5.
