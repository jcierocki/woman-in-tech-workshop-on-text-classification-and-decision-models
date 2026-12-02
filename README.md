# The Unglamorous Workhorse: Classifying Text and JSON with Language Models

A hands-on workshop (about 70 minutes) on text classification and decision models.

> **Main idea.** The number of labelled examples you have, not the size of the model, should pick your classifier, and you only see this if you measure more than accuracy.

You build and compare one model from each family, on the same two tasks and the same test sets:

| Family | Model | Labelled examples it needs |
|---|---|---|
| Classic baseline | TF-IDF + logistic regression | all you have (CPU, seconds) |
| Fine-tuned encoder | ModernBERT-base (149M) | all you have (GPU, ~1 min per run) |
| Zero-shot decision model | Decision 3.0 D3 lite (0.85B): state + question + options in, probabilities out | none, only option descriptions |
| Small chat LLM, zero-shot | Qwen3.5-4B, scoring the option letters in one forward pass | none |

- **Task A, spam (binary):** Enron emails as JSON `{subject, body}`. Train 1000 (50% spam), test 400 with only 10% spam.
- **Task B, routing:** a customer message goes to one of 20 confusable agents or to `none` (21 options, built from Banking77). Train 3010, test 500.

## Run the workshop notebook

| Notebook | For | Open |
|---|---|---|
| `notebooks/workshop.ipynb` | participants (exercises) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcierocki/woman-in-tech-workshop-on-text-classification-and-decision-models/blob/main/notebooks/workshop.ipynb) |
| `notebooks/workshop_tutor.ipynb` | tutors (solutions and tutor notes) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcierocki/woman-in-tech-workshop-on-text-classification-and-decision-models/blob/main/notebooks/workshop_tutor.ipynb) |

On Colab:

1. Open the participant notebook with the badge above.
2. Select `Runtime -> Change runtime type -> T4 GPU` (the free tier is enough).
3. Run the cells in order. The first cell installs this repository's helper package.

Without a GPU, the notebook switches to `RUN_MODE = "results"`: the models do not run, and the scoreboard uses our static reference results. TF-IDF and every exercise still run on the CPU.

## Hosted models (Gemini API)

Two steps call hosted models through the Gemini API. They run on every platform: Colab, a Mac, or a machine with a CUDA GPU.

| Step | Model | What it returns |
|---|---|---|
| Section 5 | Gemini Decision 1, a decision model | a probability for every option |
| Section 6 | Gemini 3.5 Flash Lite, a chat LLM | the chosen option only (the API returns no log-probabilities), so it has accuracy and macro-F1 but no calibration metrics |

Both steps need the API key `GEMINI_API_KEY`:

- On Colab: open **Secrets** (the key icon in the left sidebar), add `GEMINI_API_KEY`, and allow notebook access. The key is stored in your Google account, not in the notebook file.
- Elsewhere: set the environment variable `GEMINI_API_KEY`, or copy `.env.sample` to `.env` in the folder where the notebook runs and put the key there.
- Without a key, both steps print a note and are skipped.

The steps use the first 100 items of each test set in `"full"` mode (`api_n` in `config.py`), because a workshop shares the rate limit of one key. [LiteLLM](https://docs.litellm.ai/) is the client library for these models and for the local model servers.

## Run on an Apple Silicon Mac

The notebook also runs the models on an Apple Silicon Mac, on the `mps` device of PyTorch. It was measured on an M5 Pro with 24 GB of memory.

1. Run `make dev-gpu` (see "Develop locally" below).
2. Open a notebook with the `.venv` kernel and run the cells in order.
3. D3 lite (section 5) runs inside the notebook kernel with `transformers`, like ModernBERT. Set `RUN_LOCAL_D3 = True` in the first code cell (and `RUN_LOCAL_QWEN = True` for Qwen3.5): both are off by default.
4. For the Qwen3.5 step of section 6, install [vllm-metal](https://github.com/vllm-project/vllm-metal). The notebook calls a local model server for this step: run `make serve-qwen` before the Qwen3.5 cell and stop it with Ctrl+C after the cell. Without the server, the step prints a note and is skipped.

Qwen3.5 options on a Mac:

- `make serve-qwen` serves the MXFP8 build of Qwen3.5-4B (about 8 GB for the server).
- `make serve-qwen QWEN_BUILD=mxfp4` serves the MXFP4 build, for a Mac with 18 GB of memory or less. It needs about 2 GB less and loses about 6 points of routing accuracy.
- To use the least memory, run the model inside the notebook kernel instead: `make dev-mlx`, then set `MAC_LLM = "mxfp8"` or `"mxfp4"` in the first code cell. This needs about 3 GB less than the server, but routing is about 6 times slower, because the kernel path has no prompt cache.

What differs from the Colab T4 run:

- ModernBERT trains in fp32. For long inputs (spam) it uses micro-batches with gradient accumulation, to keep the memory low.
- Qwen3.5-4B runs as a quantized MLX build (in the vllm-metal server, or in the kernel with mlx-lm), not as the fp16 `transformers` model. E5 (the other Qwen3.5 size) is skipped.
- D3 lite runs in the kernel in BF16, like on the T4, where it is emulated.
- The Qwen3.5 server reuses the shared start of the prompts from its cache, so its latency is not comparable with the T4 row.
- The scoreboard compares the live rows with the T4 reference rows. Accuracy is comparable. Latency is not.

Measured on an M5 Pro (24 GB), `RUN_MODE = "full"`, full test sets:

| Step | Time | Accuracy on the Mac | T4 reference accuracy |
|---|---|---|---|
| ModernBERT label curve, routing (5 runs) | 5.6 min | 0.876 at k=150 | 0.866 |
| ModernBERT on spam | 3.8 min | 0.925 | 0.930 |
| D3 lite, both test sets (PyTorch reference kernels) | 9.2 min | spam 0.765, routing 0.828 | not measured |

- The times and the peak memory of the other steps were measured before D3 replaced Kai in section 5: about 18 minutes for all model steps, and a peak of 9.3 GB for the notebook kernel.
- D3 lite in the kernel: 1.7 GB of GPU memory after loading and 2.9 GB at the peak. Its time and memory on a T4 are not measured yet.

## Develop locally

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and GNU Make.

```sh
make dev              # create .venv and install the package and the dev tools (CPU only)
make dev-gpu          # optional: also torch and transformers, to run the GPU parts locally (CUDA or Apple Silicon)
make dev-mlx          # Apple Silicon only: like dev-gpu, plus mlx-lm to run Qwen3.5 inside the notebook kernel
make serve-qwen       # Apple Silicon only: start the vllm-metal server with Qwen3.5-4B (QWEN_BUILD=mxfp4 for less memory)
make stylecheck       # format and lint the code, lint the notebooks and the Markdown
make typecheck        # ty
make test             # fast tests
make test-slow        # also run both notebooks on a CPU (downloads both datasets)
make notebooks        # clear the tutor notebook outputs and regenerate the participant notebook
```

Open the notebooks in Jupyter, VS Code or Zed with the `.venv` kernel.

## Repository layout

```text
notebooks/
  workshop_tutor.ipynb      # the source of truth: exercises with solutions and tutor notes
  workshop.ipynb            # generated by `make notebooks`: do not edit
src/text_classification_workshop/
  config.py                 # the values for the organisers to tune (models, servers, API, run limits)
  reference_run.py          # the values fixed by the measured reference runs (revisions, task definition): do not tune
  data.py                   # download Enron-Spam and Banking77 and build both tasks (same code and seed as the reference)
  zero_shot.py              # run a zero-shot classifier (states + question + options -> probabilities) on a task
  metrics.py  tfidf.py      # calibration metrics and the TF-IDF baseline
  exercises.py              # the reference fallback of the TODOs and their self-checks
  solutions.py              # reference answers, used only when a TODO is not done
  scoreboard.py             # live results of a session next to the reference results (resources/reference_results.csv)
  gpu.py                    # run modes, the GPU device (CUDA or MPS), GPU memory, latency
  model_server.py           # LiteLLM calls to the models outside the kernel: local vllm-metal server, hosted API
  mlx_llm.py                # Qwen3.5 inside the notebook kernel with mlx-lm (Apple Silicon, low-memory fallback)
  plots.py  reports.py      # figures, and the tables and summaries of each section
scripts/make_participant_notebook.py
scripts/serve_model.py      # starts the vllm-metal server with Qwen3.5 (`make serve-qwen`)
tests/
docs/tutor_guide.md         # timings, run modes, dry-run checklist
```

## How the exercises work

- Every exercise is a cell marked `# TODO n.m (x min)`.
- The decorator above each TODO function runs a self-check when you run the cell. If the TODO is not done, the notebook prints a note and uses a reference answer, so `Run all` always works.
- In the tutor notebook, the solutions are between `### BEGIN SOLUTION` and `### END SOLUTION`, followed by a `### STUB` line. `make notebooks` replaces each solution with its stub in the participant notebook and removes the tutor notes.

## Data and models

| Resource | Source | Licence |
|---|---|---|
| Enron-Spam | [`SetFit/enron_spam`](https://huggingface.co/datasets/SetFit/enron_spam), from Metsis et al., "Spam Filtering with Naive Bayes - Which Naive Bayes?" (CEAS 2006) | not stated on the dataset card |
| Banking77 | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77), Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (2020) | CC-BY-4.0 |
| ModernBERT-base | [`answerdotai/ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base) | Apache-2.0 |
| Decision 3.0 D3 lite 0.85B | [`vllm-sr/d3-lite`](https://huggingface.co/vllm-sr/d3-lite) (loads remote code: pinned to a commit in `reference_run.py`) | Apache-2.0 |
| Qwen3.5-4B / 2B | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B), [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) | Apache-2.0 |

The notebook downloads the datasets and models from Hugging Face when it runs. This repository does not redistribute them, except 35 short test-set excerpts in `src/text_classification_workshop/resources/label_error_candidates.csv` (section 8).

## Licence

Not decided yet: see [LICENSE](LICENSE).
