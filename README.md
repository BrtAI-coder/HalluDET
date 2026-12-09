# HalluDET

### Multilingual hallucination risk detection and evidence-based answer verification

HalluDET is a research toolkit for assessing hallucination risk in existing LLM responses. It combines token- and answer-level detection with an evidence verification pipeline that classifies claims as **supported**, **contradicted**, or **unknown**.

The repository includes a portable V4 training environment for JupyterLab and Google Colab, a HalluDET-RAG pipeline for snapshot and live web evidence, and earlier signal-based methods for experimentation.

[Quick start](#quick-start) · [Encoder training](#encoder-training-and-evaluation) · [Data and evaluation](#data-and-evaluation) · [Documentation](#documentation)

## Overview

| Component | Purpose | Entry point |
| --- | --- | --- |
| **HalluDET-RAG** | Verify claims using retrieved evidence, multilingual NLI, and a trainable evidence classifier | `python -m rag` |
| **V4 encoder** | Train and evaluate multilingual token- and answer-level risk detection | `v4/train.py` |
| **Portable notebooks** | Run RAG training, encoder training, or checkpoint evaluation in JupyterLab / Colab | `v4/Train.ipynb`, `v4/testv1.ipynb` |
| **Earlier methods** | Experiment with prepared encoder datasets, numerical signals, and token probes | `encoder_hallucination.py`, `llm_hall_v1.py` |

### Core capabilities

- **Multilingual risk detection:** a shared `jhu-clsp/mmBERT-small` encoder with five prediction heads produces token risk, answer risk, and confidence estimates.
- **Evidence verification:** claim-level analysis combines HalluDET features, multilingual natural language inference (NLI), and a `16 → 128 → 64 → 3` evidence MLP with 10,627 parameters.
- **Snapshot and live retrieval:** use supplied evidence snapshots or search through DuckDuckGo, Brave, or SearXNG. Dense retrieval and reranking are optional.
- **Resumable encoder training:** checkpoints preserve model weights, tokenizer, optimizer, mixed-precision state, random state, and stream progress.
- **Traceable results:** JSON reports include claim decisions, evidence, provenance, errors, and evaluation metrics.

**Project status:** the repository contains training, inference, and validation workflows. Full-corpus training of the new evidence MLP has not yet been completed. The implementation and small-scale checks do not establish general hallucination detection accuracy.

## Quick start

### 1. Set up the environment

Use Python 3.11 or later and a virtual environment. Run the following from your terminal:

```bash
git clone https://github.com/BrtAI-coder/HalluDET.git
cd HalluDET
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install the RAG dependencies from the repository root:

```bash
python -m pip install -r requirements-rag.txt
```

Model weights and tokenizers are downloaded when the relevant workflow first uses them. Downloaded datasets, trained checkpoints, and local model caches are excluded from this Git repository. For GPU execution, use a PyTorch build compatible with your platform and CUDA environment.

### 2. Validate the configuration

These checks do not download models or datasets:

```bash
python -m rag.prepare --check-config
python -m rag.dataset validate data/rag/examples.jsonl
```

The bundled JSONL records are synthetic schema examples, intended for validation rather than training or benchmarking.

### 3. Train an evidence classifier

The following command trains the evidence MLP on the first 1,000 valid, unique records in the combined remote stream:

```bash
python -m rag.train_remote --config configs/rag_sources.json --halludet-checkpoint bertug1911/HalluDET --first-n 1000 --output artifacts/rag/evidence_mlp.pt
```

The HalluDET encoder, its five heads, and the NLI model remain frozen during this workflow. Only the evidence MLP is trained. `--halludet-checkpoint` accepts a compatible local checkpoint directory or a Hugging Face repository ID.

Remove `--first-n 1000` to process the full eligible stream. This limit selects the first N records; it is neither a per-source quota nor a global random sample. Records and computed features are held in memory by default, so an unrestricted run can require substantial RAM. Add `--device cuda` to use a CUDA GPU.

The run saves the MLP weights and a `.report.json` file containing validation/test metrics and data provenance. A short run is useful for checking the workflow; its results should not be treated as a full benchmark.

### 4. Verify an answer against live evidence

After training, use the saved classifier with the same upstream model settings:

```bash
python -m rag verify --search duckduckgo --question "What is the capital of Turkey?" --answer "The capital of Turkey is Istanbul." --halludet-checkpoint bertug1911/HalluDET --calibrator artifacts/rag/evidence_mlp.pt --output artifacts/rag/verification.json
```

DuckDuckGo requires no API key. Brave uses `BRAVE_SEARCH_API_KEY`; SearXNG requires a running service and `--searxng-url`. The output contains claim decisions, supporting or conflicting evidence, source URLs, and error details.

You can omit `--calibrator` to use the NLI threshold baseline. Switching from snapshot training to live evidence is recorded as a distribution shift and requires separate empirical evaluation. See [RAG.md](RAG.md) for snapshot verification, optional retrieval models, and feature compatibility requirements.

## JupyterLab and Google Colab

The **entire `v4/` folder** is a portable distribution. Upload its files together and open [v4/Train.ipynb](v4/Train.ipynb). Keep `rag_runtime.zip` intact; the runtime imports its Python sources directly.

The notebook provides three training workflows:

| `TRAINING_WORKFLOW` | Behavior |
| --- | --- |
| `rag` | Default: train the three-class evidence MLP using frozen HalluDET and NLI models |
| `encoder` | Train the shared multilingual encoder and five prediction heads |
| `legacy_calibrator` | Train the earlier separate token and answer MLP calibrators |

Start with `FIRST_N = 1000` for a limited RAG run, or use `None` for the full eligible stream. Select a GPU runtime when available. The notebook validates package files before execution; change notebook parameters or CLI options rather than editing fixed package sources.

Use [v4/testv1.ipynb](v4/testv1.ipynb) to evaluate an existing local encoder checkpoint. Setup, resume behavior, and runtime details are documented in [v4/README.md](v4/README.md).

## Encoder training and evaluation

For the portable V4 encoder workflow, install its dependencies and run commands from `v4/`:

```bash
cd v4
python -m pip install -r requirements.txt
python verify_files.py

# Train on a limited stream; rerun with matching settings to resume.
python train.py --config train.json --max-train-samples 1000 --output-dir ../halludet_v4_runs/demo --resume auto

# Evaluate a saved checkpoint on up to 100 held-out examples.
python train.py --config train.json --mode E --max-test-samples 100 --output-dir ../halludet_v4_runs/demo

# Score an existing question-answer pair using the trained model.
python train.py --config train.json --mode U --output-dir ../halludet_v4_runs/demo --question "What is the capital of Turkey?" --answer "Istanbul."
```

The encoder uses a 1,024-token question/source/answer window and overlapping windows for longer answers. Automatic precision selects BF16/FP16 on supported CUDA hardware and FP32 on CPU. Default checkpoints are written every 250 optimizer steps, at epoch boundaries, and on a handled interruption. Let checkpoint saving finish before stopping the kernel.

For a larger evaluation of a saved local checkpoint, run from `v4/`:

```bash
python evaluate_checkpoint.py ../halludet_v4_runs/demo --max-samples 21000
```

The evaluator reports the actual number of available independent examples, answer/token metrics, and per-dataset results. Its default split is held-out test data. Training-set diagnostics must be identified separately.

## Data and evaluation

The encoder and RAG workflows use different data protocols:

| Workflow | Sources | Split policy |
| --- | --- | --- |
| **V4 encoder** | PsiloQA, TokenHD, and Turkish RAGTruth-TR | Deterministic source-group split of approximately 90% training / 10% test |
| **HalluDET-RAG** | 16 configured remote sources; NLI-TR is excluded | Group-preserving 90% training / 5% validation / 5% test protocol |

RAG preparation keeps related claims, translations, and document families together. Where group sizes prevent an exact 5% test split over the full input, it selects a compatible cohort and reports excluded groups. Official held-out records are kept out of training.

Sources provide different forms of supervision: explicit relations, partial labels, constructed abstention examples, and evidence-only pools. Their roles and weights are preserved. A binary unsupported label is not automatically treated as an explicit contradiction. Validation selects the evidence MLP epoch; the saved model is then evaluated on the reserved test split.

See [RAG_SOURCE_PLAN.md](RAG_SOURCE_PLAN.md) for source roles and [RAG_DATASETS.md](RAG_DATASETS.md) for the common schema. Dataset and model licenses remain those of their respective upstream providers.

## Earlier methods

Earlier implementations remain available for comparison and existing experiments:

- **Prepared-data encoder:** `encoder_hallucination.py` uses locally prepared datasets and a local encoder. See [ENCODER.md](ENCODER.md) for preparation, training, and scoring.
- **Signal-based detection:** `llm_hall_v1.py` supports numerical features, answer calibrators, and heuristic scoring. See [DATASETS.md](DATASETS.md) and [PSILOQA.md](PSILOQA.md).
- **Token probes:** token/span supervision, calibration, and logging are described in [TOKEN_SCORING.md](TOKEN_SCORING.md).
- **Earlier portable versions:** `v2/` and `v3/` retain their own training entry points and documentation.

## Development

From the repository root, install development dependencies and run the root test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The portable V4 package has its own test suite. Run it separately from `v4/`:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests validate software behavior such as data handling, checkpoint recovery, scoring, and evaluation. Passing tests does not measure hallucination detection performance. Additional dependency sets are available in the workflow-specific `requirements-*.txt` files.

## Limitations

- Risk and confidence scores are estimates; independent calibration is needed before interpreting them as reliable probabilities.
- Evidence-based support depends on source coverage and quality. Missing evidence, conflicting sources, or runtime errors can produce an `unknown` decision.
- Rule-based claim segmentation may leave multiple facts in one claim. Numerical reasoning, temporal facts, tables, and multi-step conclusions require further evaluation.
- RAG `span_scores` project claim decisions onto answer spans; they are not a newly trained evidence-aware token classifier. Native HalluDET token scores are reported separately.
- No general accuracy claim is made for the new evidence MLP until full training and representative held-out evaluation are complete.

## Documentation

The main README is in English. Detailed guides are currently primarily in Turkish.

| Guide | Contents |
| --- | --- |
| [V4 guide](v4/README.md) | Portable notebooks, training, checkpoints, runtime, and evaluation |
| [RAG guide](RAG.md) | Evidence training, snapshot verification, and live web retrieval |
| [RAG dataset schema](RAG_DATASETS.md) | Records, annotations, and data validation |
| [RAG source plan](RAG_SOURCE_PLAN.md) | Source selection, supervision roles, and weights |
| [Encoder guide](ENCODER.md) | Earlier prepared-data encoder workflow |
| [Dataset guide](DATASETS.md) | Dataset preparation and feature configuration |
| [PsiloQA guide](PSILOQA.md) | Signal-based training and evaluation protocol |
| [Token scoring](TOKEN_SCORING.md) | Token labels, probes, calibration, and logging |
| [Implementation audit](AUDIT.md) | Review findings and implementation changes |
