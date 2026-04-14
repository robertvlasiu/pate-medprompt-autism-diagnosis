# PATE-to-MedPrompt (template.tex)

This folder implements the workflow from **Private Ensembles, Public Confidence: A PATE-to-MedPrompt System for Autism Detection**:

1. **PATE-style screening** — disjoint AQ-10 teachers, RSA-inspired aggregate noise on the **teacher vote sum** (see `rsa_aggregation.py`), student model with calibrated risk.
2. **MedPrompt-style reasoning** — few-shot exemplars from **MedQA** (US, 4-option `phrases_no_exclude_train.jsonl`), binary triage prompt with **choice-order shuffles**.
3. **Consensus** — `k=2` ensemble runs (`ENSEMBLE_K` / `--ensemble-k`). **Default (`CONSENSUS_PATE_PRIMARY`):** the reported label **follows PATE** unless **every** valid LLM vote **unanimously** disagrees (prototype). Alternative: plain majority + tie-break (`--no-pate-primary-consensus`). **Escalation (prototype):** if dissent vs the **final** label exceeds **30%**, flag `escalate_for_review`. Override with `--escalation-threshold`.

## Data layout

| Path | Role |
|------|------|
| `datasets/kaggle.csv` | Public Kaggle AQ-10-style table (compatible with e.g. [uppulurimadhuri/dataset](https://www.kaggle.com/datasets/uppulurimadhuri/dataset/data) after column names match `A1`…`A10` and `ASD_traits`); by default the **first N valid rows** in file order are used for training (`N_PATE_TRAIN`, default **900**). Use `--stratified-kaggle-sample` for a stratified random subset instead. If **`Age_Years`** is present, it is included as a normalized 11th input to PATE and passed into MedPrompt as text. |
| `datasets/realdata.csv` | **21** local patients; labels `ASD_traits`: Yes/No and Da/Nu (Romanian) → ASD vs non-ASD. Optional **`Age_Years`** (or `age` / `Age`): if the PATE bundle was trained **with** age from Kaggle, add this column for case-specific normalization; otherwise ages are imputed with the training median for the risk model. |
| `datasets/data_clean/questions/US/4_options/phrases_no_exclude_train.jsonl` | MedQA few-shot pool (not committed; see below). |

### MedQA `data_clean` (not in git)

Download the archive from Google Drive:  
[https://drive.google.com/file/d/1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw/view?usp=sharing](https://drive.google.com/file/d/1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw/view?usp=sharing)

Extract so that this file exists:

`datasets/data_clean/questions/US/4_options/phrases_no_exclude_train.jsonl`

The pipeline uses the **US → 4_options → phrases_no_exclude_train** split for few-shot prompts (exam-style English items).

`datasets/data_clean/` is listed in `.gitignore`.

### AQ-10 → LLM narrative text

Simulation (`simulate_pipeline`) sends **all ten** item responses as item-by-item prose (`prompts.aq10_row_to_full_narrative`), not only endorsed items.

- **Batch column:** `python export_aq10_narratives.py datasets/kaggle.csv out_with_narratives.csv` appends `narrative_text`.
- **Synthetic augmentation:** `python synthetic_aq10.py in.csv out.csv --narrative-column` adds `narrative_text` to the augmented table.

## Setup

```bash
cd code
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### API key

Set your OpenAI key (simulation step only):

- **Environment:** `set OPENAI_API_KEY=sk-...` (Windows) or `export OPENAI_API_KEY=sk-...` (Unix)
- **Optional:** create `code/.env` with `OPENAI_API_KEY=sk-...` (loaded automatically if `python-dotenv` is installed)

Optional: `OPENAI_MODEL=gpt-4o-mini` (default).

### Logging (if the run looks “stuck”)

Progress and each OpenAI call are logged to **stderr** at INFO by default:

- **`python main.py simulate -n 10 -v`** — DEBUG (more detail).
- **`python main.py simulate -n 10 -q`** — only warnings/errors.
- **`set LOG_LEVEL=DEBUG`** — same as verbose (before starting Python).

During simulation you should see: loading bundle → MedQA sample → each patient → each ensemble call → timing after each API response (`OpenAI response received in X.XXs`). Long pauses usually mean the API is still waiting for a completion.

## Commands

### 1) Train PATE student (first N Kaggle rows, default 900)

```bash
python train_model.py
# or
python main.py train
```

Options:

```bash
python main.py train --n-train 900 --output artifacts/pate_bundle.joblib
```

Writes **`artifacts/pate_bundle.joblib`** (teachers + calibrated student + metadata). Prints **held-out validation accuracy** for the screening stage.

### 2) Simulate end-to-end on 10 patients (`realdata.csv`)

Requires `OPENAI_API_KEY` and MedQA `data_clean` path present.

```bash
python run_simulation.py
# or
python main.py simulate -n 10
```

This runs, for each patient: **PATE risk → narrative from AQ-10 endorsements → MedQA few-shot prompt → `k` LLM calls → majority consensus**. Prints **PATE-only accuracy** and **end-to-end accuracy** vs `realdata` labels.

Simulation uses **`PATE_SCREEN_THRESHOLD`** (default in `config.py`): screen-positive if `p_risk` ≥ that value (**lower** → higher **sensitivity**; **higher** → higher **specificity**). Override with **`--pate-threshold P`**. The MedPrompt template defaults to **referral-oriented, sensitivity-first** triage language (prototype). Split-vote tie-break is controlled by **`CONSENSUS_TIE_BREAK_CONSERVATIVE`** in config; **`--consensus-tie-break-pate`** aligns CLI with tie → PATE when using conservative ties.

Faster / cheaper testing:

```bash
python main.py simulate -n 10 --ensemble-k 5 --few-shot 3
```

### 3) Train + simulate in one command

```bash
python main.py run -n 10
```

## Single entry point

All behavior is exposed through **`main.py`**:

- `python main.py train ...`
- `python main.py simulate ...`
- `python main.py run ...` (train then simulate)

Wrappers **`train_model.py`** and **`run_simulation.py`** call the same subcommands.

## Cost note

Default `--ensemble-k 2` (see `config.ENSEMBLE_K`) issues **2 chat completions per patient**. For 10 patients that is **20 API calls**. Increase `--ensemble-k` if you want a larger MedPrompt-style ensemble.

## Parallel ensemble (Ray vs this repo)

The paper may reference **Ray** for distributed inference. This implementation does **not** use Ray. Instead, ensemble LLM calls run in parallel via Python’s **`ThreadPoolExecutor`** (`simulate_pipeline.py`), controlled by **`--parallel-workers`** (default `config.LLM_PARALLEL_WORKERS`, typically 8). Use `--parallel-workers 0` or `1` to force **fully sequential** calls (easier debugging, slower).

## Project map

- `main.py` — CLI
- `pate_training.py` — teachers, student, `fit_pate_bundle`, save/load
- `rsa_aggregation.py` — aggregate noise on vote sum; optional RSA demo
- `data_io.py` — Kaggle (first N rows or stratified subset) + realdata loading
- `medqa_loader.py` — few-shot blocks from JSONL
- `prompts.py` + `prompt_templates/` — MedPrompt + Nadig templates
- `simulate_pipeline.py` — end-to-end loop
- `llm_client.py` — OpenAI chat
- `evaluate.py` — metrics, `FINAL_ANSWER` parsing, majority vote
