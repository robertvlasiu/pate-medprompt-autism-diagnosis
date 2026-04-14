"""
Manuscript evaluation stages (Sec. evaluation plan) vs this codebase.

**Stage 1 — screening (AQ-10, privacy-preserving component)**  
Implemented: ``main.py train`` / ``pate_training.fit_pate_bundle`` reports held-out
``val_screening_metrics`` (accuracy, sensitivity, specificity) and
``val_calibration_error`` (ECE-style bin gap; may be nan on tiny validation splits).

**Stage 2 — reasoning + consensus on MedQA-style prompts in isolation**  
Not implemented as a separate command. MedQA JSONL is used as **few-shot exemplars**
inside the end-to-end prompt; there is no standalone runner that scores raw MedQA
items with multi-choice gold labels and ensemble consensus only (no AQ-10 / PATE).
Add a dedicated script if you need paper-aligned Stage-2 numbers.

**Stage 3 — end-to-end case simulation**  
Implemented: ``main.py simulate`` / ``simulate_pipeline.run_end_to_end_simulation`` reports
consensus accuracy vs labels, disagreement rate (mean/std), escalation frequency,
PATE–consensus agreement, and mean wall-clock latency per case (sum of LLM calls).

**Distributed inference**  
The manuscript may cite Ray for orchestration; this repository uses
``concurrent.futures.ThreadPoolExecutor`` for parallel ensemble LLM calls (see
``--parallel-workers`` / ``config.LLM_PARALLEL_WORKERS``). Ray is not a dependency.
"""
