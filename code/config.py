"""Default hyperparameters aligned with template.tex."""

# Screening / PATE
N_PATE_TRAIN = 900  # first N valid rows (file order) from datasets/kaggle.csv; see data_io.load_kaggle_csv
N_TEACHERS = 5  # disjoint partitions; adjust to match your experiment
RANDOM_STATE = 42
# Student classifier: "ground_truth" = supervised on true y (matches manuscript screening vs labels;
#   teachers still trained per partition for PATE-style reporting). "pate_aggregate" = distill noisy teacher vote.
STUDENT_TARGET = "ground_truth"
PATE_TEST_SIZE = 0.2  # stratified hold-out fraction for val metrics (from the n_train rows only)

# MedPrompt consensus (Sec. consensus)
ENSEMBLE_K = 2  # shuffled-choice runs; tie-break policy set by CONSENSUS_TIE_BREAK_CONSERVATIVE
# Fallback only if the PATE bundle has no ``simulation_pate_threshold`` (retrain to populate it).
PATE_SCREEN_THRESHOLD = 0.50
# OpenAI chat defaults for MedPrompt (override with OPENAI_MODEL / env).
LLM_DEFAULT_MODEL = "gpt-4o"
LLM_TEMPERATURE = 0.1
# If True, ensemble ties resolve to FALSE. If False (default), ties follow the PATE boolean (prototype).
CONSENSUS_TIE_BREAK_CONSERVATIVE = False
# If True, reported consensus follows PATE unless **every** valid LLM vote unanimously disagrees (prototype).
CONSENSUS_PATE_PRIMARY = True
# Parallel LLM ensemble (stdlib threads; manuscript may cite Ray — see README)
LLM_PARALLEL_WORKERS = 8  # max concurrent OpenAI calls per patient; 0 = fully sequential
# Preliminary heuristic only — not a clinically validated cutoff (see manuscript).
ESCALATION_DISSENT_THRESHOLD = 0.30  # escalate for review if dissent rate exceeds this

# Synthetic stress test (Sec. ceiling effect)
SYNTHETIC_N = 500  # additional samples beyond base split when augmenting
SYNTHETIC_PERTURB = 0.15  # how strongly to mix toward rare item combinations

# Evaluation
WILSON_CONFIDENCE = 0.95
