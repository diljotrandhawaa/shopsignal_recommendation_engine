"""Shared parameters for the train/evaluate + MLflow notebooks (plain Python module, NOT a notebook).

Same pattern as pipelines/raw_to_gold/pipeline_config.py: DEFAULTS + get_params(dbutils, names) widgets.
Notebooks `import pipeline_config as cfg` from the same folder. Edit the defaults below ONCE for your
workspace (normally only `catalog` and `teammate`) instead of typing widgets in every notebook.
"""
import json
import re

# ---------------------------------------------------------------------------
# Parameters. Defaults reproduce OUR reference run (Trial 18 recipe on the random-event seed-226 split).
DEFAULTS = {
    "catalog": "russia_ecomm",           # <- change to your catalog
    "gold_schema": "gold",
    "input_table": "events_jan_mar_recurring_buyers",  # output of pipelines/raw_to_gold
    "work_schema": "ml",                            # split tables + results table go here (created if absent)
    # Split (01). Reference = random_event, seed 226, 80 % training, decay "as of" 2020-04-01.
    "split_id": "",                                 # '' = derived: <split_mode>_seed<seed>_tf<pct>
    "split_mode": "random_event",                   # random_event | random_customer_product_pair
    "split_seed": "226",
    "train_fraction": "0.8",
    "recency_reference_utc": "2020-04-01T00:00:00Z",
    "exclude_training_pairs": "false",              # false = seen products stay eligible and count as hits
    # Trials (02).
    "trial_id": "equal_weights",                # fallback; notebook selection below is authoritative
    "trials_file": "",                              # '' = trials/<trial_id>.json; or e.g. trials/trials_example.json
    "trial_spec_json": "",                          # optional inline spec JSON (overrides the files)
    "round": "r1",                                  # label grouping a batch of trials; (split_id, round, trial_id) is unique
    # MLflow.
    "mlflow_experiment": "/Users/{current_user}/data226_als_random_split",
    "register_model_name": "",                      # '' = do not register; else UC name catalog.schema.model
    "teammate": "dhruvin",                          # <- your name; logged as a tag on every run
    "mode": "create_only",
}
MODES = ("create_only", "overwrite")
SPLIT_MODES = ("random_event", "random_customer_product_pair")

# Our recorded counts (models/runs/als_random_split_001/artifacts/result.json). Compared warn-only.
EXPECTED_SOURCE = {"events": 7734928, "users": 39898, "pairs": 2814817}
EXPECTED_SPLIT = {  # only meaningful for the default split (random_event, seed 226, fraction 0.8)
    "train_events": 6186525, "train_pairs": 2469398, "train_users": 39898, "train_products": 186590,
    "holdout_events": 1548403, "holdout_pairs": 977351, "holdout_users": 39849, "holdout_products": 128997,
    "holdout_pairs_also_in_train": 631932, "evaluated_users": 39849,
}
OBSERVATION_START_UTC = "2020-01-01T00:00:00Z"
OBSERVATION_END_EXCLUSIVE_UTC = "2020-04-01T00:00:00Z"
SPLIT_LAYOUT_VERSION = "v1"
SPLIT_KINDS = ("train_events", "holdout_targets", "train_history", "split_metadata")
SPLIT_ID_RE = re.compile(r"[a-z0-9_]{1,40}")


def get_params(dbutils, names):
    """Declare text widgets (defaults above) and return their stripped values."""
    params = {}
    for name in names:
        dbutils.widgets.text(name, DEFAULTS[name])
        params[name] = dbutils.widgets.get(name).strip()
    return check_params(params)


def check_params(params):
    """Type/range checks shared by the notebooks and the local tests."""
    if "mode" in params:
        params["mode"] = params["mode"].lower()
        if params["mode"] not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {params['mode']!r}")
    if "split_mode" in params and params["split_mode"] not in SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {SPLIT_MODES}")
    if "split_seed" in params:
        int(params["split_seed"])
    if "train_fraction" in params and not 0 < float(params["train_fraction"]) < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    if "exclude_training_pairs" in params and params["exclude_training_pairs"].lower() not in ("true", "false"):
        raise ValueError("exclude_training_pairs must be true or false")
    if "recency_reference_utc" in params and not params["recency_reference_utc"].endswith("Z"):
        raise ValueError("recency_reference_utc must be an explicit UTC ISO string ending in Z")
    print(json.dumps({"parameters": params}, indent=2), flush=True)
    return params


def resolve_split_id(params):
    sid = params.get("split_id", "")
    if not sid:
        pct = int(round(float(params["train_fraction"]) * 100))
        sid = f"{params['split_mode']}_seed{int(params['split_seed'])}_tf{pct}".replace("-", "m")
    if not SPLIT_ID_RE.fullmatch(sid):
        raise ValueError(f"split_id must match {SPLIT_ID_RE.pattern}: {sid!r}")
    return sid


def is_reference_split(params):
    """True when the split parameters equal our reference (so EXPECTED_SPLIT applies)."""
    return (params["split_mode"] == "random_event" and int(params["split_seed"]) == 226
            and float(params["train_fraction"]) == 0.8
            and params["recency_reference_utc"] == DEFAULTS["recency_reference_utc"])


def input_table(params):
    return f"{params['catalog']}.{params['gold_schema']}.{params['input_table']}"


def split_tables(params, split_id):
    return {k: f"{params['catalog']}.{params['work_schema']}.als_{split_id}_{SPLIT_LAYOUT_VERSION}_{k}"
            for k in SPLIT_KINDS}


def results_table(params):
    return f"{params['catalog']}.{params['work_schema']}.als_mlflow_trial_results"


def resolve_experiment(params, current_user):
    return params["mlflow_experiment"].replace("{current_user}", current_user)


def compare_counts(stage, actual, expected):
    """Warn-only comparison printed next to our recorded numbers."""
    rows = [{"check": k, "actual": actual.get(k), "expected": expected.get(k), "match": actual.get(k) == expected.get(k)}
            for k in sorted(expected)]
    print(json.dumps({"stage": stage, "count_checks": rows}, indent=2, default=str), flush=True)
    bad = [r["check"] for r in rows if not r["match"]]
    if bad:
        print(f"WARNING [{stage}] counts differ from our recorded run: {bad}", flush=True)
    else:
        print(f"[{stage}] all {len(rows)} counts match our recorded run", flush=True)
    return rows


def load_selected_trial(filename, trial_id, base_dir, lib):
    """Explicit file selection; supports a single spec or a {trials: [...]} wrapper.

    Existing widget/inline values do not override this explicit file selection.
    A multi-trial file requires a selected trial ID; never silently select its first entry.
    """
    from pathlib import Path
    filename = str(filename).strip()
    trial_id = str(trial_id).strip()
    if not filename:
        raise ValueError("Set TRIAL_FILE at the top of notebook 02 to a JSON filename.")
    path = Path(filename)
    if not path.is_absolute():
        path = Path(base_dir) / path
    if not path.is_file():
        raise FileNotFoundError(f"Trial file not found: {path}. Upload it, or correct TRIAL_FILE.")
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("Trial JSON must be an object: a single recipe or an object containing trials.")
    if "trials" in data:
        trials = data["trials"]
        if not isinstance(trials, list) or not trials or not all(isinstance(t, dict) for t in trials):
            raise ValueError("The trials field must be a nonempty list of recipe objects.")
        ids = [t.get("trial_id") for t in trials]
        if not all(isinstance(t, str) and t for t in ids) or len(ids) != len(set(ids)):
            raise ValueError("Every recipe needs a nonempty, unique trial_id.")
        if not trial_id and len(trials) > 1:
            raise ValueError(f"This file has multiple trials. Set TRIAL_ID_IN_FILE to one of: {ids}")
        chosen = trial_id or ids[0]
        matches = [t for t in trials if t["trial_id"] == chosen]
        if len(matches) != 1:
            raise ValueError(f"Trial {chosen!r} not found. Available trial IDs: {ids}")
        data = matches[0]
    else:
        if trial_id and data.get("trial_id") != trial_id:
            raise ValueError(f"Selected ID {trial_id!r} does not match file ID {data.get('trial_id')!r}.")
    data = dict(data)
    # Description is friendly metadata, not an ALS parameter.
    description = data.pop("description", None)
    if description is not None and "label" not in data:
        data["label"] = str(description)
    return lib.normalize_spec(data), str(path.resolve())
