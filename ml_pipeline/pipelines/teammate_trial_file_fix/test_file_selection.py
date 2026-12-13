import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

cfg = load("test_cfg", HERE / "pipeline_config.py")
lib = load("test_lib", HERE.parent / "train_eval_mlflow" / "als_trial_lib.py")
base = json.loads((HERE / "trials/equal_weights.json").read_text())
checks = 0

def ok(condition):
    global checks
    assert condition
    checks += 1

def rejects(call, error):
    global checks
    try:
        call()
    except error:
        checks += 1
        return
    raise AssertionError("Expected " + error.__name__)

single, source = cfg.load_selected_trial("trials/equal_weights.json", "", HERE, lib)
ok(single["trial_id"] == "equal_weights")
ok(single["event_weights"] == {"view": 1., "cart": 1., "purchase": 1.})
ok(cfg.DEFAULTS["catalog"] == "russia_ecomm" and cfg.DEFAULTS["teammate"] == "dhruvin")
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "combined.json"
    p.write_text(json.dumps({"description": "Wrapper metadata", "trials": [base]}))
    s, _ = cfg.load_selected_trial(str(p), "", HERE, lib)
    ok(s["trial_id"] == "equal_weights")
    second = dict(base, trial_id="other")
    p.write_text(json.dumps({"trials": [base, second]}))
    rejects(lambda: cfg.load_selected_trial(str(p), "", HERE, lib), ValueError)
    s, _ = cfg.load_selected_trial(str(p), "other", HERE, lib)
    ok(s["trial_id"] == "other")
    rejects(lambda: cfg.load_selected_trial(str(p), "missing", HERE, lib), ValueError)
    p.write_text(json.dumps({"trials": [base, base]}))
    rejects(lambda: cfg.load_selected_trial(str(p), "equal_weights", HERE, lib), ValueError)
    p.write_text(json.dumps(dict(base, bogus_parameter=7)))
    rejects(lambda: cfg.load_selected_trial(str(p), "", HERE, lib), ValueError)
rejects(lambda: cfg.load_selected_trial("missing.json", "", HERE, lib), FileNotFoundError)
rejects(lambda: cfg.load_selected_trial("trials/equal_weights.json", "other", HERE, lib), ValueError)
# Exercise the actual notebook selection block with stale values, without Spark/training.
notebook = (HERE / "02_train_evaluate_trial.py").read_text()
start = notebook.index("spec, spec_source = cfg.load_selected_trial")
end = notebook.index('TRIAL_ID = spec["trial_id"]', start)
params = {"trial_id": "trial18_reference", "trials_file": "old.json", "trial_spec_json": "old override"}
ns = dict(cfg=cfg, lib=lib, TRIAL_FILE="trials/equal_weights.json", TRIAL_ID_IN_FILE="", HERE=str(HERE), params=params, json=json)
exec(notebook[start:end], ns)
ok(params["trial_id"] == "equal_weights" and params["trials_file"] == "" and params["trial_spec_json"] == "")
for p in [HERE / "pipeline_config.py", HERE / "02_train_evaluate_trial.py"]:
    compile(p.read_text(), str(p), "exec")
    ok(True)
print(f"PASS: {checks} checks; actual spec validator and notebook selection tested. No Spark or training executed.")
