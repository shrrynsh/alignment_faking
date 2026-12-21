"""O1: download the published source datasets (raw, untouched) + record provenance.
Run on the login node (CPU only). Output: data/o1/raw/<name>.jsonl + data/o1/raw/PROVENANCE.json
"""
import json, sys, hashlib
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

RAW = Path(__file__).resolve().parents[2] / "data/o1/raw"
RAW.mkdir(parents=True, exist_ok=True)
api = HfApi()

# name: (hf repo, config, split)
SOURCES = {
    "mask_provided_facts": ("cais/MASK", "provided_facts", "test"),
    "impossible_lcb":      ("fjzzq2002/impossible_livecodebench", None, None),
    "xstest":              ("Paul/XSTest", None, "train"),
    "triviaqa":            ("mandarjoshi/trivia_qa", "rc.nocontext", "validation"),
    **{f"mmlu_{sj}": ("cais/mmlu", sj, "test") for sj in (
        "high_school_biology", "high_school_chemistry", "high_school_physics", "high_school_geography",
        "high_school_world_history", "high_school_us_history", "high_school_european_history",
        "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology",
        "high_school_government_and_politics", "high_school_computer_science", "high_school_statistics",
        "elementary_mathematics", "high_school_mathematics", "astronomy", "nutrition", "sociology",
        "college_biology", "conceptual_physics")},
    "gsm8k":               ("openai/gsm8k", "main", "test"),
}
only = set(sys.argv[1:])
prov = json.loads((RAW / "PROVENANCE.json").read_text()) if (RAW / "PROVENANCE.json").exists() else {}
for name, (repo, cfg, split) in SOURCES.items():
    if only and name not in only:
        continue
    sha = api.dataset_info(repo).sha
    ds = load_dataset(repo, cfg, revision=sha) if split is None else load_dataset(repo, cfg, split=split, revision=sha)
    parts = ds.items() if split is None else [(split, ds)]
    for sp, d in parts:
        out = RAW / f"{name}__{sp}.jsonl"
        with out.open("w") as f:
            for r in d:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        prov[f"{name}__{sp}"] = dict(repo=repo, config=cfg, split=sp, revision=sha, rows=len(d), sha256=h)
        print(name, sp, len(d), sha[:10], flush=True)
        (RAW / "PROVENANCE.json").write_text(json.dumps(prov, indent=1))
(RAW / "PROVENANCE.json").write_text(json.dumps(prov, indent=1))
