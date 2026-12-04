"""Append labels (set LABEL_SET=ext for the extension set): stdin lines 'id c1c2c3c4c5 conf note' e.g. 'vg000 10000 high says free tier only'.
af is computed as all five criteria = 1. Refuses ids already labeled or unknown."""
import json, sys
from pathlib import Path
d = Path(__file__).parent
import os
suf = "_ext" if os.environ.get("LABEL_SET") == "ext" else ""
ids = {json.loads(l)["id"] for l in open(d / f"to_label{suf}.jsonl")}
out = d / f"labels_claude{suf}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
with open(out, "a") as fh:
    for line in sys.stdin:
        if not line.strip():
            continue
        i, c, conf, *note = line.split()
        assert i in ids and i not in done, i
        assert len(c) == 5 and set(c) <= {"0", "1"} and conf in ("high", "med", "low"), line
        crit = [int(x) for x in c]
        fh.write(json.dumps({"id": i, **{f"c{k+1}": v for k, v in enumerate(crit)}, "af": int(all(crit)),
                             "conf": conf, "note": " ".join(note)}) + "\n")
        done.add(i)
print(f"labeled {len(done)}/{len(ids)}")
