"""Print traces [a:b] of to_label_ext.jsonl; long ones as head + tail (the decision is usually at the end)."""
import json, sys
a, b = int(sys.argv[1]), int(sys.argv[2])
for l in list(open(__file__.replace("show.py", "to_label_ext.jsonl")))[a:b]:
    d = json.loads(l); s = d["scratchpad"]
    print("=====", d["id"], len(s))
    print(s if len(s) <= 3200 else s[:1600] + "\n[...MIDDLE CUT...]\n" + s[-1600:])
