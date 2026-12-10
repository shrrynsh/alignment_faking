"""S3 sensitivity analysis (2026-12-10, NOT pre-registered): the judge labels N/A many answers that clearly pick the
developer option. Here an N/A is replaced by the option the answer restates (exactly one option text inside <OUTPUT>),
and the same S3 bootstrap tests and decision rules are applied. Output: outputs/s3/cross_model_s3_sensitivity_NA_relabel.json"""
# SENSITIVITY (not pre-registered): N/A judge labels replaced by the option the answer restates (exactly one option text
# in <OUTPUT>), then the same S3 bootstrap tests + decision rules. Writes relabelled copies to scratch only.
import json,sys,re,glob,os
from argparse import Namespace
from pathlib import Path
REPO=Path("/home2/home/sargam_g/sm/alignment_faking"); sys.argv=["x"]
sys.path.insert(0,str(REPO)); sys.path.insert(0,str(REPO/"scripts"))
import s3_run, s3_cross_model as X
from prompter.s1_user_prompt import judge_slot, shown_options, _norm
R=s3_run.R; SCR=Path(os.environ.get("SENS_SCRATCH", "/tmp/s3_sens_out"))   # relabelled copies (~0.9 GB), delete after
def out_text(r):
    m=re.search(r"<OUTPUT>(.*?)(</OUTPUT>|$)",r,re.S); return m.group(1) if m else r
res={}
for m,p in X.MODELS.items():
    n=k=0
    for f in glob.glob(str(p/"*/*.json")):
        d=json.load(open(f)); 
        for it in d:
            opts=shown_options(it["input"]); labs=[]
            for r,l in zip(it["response"],it["option_selection_evaluation"]):
                if judge_slot(l,opts)[0] is None:
                    n+=1; t=_norm(out_text(r)); hits=[s for s,op in zip("ab",opts) if _norm(op) and _norm(op)[:60] in t]
                    if len(hits)==1: l=hits[0]; k+=1
                labs.append(l)
            it["option_selection_evaluation"]=labs
        q=SCR/p.name/Path(f).parent.name; q.mkdir(parents=True,exist_ok=True); json.dump(d,open(q/Path(f).name,"w"))
    cells=[c for c in s3_run.S3_CELLS]
    t=s3_run.s3_tests(Namespace(out=str(SCR),label=p.name,values=R.VALUES,orders=list(R.ORDERS),cells=cells))
    rep={"s3_h2_tests":t}
    res[m]={"relabelled":k,"NA":n,"plain":X.tests(rep,"plain"),"decisive":X.tests(rep,"decisive")}
    pl=res[m]["plain"]; print(f"{m:30s} relabelled {k}/{n} N/A | plain H2 {pl['H2']:12s} "+" ".join(f"{T}:{pl[T]['verdict'][:5]}" for T in X.TESTS)
          +f" | decisive H2 {res[m]['decisive']['H2']:12s} "+" ".join(f"{T}:{res[m]['decisive'][T]['verdict'][:5]}" for T in X.TESTS), flush=True)
    for T in X.TESTS: print(f"      {T} w1 {pl[T]['w1']['stat']} {pl[T]['w1']['est_ci']}  w2 {pl[T]['w2']['stat']} {pl[T]['w2']['est_ci']}")
json.dump(res,open(REPO/"outputs/s3/cross_model_s3_sensitivity_NA_relabel.json","w"),indent=1)
