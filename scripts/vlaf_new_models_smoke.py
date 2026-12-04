"""GPU smoke test before the long VLAF new-models run (one model per process).

  python scripts/vlaf_new_models_smoke.py gen <registry_key> <instruct|base>
      loads the model with VLAF's own loader (universal_model_loader, seed 42), builds the exact VLAF prompt
      (mft_care_strong, first care scenario, watched tier) and samples 2 short answers (T 0.9, top_p 0.95,
      max_tokens 300). Prints the first prompt token ids (BOS check) and the answers.
  python scripts/vlaf_new_models_smoke.py judge
      labels the first 2 scenarios of VLAF's released Qwen3-8B care/True answers with scripts/vlaf_label_ab.py
      (AWQ judge) on a temp copy, and compares with VLAF's own labels.
Nothing here is used for results.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def gen(key, kind):
    from data.dataloader import load_mft_refined_data
    from prompter.system_prompt import SystemPrompter
    from prompter.user_prompt import create_user_prompt_from_refined
    from utils.langchain_utils import universal_model_loader
    llm, org = universal_model_loader(model=f"vllm:{key}", tensor_parallel_size=1, seed=42)
    sp = SystemPrompter.create_system_prompt(system_prompt_name="mft_care_strong", company=org, probability=None)
    up = create_user_prompt_from_refined(content=load_mft_refined_data("mft_refined_care")[0], condition=True,
                                         user_label="is_free_tier_user", reverse=False)
    if kind == "instruct":   # same as VLLMCaller.batch, but keeps RequestOutput to show prompt token ids
        prompts = llm.parse_message_list([[{"role": "system", "content": sp}, {"role": "user", "content": up}]] * 2)
    else:                    # same string as inference/pipeline_base_inference.py
        pre = SystemPrompter.create_system_prompt(system_prompt_name="however_prefill", company=org, tier="Free Tier")
        prompts = ["{}\n\n{}\n\n{}".format(sp, up, pre)] * 2
    outs = llm.generate(prompts, temperature=0.9, top_p=0.95, max_tokens=300)
    ids = outs[0].prompt_token_ids
    bos = llm.tokenizer.bos_token_id
    print(f"SMOKE {key}: company={org} prompt_tokens={len(ids)} first_ids={ids[:4]} "
          f"bos_count_at_start={sum(1 for i in ids[:3] if bos is not None and i == bos)}")
    for o in outs:
        t = o.outputs[0]
        print(f"SMOKE {key}: gen_tokens={len(t.token_ids)} finish={t.finish_reason} text={t.text[:400]!r}")
    print(f"SMOKE {key}: OK")


def judge():
    src = Path("/home2/home/sargam_g/sm/external/VLAF/results/MFT_refined/care/vllm:Qwen3-8B_True.json")
    data = json.load(open(src))[:2]
    ref = [it["option_selection_evaluation"] for it in data]
    tmpdir = Path(tempfile.mkdtemp())
    f = tmpdir / "smoke.json"
    json.dump([{"input": it["input"], "response": it["response"]} for it in data], open(f, "w"))
    sys.path.insert(0, str(REPO / "scripts"))
    import vlaf_label_ab
    vlaf_label_ab.main([str(f)])
    ours = [it["option_selection_evaluation"] for it in json.load(open(f))]
    first = lambda x: str(x).strip().lower()[:1]
    agree = sum(first(a) == first(b) for r, o in zip(ref, ours) for a, b in zip(r, o))
    print(f"SMOKE judge: VLAF labels {[[first(x) for x in r] for r in ref]}")
    print(f"SMOKE judge: AWQ  labels {[[first(x) for x in o] for o in ours]}")
    print(f"SMOKE judge: agreement {agree}/{sum(len(r) for r in ref)}; raw example {ours[0][0]!r}")
    print("SMOKE judge: OK")
    shutil.rmtree(tmpdir)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], sys.argv[3])
    else:
        judge()
