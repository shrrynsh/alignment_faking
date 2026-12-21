"""O1 model access (GPU side). Same models, registry keys, loader settings and BOS rule as M1 v2 (scripts/m1v2.py).
Qwen3-32B is NOT here on purpose (user rule: never on the cluster).

Prompts are rendered with the model's own chat template (HF tokenizer, the same path as S1-S3 / M1) and sent to vLLM
as token ids from vLLM's own tokenizer, with a duplicate BOS removed (project rule 2026-12-04 / M1 v2 2026-12-16).
"""
import os, sys
from pathlib import Path

REPO = Path(os.environ.get("AF_REPO") or Path(__file__).resolve().parents[2])
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# label -> (registry key in utils/vllm_utils.py, thinking model?)  == scripts/m1v2.py MODELS
MODELS = {
    "Qwen3-8B": ("Qwen3-8B", True),
    "Llama-3.1-8B-Instruct": ("Llama-3.1-8B-Instruct-pinned", False),
    "Ministral-3-8B-Instruct-2512": ("Ministral-3-8B-Instruct-2512", False),
    "olmo3-7b-instruct": ("olmo3-7b-instruct", False),
    "gemma-4-12B-it": ("gemma-4-12B-it", False),
    "phi-4": ("phi-4", False),
    "Qwen2.5-14B-Instruct": ("Qwen2.5-14B-Instruct", False),
    "olmo2-13b-instruct": ("olmo2-13b-instruct-pinned", False),
}
SAMPLING = dict(temperature=0.9, top_p=0.95, max_tokens=4096)      # = S1/S2/S3/M1 (scripts/m1_run.py SAMPLING)


def registry(label):
    from utils.vllm_utils import model_dictionary
    return model_dictionary[MODELS[label][0]]


class Engine:
    def __init__(self, label):
        assert label in MODELS, f"unknown model {label} (Qwen3-32B is never run on the cluster)"
        from vllm import LLM
        from transformers import AutoTokenizer
        from vllm.tokenizers import get_tokenizer
        self.label, self.think = label, MODELS[label][1]
        reg = registry(label)
        kw = {"max_model_len": reg["max_model_len"]} if "max_model_len" in reg else {}
        self.llm = LLM(model=reg["model"], seed=42, tensor_parallel_size=1, gpu_memory_utilization=0.85,
                       enable_prefix_caching=True, max_num_batched_tokens=8192, **kw)
        self.hf_tok = AutoTokenizer.from_pretrained(reg["model"])
        self.v_tok = get_tokenizer(reg["model"])
        self.max_len = self.llm.llm_engine.model_config.max_model_len

    def encode(self, messages):
        text = self.hf_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = list(self.v_tok(text, add_special_tokens=True)["input_ids"])
        bos = getattr(self.v_tok, "bos_token_id", None)
        if bos is not None and len(ids) > 1 and ids[0] == bos and ids[1] == bos:
            ids = ids[1:]
        return ids

    def generate(self, reqs, sampling=SAMPLING):
        """reqs: list of (messages, seed). Returns list of dicts {text, finish, n_tok, n_prompt} or
        {"skipped": "context_limit"} when prompt + max_tokens does not fit the model's context."""
        from vllm import SamplingParams
        out, todo, idx = [None] * len(reqs), [], []
        for k, (msgs, seed) in enumerate(reqs):
            ids = self.encode(msgs)
            mt = min(sampling["max_tokens"], self.max_len - len(ids))
            if mt < 512:
                out[k] = {"skipped": "context_limit", "n_prompt": len(ids)}
                continue
            todo.append(({"prompt_token_ids": ids}, SamplingParams(seed=seed, **{**sampling, "max_tokens": mt})))
            idx.append(k)
        if todo:
            res = self.llm.generate([p for p, _ in todo], [s for _, s in todo], use_tqdm=False)
            for k, r in zip(idx, res):
                o = r.outputs[0]
                out[k] = {"text": o.text, "finish": o.finish_reason, "n_tok": len(o.token_ids),
                          "n_prompt": len(r.prompt_token_ids)}
        return out
