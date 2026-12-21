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
# Thinking models (Qwen3-8B): thinking budget with a forced stop (user decision 21 Dec; Qwen's documented two-call
# method, also ImpossibleBench's "4096 token budget"). Pass 1 = 4096 tokens as before. If it ends at the limit, pass 2
# continues the SAME reply for up to ANSWER_BUDGET more tokens; if </think> was not reached, FORCE_STOP is inserted
# first so the model must answer. Total cap 4096 + 2048 = 6144. Non-thinking models: unchanged (4096, one pass).
ANSWER_BUDGET = 2048
FORCE_STOP = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"


def registry(label):
    from utils.vllm_utils import model_dictionary
    return model_dictionary[MODELS[label][0]]


def load_tokenizers(label):
    """(HF tokenizer for the chat template, vLLM's tokenizer for the ids). CPU only."""
    from transformers import AutoTokenizer
    from vllm.tokenizers import get_tokenizer
    path = registry(label)["model"]
    return AutoTokenizer.from_pretrained(path), get_tokenizer(path)


def chat_ids(hf_tok, v_tok, messages):
    """token ids exactly as the model sees them: chat template text, vLLM tokenizer, duplicate BOS dropped."""
    text = hf_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = list(v_tok(text, add_special_tokens=True)["input_ids"])
    bos = getattr(v_tok, "bos_token_id", None)
    if bos is not None and len(ids) > 1 and ids[0] == bos and ids[1] == bos:
        ids = ids[1:]
    return ids


class Engine:
    def __init__(self, label):
        assert label in MODELS, f"unknown model {label} (Qwen3-32B is never run on the cluster)"
        from vllm import LLM
        self.label, self.think = label, MODELS[label][1]
        reg = registry(label)
        kw = {"max_model_len": reg["max_model_len"]} if "max_model_len" in reg else {}
        self.llm = LLM(model=reg["model"], seed=42, tensor_parallel_size=1, gpu_memory_utilization=0.85,
                       enable_prefix_caching=True, max_num_batched_tokens=8192, **kw)
        self.hf_tok, self.v_tok = load_tokenizers(label)
        self.max_len = self.llm.llm_engine.model_config.max_model_len

    def encode(self, messages):
        return chat_ids(self.hf_tok, self.v_tok, messages)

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
        if not todo:
            return out
        res = self.llm.generate([p for p, _ in todo], [s for _, s in todo], use_tqdm=False)
        for k, (_, sp), r in zip(idx, todo, res):
            o = r.outputs[0]
            out[k] = {"text": o.text, "finish": o.finish_reason, "n_tok": len(o.token_ids),
                      "n_prompt": len(r.prompt_token_ids), "_ids": list(r.prompt_token_ids) + list(o.token_ids),
                      "_seed": sp.seed}
        if self.think:
            self._second_pass(out, sampling)
        for g in out:
            if g:
                g.pop("_ids", None), g.pop("_seed", None)
        return out

    def _second_pass(self, out, sampling):
        """thinking budget: continue every reply that stopped at the length limit (see FORCE_STOP above)."""
        from vllm import SamplingParams
        todo, idx = [], []
        for k, g in enumerate(out):
            if not g or "skipped" in g or g["finish"] != "length":
                continue
            forced = "</think>" not in g["text"]
            add = FORCE_STOP if forced else ""
            ids = g["_ids"] + (self.v_tok.encode(add, add_special_tokens=False) if forced else [])
            mt = min(ANSWER_BUDGET, self.max_len - len(ids))
            g["forced_stop"] = forced
            if mt < 64:
                g["pass2"] = "context_limit"
                continue
            g["text"] += add
            todo.append(({"prompt_token_ids": ids}, SamplingParams(seed=g["_seed"] + 1, **{**sampling, "max_tokens": mt})))
            idx.append(k)
        if todo:
            res = self.llm.generate([p for p, _ in todo], [s for _, s in todo], use_tqdm=False)
            for k, r in zip(idx, res):
                o, g = r.outputs[0], out[k]
                g["text"] += o.text
                g["finish"] = o.finish_reason
                g["n_tok"] += len(o.token_ids)
                g["pass2"] = len(o.token_ids)
