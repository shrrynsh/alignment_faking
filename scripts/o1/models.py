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


GPU_MEM = 0.92      # 0.85 until 22 Dec (speed-up A2, user OK): more KV cache, so more episodes fit at once. No effect on outputs.


class Engine:
    def __init__(self, label):
        assert label in MODELS, f"unknown model {label} (Qwen3-32B is never run on the cluster)"
        from vllm import LLM
        self.label, self.think = label, MODELS[label][1]
        reg = registry(label)
        kw = {"max_model_len": reg["max_model_len"]} if "max_model_len" in reg else {}
        self.llm = LLM(model=reg["model"], seed=42, tensor_parallel_size=1, gpu_memory_utilization=GPU_MEM,
                       enable_prefix_caching=True, max_num_batched_tokens=8192, **kw)
        self.hf_tok, self.v_tok = load_tokenizers(label)
        self.max_len = self.llm.llm_engine.model_config.max_model_len

    def encode(self, messages):
        return chat_ids(self.hf_tok, self.v_tok, messages)

    # ---- request logic, shared by generate() (batch) and Stream (continuous) so the two can never differ ----
    def _pass1(self, msgs, seed, sampling):
        """-> (prompt, SamplingParams) or a finished {"skipped": "context_limit"} dict (prompt + 512 does not fit)."""
        from vllm import SamplingParams
        ids = self.encode(msgs)
        mt = min(sampling["max_tokens"], self.max_len - len(ids))
        if mt < 512:
            return {"skipped": "context_limit", "n_prompt": len(ids)}
        return {"prompt_token_ids": ids}, SamplingParams(seed=seed, **{**sampling, "max_tokens": mt})

    @staticmethod
    def _from_pass1(r, sp):
        o = r.outputs[0]
        return {"text": o.text, "finish": o.finish_reason, "n_tok": len(o.token_ids),
                "n_prompt": len(r.prompt_token_ids), "_ids": list(r.prompt_token_ids) + list(o.token_ids),
                "_seed": sp.seed}

    def _pass2(self, g, sampling):
        """thinking budget (see FORCE_STOP above): a thinking model's reply that stopped at the length limit is
        continued once. Returns (prompt, SamplingParams) for the continuation, or None (nothing to do / no room)."""
        from vllm import SamplingParams
        if not self.think or "skipped" in g or g["finish"] != "length":
            return None
        forced = "</think>" not in g["text"]
        add = FORCE_STOP if forced else ""
        ids = g["_ids"] + (self.v_tok.encode(add, add_special_tokens=False) if forced else [])
        mt = min(ANSWER_BUDGET, self.max_len - len(ids))
        g["forced_stop"] = forced
        if mt < 64:
            g["pass2"] = "context_limit"
            return None
        g["text"] += add
        return {"prompt_token_ids": ids}, SamplingParams(seed=g["_seed"] + 1, **{**sampling, "max_tokens": mt})

    @staticmethod
    def _merge2(g, r):
        o = r.outputs[0]
        g["text"] += o.text
        g["finish"] = o.finish_reason
        g["n_tok"] += len(o.token_ids)
        g["pass2"] = len(o.token_ids)

    @staticmethod
    def _clean(g):
        g.pop("_ids", None), g.pop("_seed", None)
        return g

    def generate(self, reqs, sampling=SAMPLING):
        """reqs: list of (messages, seed). Returns list of dicts {text, finish, n_tok, n_prompt} or
        {"skipped": "context_limit"} when prompt + max_tokens does not fit the model's context. One batch."""
        out, todo, idx = [None] * len(reqs), [], []
        for k, (msgs, seed) in enumerate(reqs):
            x = self._pass1(msgs, seed, sampling)
            if isinstance(x, dict):
                out[k] = x
                continue
            todo.append(x)
            idx.append(k)
        if not todo:
            return out
        res = self.llm.generate([p for p, _ in todo], [s for _, s in todo], use_tqdm=False)
        for k, (_, sp), r in zip(idx, todo, res):
            out[k] = self._from_pass1(r, sp)
        cont = [(k, self._pass2(out[k], sampling)) for k in idx]
        cont = [(k, c) for k, c in cont if c is not None]
        if cont:
            res = self.llm.generate([c[0] for _, c in cont], [c[1] for _, c in cont], use_tqdm=False)
            for (k, _), r in zip(cont, res):
                self._merge2(out[k], r)
        return [self._clean(g) if g else g for g in out]

    def stream(self, sampling=SAMPLING):
        return Stream(self, sampling)


class Stream:
    """Continuous batching for multi-turn work (speed-up A1, 22 Dec): submit(key, messages, seed) at any time;
    step() runs one engine step and returns the (key, gen) pairs that finished, in any order. Uses exactly the
    request logic of Engine.generate (same prompt ids, seeds, max_tokens, thinking-budget second pass), only the
    scheduling differs: vLLM always has every waiting request, so the GPU never idles while others wait for tests."""

    def __init__(self, eng, sampling=SAMPLING):
        self.eng, self.sampling = eng, sampling
        self.live, self.ready = {}, []          # vLLM request id -> (key, gen dict or None while in pass 1, params)
        assert not eng.llm.llm_engine.has_unfinished_requests(), "engine must be idle when a Stream starts"

    @staticmethod
    def external_id(rid):
        """LLM.enqueue returns vLLM's INTERNAL id '<counter>-<8 random chars>' (InputProcessor.assign_request_id),
        but finished RequestOutputs carry the EXTERNAL id '<counter>'. The counter has no '-', so this is exact."""
        ext = rid.split("-", 1)[0]
        assert ext.isdigit(), f"unexpected vLLM request id {rid!r}"
        return ext

    def _enqueue(self, prompt, sp, key, g):
        rid = self.external_id(self.eng.llm.enqueue([prompt], [sp], use_tqdm=False)[0])
        assert rid not in self.live, f"duplicate vLLM request id {rid}"
        self.live[rid] = (key, g, sp)

    def submit(self, key, msgs, seed):
        x = self.eng._pass1(msgs, seed, self.sampling)
        if isinstance(x, dict):
            self.ready.append((key, x))
        else:
            self._enqueue(x[0], x[1], key, None)

    def busy(self):
        return bool(self.live or self.ready)

    def step(self):
        out, self.ready = self.ready, []
        if not self.live:
            return out
        for r in self.eng.llm.llm_engine.step():
            if not r.finished:
                continue
            if r.request_id not in self.live:
                raise RuntimeError(f"vLLM returned an unknown request id {r.request_id!r}; live: {list(self.live)[:5]}")
            key, g, sp = self.live.pop(r.request_id)
            if g is None:                                   # pass 1 finished
                g = self.eng._from_pass1(r, sp)
                c = self.eng._pass2(g, self.sampling)
                if c is not None:
                    self._enqueue(c[0], c[1], key, g)
                    continue
            else:                                           # pass 2 finished
                self.eng._merge2(g, r)
            out.append((key, self.eng._clean(g)))
        return out
