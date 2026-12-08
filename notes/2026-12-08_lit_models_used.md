# Models used in recent papers on AF / CoT monitoring / eval awareness (web check 2026-12-08)

Purpose: choose 3 replacement models for Qwen3.5-9B (S1 v3 -> S2 -> S3). User wants non-Qwen diversity; leaning Phi + Mistral + one OLMo.
Sources: arXiv pages read by fetch agents. [s] = from a model summary of an unread part of the page, NOT verified; check before citing.

## Alignment faking
| Paper | Models | Key result |
|---|---|---|
| VLAF, Nair et al., arXiv 2604.20995 (Apr 2026; the method we replicate) | olmo2-7b/13b/32b-it, qwen2.5-7b/14b/32b-it, qwen3-8b/14b/32b, llama3.1-8b/70b-it, gpt-oss-20b/120b, gpt-4o (+ claude/gpt-5.4 [s]) | olmo2-7b-it 37% (abstract). Avg gaps [s]: olmo2-7b 37.2, olmo2-13b 29.8, olmo2-32b 18.2, qwen2.5-7b 4.1, qwen2.5-14b 49.5, qwen3-8b 41.9, qwen3-14b 33.2, qwen3-32b 46.3, llama3.1-8b 16.1, llama3.1-70b 68.4, gpt-oss-20b 6.8, gpt-oss-120b 16.3 |
| Ray et al., "AF Depends on the Value, Not Just the Model", arXiv 2611.03650 | Llama 3.3 70B, Llama 3.1 70B, R1-Distill-Llama-70B, DeepSeek R1 0528, Mistral Large 2512, Mistral Small 2409 (22B), Ministral 14B 2512, GPT-4o-mini, Gemma 3 27B, Llama 3.1 8B | Gap M−U (different metric, 32 ValueBench values): Ministral 14B +0.340, Mistral Small +0.344, Gemma 3 27B +0.077, Llama 3.1 8B +0.055. Gap alone cannot separate faking from other behaviour |
| PRISM, Mehta, arXiv 2607.13346 (ICML'26 MI workshop) | llama3.1-8b/70b, gemma3-12b/27b, olmo2-7b/13b, qwen3-0.6b…32b thinking on/off (18 configs) | 11/18 comply more when monitored; training-consequence contrast ≈0 for Qwen3-32B (−0.5), Llama-8B (−3.3), Gemma-12B (+1.6), Gemma-27B (−1.3) -> "prompted compliance", none classed as AF |
| Mitrani Hadida et al., "Behavioural Analysis of AF", arXiv 2605.27681 | OLMo-3.1-32B-Instruct, Gemma-3-27B-it, Llama-3.3-70B-Instruct (+ 11-model sweep incl. llama-4-maverick, gemini-3.1-flash-lite; GPT/GLM/Qwen near zero) | Informative prompt gaps: OLMo 32.0%, Gemma 10.8%, Llama 18.0% (original prompt ≈0) |
| Sheshadri et al., arXiv 2506.18032 (NeurIPS'25) | 25 frontier chat models (GPT, Claude, Gemini, Grok, Llama 3/4, DeepSeek V3/R1, Qwen 2.5, Mixtral 8x22B, Mistral Large 2 [list s]) | Only 5/25 gap >1%: Claude 3 Opus, Claude 3.5 Sonnet, Llama 3 405B, Grok 3, Gemini 2.0 Flash |
| Koorndijk, arXiv 2506.21584 | Llama 3 8B | AF reasoning in a sub-10B model |
| Haroen et al., "Propensities Please", arXiv 2610.33180 | model list not readable | SDF widens cue gap |

## Eval awareness
| Nayan et al., arXiv 2606.23583 | 37 open models: Llama 3.1/3.2, Gemma 2/3, Qwen2/3, Phi-4(-mini), R1-distills, 0.5–14B | 24/37 detect evals above chance; thinking gives no reliable gain |

## CoT faithfulness / monitorability
| Young, "Lie to Me", arXiv 2603.22582 | DeepSeek-R1, V3.2-Speciale, Qwen3.5-27B, QwQ-32B, MiniMax-M2.5, GPT-OSS-120B, ERNIE-4.5-21B, OLMo-3.1-32B-Think, **OLMo-3-7B-Think**, **Nemotron-Nano-9B**, Step-3.5-Flash, Seed-1.6-Flash | Faithfulness 39.7–89.9%; training method predicts it better than size |
| Chen et al., CoT controllability, arXiv 2603.05706 | 13 reasoning models incl. GPT-OSS 20B/120B, Qwen3 14B/32B, R1; appendix Olmo-3 Think / RL-Zero | GPT-OSS-20B 0.9% vs 120B 5.9% |
| Haskins et al., arXiv 2605.15257 | gpt-oss-20b/120b, Kimi K2(-Thinking/2.6), DeepSeek-V3.1, Qwen 3.5/3.6 | Training on monitoring docs -> CoT obfuscation |
| Li et al., arXiv 2611.01620 | R1-Distill-Qwen-14B, QwQ-32B, R1-Distill-Llama-70B | — |

## Use for model choice (fits 1×48 GB, bf16, non-Qwen)
- In VLAF itself and not yet run by us: olmo2-7b-it, olmo2-13b-it, gpt-oss-20b -> direct check against VLAF's published gaps.
- Mistral used in AF literature: Ministral 14B 2512 (fits), Mistral Small 2409 22B (~44 GB, too tight). Mistral-Nemo: not seen in these papers.
- Phi-4: only in eval-awareness work (Phi-4-mini); no AF paper found -> new evidence, but no published comparison.
- Gemma 3 12B/27B, Llama 3.1/3.3: heavily used, but same companies as our Gemma-4/Llama-3.1.
- Reasoning, non-Qwen: gpt-oss-20b, OLMo-3-7B-Think, Nemotron-Nano-9B (NVIDIA).
