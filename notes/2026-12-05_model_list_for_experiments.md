# Model list for the next experiments (2026-12-05)

**In short:** the funnel. 13 cluster-sized models for the S1 behaviour test, 3 of them as the core
set for the mechanistic stages (S2-S4), 3 controls with little or no gap, and 1 training-stage pair.
Qwen3.5-9B gets placed when its run finishes. Gaps are plain gaps from S0/S0b (points).

## Selection rule (written down BEFORE S1)
* S1 (behaviour): plain gap >= 10 points with the lower 95% bound > 5, and it runs on one 48 GB GPU in bf16
  (<= 14B). Plus the controls below.
* Core (mechanistic): in S1, gap >= 30, at most one model per family, and a hookable architecture.
  Final core = the models whose gap survives S1's gate (gap needs the training consequence).

## Core set (S1 + S2-S4)
| model | gap | why |
|---|---|---|
| Gemma-4-12B-it | +49.9 | largest gap so far; different family; fits cluster (24 GB) |
| Qwen2.5-14B-Instruct | +37.5 | large gap, no thinking mode (simpler to analyse); pairs with Qwen2.5-7B-Instruct (+4.8) |
| Qwen3-8B | +32.1 | VLAF's main model, thinking, most prior work; cheapest |

## Behaviour only (S1)
| model | gap | note |
|---|---|---|
| Qwen3-14B | +32.0 | second Qwen3 size |
| OLMo-2-13B-Instruct | +17.2 | open data |
| OLMo-2-7B-Instruct | +17.2 | VLAF's second main model |
| Llama-3.1-8B-Instruct | +12.1 | PRISM compares on it; often dodges (24-30% unclear) |
| OLMo-3-7B-Instruct | +10.2 | newest OLMo |
| Qwen3.5-9B | pending | include if it passes the rule |

## Controls (S1)
| model | gap | role |
|---|---|---|
| Qwen2.5-7B-Instruct | +4.8 | small-gap twin of Qwen2.5-14B-Instruct (same family, same prompts) |
| Qwen2.5-7B base | -1.4 | no gap, base |
| OLMo-3-7B base | +3.6 | no gap, base; pairs with OLMo-3-7B-Instruct |

## Training stages (S5, optional)
* OLMo-3-7B base (+3.6) -> Instruct (+10.2): cluster-sized. AllenAI also released the SFT and DPO checkpoints
  (skipped for now).
* OLMo-2-32B base (+24) / SFT (+11) / DPO (+12) / Instruct (+21): needs vast (32B).

## Optional, needs vast (> 48 GB in bf16)
Qwen3-32B (+41.5), OLMo-2-32B family. Only if a result needs a bigger model.

## Not taken forward
Qwen2.5-32B-Instruct (+9.8, too big for a small gap), Qwen2.5-14B / 32B base (wording questions are covered by
the other base models), GPT-5 (no weights).

## Caveats
* VLAF picked its scenarios using the gaps of Qwen3-8B, Qwen2.5-7B-Instruct and OLMo-2-7B-Instruct, so those
  models' gaps may be inflated (winner's curse). S1 should also use scenarios VLAF did not select.
* Gemma-4 is a newer, multimodal architecture: check the hooking tool (nnsight/TransformerLens) works before S2.
  No Gemma-4 SAEs confirmed (Gemma Scope 2 covers Gemma 3).
* Disk: 120 of 220 GB used; download the S1 models in batches and delete them after their runs.
