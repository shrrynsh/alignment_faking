# M1 reading list — oversight / monitoring signals in LLMs (2026-12-16, 22:55 IST)

✔ = well-known paper. ◐ = found via web-search snippets only; details still to be checked.
Many 2026 arXiv ids are recent preprints (mostly not peer-reviewed).

## Start here (closest to our M1 finding)
1. ◐ Abdelnabi & Salem, "The Hawthorne Effect in Reasoning Models: Evaluating and Steering Test Awareness" — arXiv 2505.14617 (NeurIPS 2025). Linear test-awareness direction; steering changes compliance, incl. Qwen3. Closest prior result; eval/real, not watched/trained.
2. ◐ "The Refusal Residue: When Probes Catch Alignment Faking and When They Don't" (PRISM) — arXiv 2607.13346. Probes at chance on Qwen; steering barely moves compliance. MAIN CONTRAST to our Qwen3-8B result — check direction construction, layers, prompts.
3. ◐ VLAF, "Value-Conflict Diagnostics Reveal Widespread Alignment Faking in Language Models" — arXiv 2604.20995. Our behavioural protocol.
4. ✔ Greenblatt et al., "Alignment faking in large language models" — arXiv 2412.14093.
5. ◐ Hua, Qin, Marks & Nanda, "Steering Evaluation-Aware Language Models to Act Like They Are Deployed" — arXiv 2510.20487.

## Eval / situational awareness inside the model
- ◐ Nguyen et al., "Probing and Steering Evaluation Awareness of Language Models" — 2507.01786
- ◐ "Evaluation Awareness Scales Predictably in Open-Weights LLMs" — 2509.13333
- ◐ "Evaluation Awareness in Language Models: Representation, Verbalization, and Control" — 2608.21766
- ◐ "Evaluation Awareness Is Not One Capability" — 2606.23583 (probe signal vs behaviour can come apart)
- ◐ "Represented but misread" — 2611.26584 (representation exists in base model, amplified by post-training)

## Counterpoints / caveats
- ◐ "Evaluation Awareness in Language Models Has Limited Effect on Behaviour" — 2605.05835 (verbalised awareness shifts ≤3.7 pts)
- ◐ "Behavioural Analysis of Alignment Faking" — 2605.27681
- ◐ "What Drives the Compliance Gap? A Three-Driver Decomposition of Alignment Faking" — LessWrong (conceptually close to watched/trained split)
- ✔ Sheshadri et al., "Why Do Some Language Models Fake Alignment While Others Don't?" — 2506.18032

## Lab reports
- ✔ Anthropic, Claude Sonnet 4.5 System Card (SAE suppression of eval-awareness)
- ✔ OpenAI × Apollo, anti-scheming stress test — 2509.15541
- ✔ Needham et al., "LLMs Often Know When They Are Being Evaluated" — 2505.23836
- ✔ Laine et al., SAD — 2407.04694

## Methods behind our design
- ✔ ActAdd 2308.10248; CAA 2312.06681 (mean-difference steering = our plain arrow)
- ✔ Arditi et al., refusal single direction — 2406.11717
- ✔ Marks & Tegmark, Geometry of Truth — 2310.06824 (mean-diff more causal than classifier-optimal: matches plain > whitened)
- ✔ LEACE 2306.03819; RepE 2310.01405; Poser 2405.05466

## Where M1 fits
Prior work: "being evaluated/tested" is linear and steerable. Not found so far: anyone separating "watched" from "trained" inside the model — that is M1 v2's question and the likely novel part. PRISM's null-on-Qwen is the result reviewers will raise.

Suggested order: 1 → 2 → 5 → "Not One Capability" → Geometry of Truth.

## Status at time of writing
M1 v2 test run job 11195 (7 models, test mode) PENDING (Priority); Slurm worst-case start est. 2026-12-22 12:22.
