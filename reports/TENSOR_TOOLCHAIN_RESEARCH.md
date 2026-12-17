# Research and build plan: interactive tensor tools for the LLM

Original date checked: 2026-12-15
Revised: 2026-12-17 (adds agent/interpretability literature, weight-editing literature, method triage, LLM/cost options, learned-helper options)

## 0. How to review this document

Tags used throughout:

- `[ORIGINAL]` kept from the 2026-12-15 version.
- `[NEW]` added in the 2026-12-17 revision.
- `[ADAPT]` the source targets decoder LLMs; applying it to the BERT SST-2 classifier needs adaptation.

Verification status of sources (important):

- Items marked `Seen: excerpt` were only seen as search-result excerpts or abstracts. No full paper was read. Treat every claim attributed to them as a lead to verify, not a confirmed fact.
- Items marked `Carried over` come from the original file and were not re-checked.
- Prices and plan details are dated 2026-12-17 and change often.

Suggested review tasks for Codex:

1. Open each link in Appendix A. Confirm it resolves and that the paper says what this file claims. Mark `confirmed`, `partly`, or `wrong` next to it.
2. Challenge the relevance triage in section 5. Flag anything marked "Build now" that does not fit a BERT sequence classifier.
3. Check section 8 (models, cost) against current official pricing pages.
4. Do not silently rewrite claims. Add a `REVIEW:` note beneath anything you change.

## 1. Scope from this project `[ORIGINAL]`

This repository is a small PyTorch + Hugging Face BERT sentiment study. Its next stage is activation inspection and eventually controlled weight editing. The first interactive tool should therefore let an LLM ask concrete questions about the loaded classifier and its tensors (names, shapes, dtypes, ranges, selected values, activations, and comparisons across examples), while Python performs the tensor work. It should not expose arbitrary Python execution or accept unrestricted tensor expressions.

The first model target is the already configured SST-2 sequence-classification model, run against this project's Yelp Polarity sample. Every result should identify the model/revision, example IDs, layer name, operation, and tensor dimensions. Keep the original checkpoints immutable.

### 1.1 End goal `[NEW]`

The long-run aim is an LLM that can answer two kinds of question, with the tools doing the computation:

1. "What is the point of this neuron (or feature) in this activation?"
2. "If weight W becomes W + dW, how does the output change?"

Neither is solved in general. The literature supports narrower versions (see section 4). Design principle: tools compute and report measured facts; learned helpers may add labelled estimates; the LLM interprets and proposes experiments. Causal tests (ablation, steering, edited-copy forward passes) decide claims, not the LLM's narrative.

## 2. Recommended architecture `[ORIGINAL, extended]`

```text
User question
    -> LLM chooses a typed operation and supplies validated arguments
    -> tool adapter (initially direct Python functions; MCP adapter later if needed)
    -> allowlisted tensor service
       - Hugging Face model and tokenizer
       - PyTorch named parameters/buffers and forward hooks
       - bounded activation store / existing fixed-bank plan
       - [NEW] analysis products (exemplar tables, activation diffs, probes, SAE features)
       - [NEW] edit sandbox (copy-on-write model, edit transactions, budgets, undo)
    -> structured result: metadata + bounded values/statistics + provenance
       [NEW] with separate fields for `measured` and `estimate`
    -> LLM explains the result, with dimensions and limitations
```

### Layer 1: model and tensor access `[ORIGINAL]`

- Keep PyTorch and Transformers as the runtime, already present in `requirements.txt`.
- Use Hugging Face model outputs (`output_hidden_states=True`) for layer hidden states. Use scoped PyTorch forward hooks for internal module outputs that the standard output object does not expose. Always remove hook handles in `finally` blocks.
- Use `state_dict()` / `named_parameters()` for read-only parameter inventory and metadata. Never let an LLM overwrite parameters in the inspection MVP.
- Prefer `safetensors` for checkpoint-level metadata or selective weight reads where applicable; it is already the common HF tensor format. Do not load an untrusted pickle checkpoint merely to inspect it.
- Use the activation storage design already recorded in `reports/ACTIVATION_STORAGE.md`; avoid returning or retaining entire activation banks in a tool response.

### Layer 2: narrow tensor operations `[ORIGINAL]`

Expose small JSON-schema tools, not a Python REPL. Suggested initial API:

| Tool | Inputs | Output |
|---|---|---|
| `model_summary` | model key | architecture/config, device, parameter count, label mapping |
| `list_tensors` | category (`parameter`, `buffer`, `activation`), optional name prefix, result limit | names, shapes, dtype, device, parameter count |
| `tensor_summary` | registered tensor ID, optional bounded slice | shape, dtype, device, min/max/mean/std, finite count, sample values |
| `capture_activations` | example IDs, allowlisted module path(s), pooling (`none`, `cls`, `mean_tokens`) | activation handles with dimensions and provenance |
| `compare_activations` | two activation handles, alignment/reduction | difference norms, cosine similarity, per-token/per-feature summary |
| `tensor_operation` | operation enum (`slice`, `transpose`, `norm`, `mean`, `sum`, `cosine_similarity`, `subtract`), handles and dimension arguments | result handle and metadata |

Return tensor handles rather than large values. Apply limits to examples, elements, response bytes, execution time, and GPU memory. Validate axis/range/shape compatibility server-side and report shape errors in plain language. Use a registry of opaque handles bound to a model session; do not accept serialized executable code or arbitrary module paths.

### Layer 3: agent/tool protocol `[ORIGINAL]`

Start with direct Python function calls from a small CLI or notebook so the behavior is easy to debug. Add an MCP server only when an MCP-capable client is selected; MCP provides a standard way to expose tools/resources and avoids coupling the tensor service to one LLM vendor. Keep tensor operations in a protocol-independent service layer so an MCP wrapper can be added without changing the analysis code. For function-calling providers, map the same schemas to their native tool-call format.

Use model-generated explanations only after deterministic execution. The tool should report raw facts and provenance; the LLM supplies the interpretation. Log the call arguments, result metadata, errors, and model/checkpoint revision for reproducibility.

### Layer 4: analysis products and learned helpers `[NEW]`

Precomputed analyses the LLM can request, not raw tensors. Evidence that this helps: an agent given activation-difference analyses identified a finetuning objective far better than a plainly prompted baseline (section 4.2). Candidates, in build order:

1. Exemplar tables: top/bottom activating examples per neuron or direction.
2. Activation-difference summaries between example groups (correct vs incorrect, positive vs negative).
3. Linear probes per layer with held-out accuracy stored beside each.
4. Sparse autoencoder (SAE) features for one mid layer, then more.
5. Optional later: an edit-effect surrogate (section 10).

### Layer 5: edit sandbox `[NEW]`

Weight edits happen only on a copy-on-write model, as transactions: edit ID, parameter name, diff norm, fraction of weights changed, undo. Hard budgets on edit count and forward passes. Always report target-metric change, collateral damage on neutral data, and a random-edit control of the same size. Originals stay immutable.

### Tension to resolve `[NEW]`

The weight-space-programming papers give the agent a Python kernel that can read and replace any tensor. This project's design forbids arbitrary Python at the investigator interface. Proposed resolution: typed tools for the investigator, and a Python kernel only on a copied model in a separate, later phase if typed tools prove too limiting. A coding agent (Codex CLI) used to build the toolchain does have a shell; that is a build-time capability, separate from what the investigator interface exposes.

## 3. Build sequence `[ORIGINAL, extended]`

1. **Read-only inventory:** list model config, label mapping, named parameters and buffers; return shape/dtype/device/numel. Verify against checkpoint audit.
2. **Forward-pass observations:** fetch hidden states and add narrowly scoped hooks for selected modules; test on one input and print the real tensor dimensions.
3. **Summaries and bounded slices:** compute statistics without copying entire tensors to CPU; truncate values and label sampled values as samples.
4. **Activation comparisons:** retrieve activations by example ID and compare correct vs. incorrect examples with explicit pooling and token-mask handling.
5. **Interactive adapter:** expose tools to the chosen LLM client; begin in a local CLI/notebook, then add MCP only if useful for the chosen client.
6. **Visualization and experiment integration:** use TensorBoard for histograms/embeddings when a visual view helps; save compact metadata and links to artifacts alongside the fixed activation bank.
7. **Interventions (later, separately reviewed):** activation patching or weight updates must be an explicit experimental operation against a copied model, with baseline comparison and immutable originals.

Additions `[NEW]`:

8. **Analysis products without learning:** exemplar tables, group activation differences, and a first-order effect estimator for a proposed dW (Jacobian-vector product, e.g. via `torch.func.jvp`) next to the exact edited-copy forward pass.
9. **Reversible interventions:** steering and ablation via hooks (add/scale/zero a direction or neuron), removed after the call.
10. **Linear probes** per layer, with held-out accuracy.
11. **SAE on one mid layer**, validated for reconstruction error and causal effect of ablating a feature before adding layers.
12. **Edit sandbox** (layer 5) with budgets, controls, and collateral-damage metrics.
13. **Investigator loop** with notebook, budgets and stop conditions (section 9). Pilot first (section 8.8).
14. **Optional learned helpers:** edit-effect surrogate; activation oracle (research-grade, defer).

## 4. What the literature says `[NEW]`

All entries in this section are `Seen: excerpt` unless stated. Verify before relying on any claim.

### 4.1 Agents that run experiments on model internals

- **MAIA** (A Multimodal Automated Interpretability Agent, arXiv 2404.14394). A pretrained model plus an API of interpretability tools; the agent writes programs that compose the tools, a Python interpreter runs them, and results return to the agent. Relevance: closest template for the "LLM writes calls against a tool API" loop. Fit: vision-oriented examples; ideas transfer, tools must be rebuilt for BERT. `[ADAPT]`
- **Automated interpretability agents** (Schwettmann et al.; seen via a 2024-09-24 Simons Institute talk page). Hypotheses are turned into code and revised after observing inputs on which hypotheses make different predictions. Relevance: the predict-then-test discipline for the loop protocol. Verify the exact paper title and year.
- **InterpAgent** (arXiv 2605.01555, May 2026). A supervisor coordinating specialised sub-agents; reported on SAE features in a Gemma-style model. Relevance: multi-agent structure and SAE-feature workflow. `[ADAPT]`
- **Circuit-explanation agent study** (EMNLP Findings 2026, `aclanthology.org/2026.findings-emnlp.725`). Failures concentrate late in the loop: incomplete validation plans, code execution errors, unresolved hypotheses. Reported differences across frontier models: one most reliable at executing code, another with the soundest validation plans, another with best judged explanations. Relevance: build validation into the protocol; test more than one model. Model names in the paper are from earlier generations; re-run the comparison on current models.

### 4.2 Analysis products help the agent

- **Activation Difference Lens / narrow finetuning study** (arXiv 2510.13900; ICLR 2026 as recalled; verify). Narrow finetuning leaves readable traces in activation differences, and an agent given those analyses did much better than a chat-only baseline at identifying the finetuning objective. Relevance: strongest evidence for precomputed analysis scripts (layer 4) and for activation-diff tools. `[ADAPT]`

### 4.3 Agents that edit weights ("weight-space programming")

- **Weight-space programming** setups give the agent a Python kernel with read/replace access to tensors and the ability to run forward passes on chosen inputs, with no gradients and limited turns and passes (sources: arXiv 2611.36676 and a DataCamp summary).
- **WeightBench** (arXiv 2611.18553) and **Bench the Weights** (arXiv 2611.37936): benchmarks for agents reading and editing weights. Reported pattern: agents read small networks well but struggle to patch language models. Relevance: sets expectations for the weight-edit phase.
- **Hide and restore facts in weights** (arXiv 2612.15395): coding agents edit weights to hide facts and a second agent restores them, under a fixed forward-pass budget.
- **Physics foundation model editing** (arXiv 2611.27079): gradient-free weight edits with about 50 queries; performance improved when the agent knew the target behavior.
- **Scalpel and Brush** (arXiv 2611.33426): one agent prunes and edits a small language model; compares against random edits of the same shape under a limited evaluation budget. Relevance: copy the random-edit control.
- **Related, less relevant:** Patch, Don't Retrain (robot policy, arXiv 2612.10458), Weights & Caches (tabular foundation models, arXiv 2611.20174), Weight Coding (recommender systems, arXiv 2611.29613).
- **Headline result to treat cautiously:** one write-up reports a small Qwen model going from 7.9% to 48.1% on MATH-500 by editing about 0.016% of weights (arXiv 2611.08070 and a replication, arXiv 2611.21449). Skeptical sources: "Extinguishing the Sparks of Weight-Space Programming" (arXiv 2612.07194) and the DataCamp summary, which describe this as a research signal for small networks and localized faults, not a general tool. A skeptical audit warns that an improving edit may come from search rather than understanding. Consequence: the evaluation design (hidden test set, random-edit control, collateral metrics) matters more than agent cleverness.
- **Research agenda** (Oxford AIGI, `aigi.ox.ac.uk/.../Automated_interp_Research_Agenda.pdf`): the agent must choose among feature steering, concept erasure, activation patching and weight editing, which have different side effects. Relevance: expose several intervention types.

### 4.4 Edit side effects and local approximation

- **Edit at your own risk** (arXiv 2303.00046): edits tend to reduce general robustness, depending on method and layer; proposes weight interpolation between original and edited weights. Relevance: report robustness/collateral, and consider interpolation `(1 - a) W + a W'` as an experiment axis.
- **Ripple effects in model editing** (arXiv 2403.07825): edits disturb hidden-space representations and unrelated facts. Evaluated on LLM factual edits; magnitude not directly transferable to BERT sentiment. `[ADAPT]`
- **Revisiting parameter-based knowledge editing** (arXiv 2606.00570): uses a first-order Taylor expansion as a locally linear approximation for small edits. Relevance: supports a JVP-based effect estimate for small dW, with a check against the true edited-copy result to show where linearity breaks.

### 4.5 Learned readers of activations

- **Activation Oracles / LatentQA** (arXiv 2512.15674, ICML 2026; LatentQA by Pan et al. 2024). Models trained to take activation vectors as input and answer natural-language questions; reported to match or beat white-box baselines on four auditing tasks. Built for LLM activations; training one is a separate project. `[ADAPT]` Defer.
- **SAEs / transcoders:** widely used to obtain sparser, more interpretable features; InterpAgent works with SAE features. No BERT-SST-2 SAE source was verified in this review. Needs validation (reconstruction, stability, causal check).

### 4.6 Reliability of LLMs as analysts

- Domain benchmarks (for example BiomniBench for biomedical agents, bioRxiv 2026.05.12.724604) report agents ground claims in sources but fall short on method selection, interpretation and scientific reasoning.
- "Automating ML for Science" (arXiv 2610.28763): reported gains came mostly from engineering optimization rather than scientific reasoning.
- **SciTrek** (arXiv 2509.21028): numerical reasoning over long scientific context degrades as context grows (best model about 46.5% exact match at 128K tokens in the reported setting). Consequence: keep numbers in tools, return short summaries, do not paste large tables into the prompt.

## 5. Methods catalogue and triage `[NEW]`

Decision key: **Build now** (in the MVP or next step), **Later** (after MVP), **Defer** (research-grade/uncertain fit), **Drop**. "Fit" is for the BERT SST-2 classifier.

| # | Method | What it gives the LLM | Evidence | Fit / adaptation | Decision |
|---|---|---|---|---|---|
| a | Agent writes/calls tools, results return | execute-observe-revise loop | MAIA, ReAct | works as-is | Build now |
| b | Typed, allowlisted tool schemas | safe, validated operations | Gorilla/ToolLLM motivation, project doc | matches project rules | Build now |
| c | Tensor handles + summaries | no raw tensors in context | project doc; SciTrek motivation | as-is | Build now |
| d | Hypothesis-prediction-test protocol | falsifiable reasoning | automated interpretability agents | as-is (prompt/protocol) | Build now |
| e | Supervisor + sub-agents | split planning / discovery | InterpAgent | overkill for MVP | Defer |
| f | Hidden-state and hook capture, pooling options | activations by layer/example | HF + PyTorch docs | BERT: CLS vs token-level, mask handling | Build now |
| g | Max-activating exemplars per neuron/direction | top/bottom examples | MAIA-style neuron labelling | Yelp/SST-2 text examples | Build now |
| h | Counterfactual input probing | causal-ish test of a description | MAIA, AIA | edit review text, re-run | Build now |
| i | Group activation differences | where correct vs incorrect examples diverge | Activation Difference Lens | as-is | Build now |
| j | SAE features | sparse labelled features | InterpAgent (LLM setting) | train on BERT activation bank; validate | Later |
| k | Logit-lens / Patchscope-style readout | what a vector "means" | Patchscope use in ADL | BERT classifier has no vocabulary unembedding; use classifier head on CLS only | Later `[ADAPT]` |
| l | Steering and ablation (reversible) | causal test of a neuron/direction | ADL, steering literature | hooks on hidden states | Build now (after f-i) |
| m | Precomputed analysis scripts | rich summaries instead of raw access | Activation Difference Lens | as-is | Build now |
| n | Edit on copied model, re-run | ground-truth effect of dW | weight-space programming | small model, cheap | Build now (sandbox) |
| o | Edit budgets and transactions | no brute-force search | WeightBench | as-is | Build now |
| p | Random-edit control + hidden test set | separates understanding from search | Scalpel and Brush; skeptical audit | as-is | Build now |
| q | First-order effect estimate (JVP) | analytic "why" and linearity check | arXiv 2606.00570 (Taylor approx.) | `torch.func.jvp`; compare to n | Build now |
| r | Collateral-damage metrics | what else broke | ripple/robustness papers | accuracy and KL on neutral SST-2/Yelp subsets | Build now |
| s | Rank-one / locate-and-edit families | compact edit family | ROME/MEMIT lineage | adapt to BERT MLP/attention weights | Later |
| t | Model diffing (edited vs original) | where an edit propagated | ADL | same machinery as i | Later |
| u | Explicit validation plan | catch weak validation | circuit-explanation study | protocol | Build now |
| v | Run logs and provenance | reproducibility | project doc | as-is | Build now |
| w | Targeted slices, not whole weights | avoid context blow-up | Weight Oracles discussion in the sparks paper | as-is | Build now |
| x | Linear probes | concept readability per layer | standard practice | cheap; store held-out accuracy | Build now |
| y | Edit-effect surrogate NN | fast screening of candidate edits | none found for agents | only if exact methods too slow | Defer |
| z | Activation oracle | NL answers about activations | arXiv 2512.15674 | LLM-targeted; large effort | Defer `[ADAPT]` |

## 6. Key papers to read

### Tool use and execution loop `[ORIGINAL]` (carried over, not re-checked)

- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (2022). Supports an observe/act/observe loop where the model can use tool results to update its next action. Relevant for the interaction pattern, not a tensor API design.
- Schick et al., [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) (2023). Foundational tool-use paper; helpful background on learning when/how to call tools, but the project can initially use existing function calling without fine-tuning.
- Patil et al., [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334) (2023). Covers API call generation and retrieval over changing API documentation; motivates concise, accurate tool schemas and docs retrieval rather than asking the LLM to memorize a large library.
- Qin et al., [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789) (2023). Large-scale API interaction and ToolBench. Useful later for testing tool selection and multi-step call behavior; not a need to adopt ToolBench wholesale.

### Model internals and interpretability `[ORIGINAL]` (carried over, not re-checked)

- [NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals](https://arxiv.org/abs/2407.14561) (2024; ICLR 2025). Directly relevant approach to inspecting and intervening in model internals. NNsight is a useful later candidate if this grows beyond straightforward Hugging Face modules.
- [Captum: A unified and generic model interpretability library for PyTorch](https://arxiv.org/abs/2009.07896) (2020). Provides layer/neuron/input attribution methods and useful comparison methods; optional once basic activation capture works.
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) (library and associated research). Strong activation-cache and intervention workflow for supported transformer architectures, but primarily aimed at GPT-style models. Do not make it the MVP dependency for this BERT sequence classifier.
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) (2018). Architecture and training reference for interpreting the target model's tensors.

### Tensor graph and runtime foundations `[ORIGINAL]` (carried over, not re-checked)

- PyTorch [module hooks](https://docs.pytorch.org/docs/stable/notes/modules.html), [`nn.Module` API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module), and [FX](https://docs.pytorch.org/docs/stable/fx.html). Hooks provide runtime observation; FX/`torch.export` can capture graph structure, but tracing is a later need rather than the first inspection mechanism.
- Hugging Face [model output types](https://huggingface.co/docs/transformers/main_classes/output) document the structured outputs, including hidden-state tensors.
- MCP [specification and documentation](https://modelcontextprotocol.io/). Protocol choice for plugging a stable tool server into compatible clients, not a tensor-analysis library.

### Added in this revision `[NEW]` (all `Seen: excerpt`; see Appendix A)

Priority reading order:

1. MAIA (arXiv 2404.14394).
2. Activation Difference Lens / narrow finetuning (arXiv 2510.13900).
3. WeightBench (arXiv 2611.18553) and the weight-space-programming critique (arXiv 2612.07194).
4. Circuit-explanation agent study (EMNLP Findings 2026, paper 725).
5. Edit side effects: arXiv 2303.00046, 2403.07825, 2606.00570.
6. InterpAgent (arXiv 2605.01555).
7. Activation Oracles (arXiv 2512.15674), only if a learned reader becomes a goal.

The earlier note stands: tool-use surveys do not change the local-first architecture.

## 7. Online tools and libraries `[ORIGINAL table, extended]`

| Tool | Use here | Decision |
|---|---|---|
| [PyTorch](https://pytorch.org/docs/stable/) | Tensor compute, module inspection, hooks, FX/export; `torch.func.jvp` for first-order effect estimates `[NEW]` | Required; already used |
| [Transformers](https://huggingface.co/docs/transformers/) | Load checkpoint/tokenizer and get structured model outputs | Required; already used |
| [Safetensors](https://huggingface.co/docs/safetensors/) | Read tensor metadata/slices and safer tensor-only weight files | Recommended where compatible; add dependency only when implementing |
| [MCP](https://modelcontextprotocol.io/) | Standard tool/resource transport to MCP clients | Optional adapter after choosing client |
| [Captum](https://captum.ai/) | Attribution methods | Optional later research layer |
| [NNsight](https://nnsight.net/) | Generalized tracing/interventions, including larger models | Evaluate if hooks become cumbersome or remote access is needed |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | Activation cache, patching and mechanistic interpretability | Evaluate for compatible transformer families; not first BERT dependency |
| [TensorBoard](https://docs.pytorch.org/docs/stable/tensorboard.html) | Histograms, scalar results, graphs and embedding views | Optional visualization for saved results |
| [MCP Inspector](https://github.com/modelcontextprotocol/inspector) | Inspect/debug an MCP server's advertised tools and results | Use if/when MCP adapter is built |
| Codex CLI `[NEW]` | Builder agent; can use MCP servers; sandbox/approval settings | See section 8.3 |
| Claude Code `[NEW]` | Alternative coding agent for investigator sessions | See section 8.4 |
| SAE training code `[NEW]` | Small encoder/decoder trained on the activation bank | Write a minimal version in PyTorch first; evaluate libraries later (none verified in this review) |

## 8. LLM choice, tooling and cost `[NEW]`

Prices and plan details as of 2026-12-17. Re-check before budgeting.

### 8.1 Roles

| Role | Job | Needs |
|---|---|---|
| Builder | writes `src/tensor_tools.py`, hooks, tests | strong coding agent with repo access |
| Investigator/analyst | proposes hypotheses, interprets results, decides next experiment | strongest reasoning, reliable tool calls |
| Bulk labeller | first-pass neuron/feature descriptions | cheap, adequate quality |
| Skeptic | tries to refute claims using logs | different model/lab from investigator |

### 8.2 Model evidence

- The circuit-explanation study found different frontier models failing in different places (execution reliability vs validation planning vs explanation quality), using earlier-generation models. Lesson: test more than one model on the same tools.
- A late-2026 data-analysis comparison across labs reported the top model of each lab scoring about the same, with cheaper tiers slightly lower (source: plotly.com blog on Gemini 4; vendor-adjacent, treat as indicative).
- No source found tests any model on neuron-level interpretation of BERT classifiers. Run the pilot (8.8).
- Model names current in this conversation: Claude Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5 (Anthropic); GPT-6 family (Astra, Sol, Luna) and Gemini 4 family (OpenAI, Google). Verify availability and prices.

### 8.3 Codex CLI

- Can build the toolchain and can use MCP servers. Reported sandbox defaults: no network, writes limited to the workspace; configured through `sandbox_mode` and `approval_policy` (sources: OpenAI Codex docs and a DEV Community explainer; verify at `developers.openai.com/codex`).
- Because network is off by default, download the model and tokenizer beforehand.
- A GitHub issue (openai/codex #24135) reports MCP calls being auto-cancelled in non-interactive `codex exec` unless approvals are bypassed. Check whether it is fixed before relying on unattended MCP.
- A coding agent's shell can run arbitrary Python. That conflicts with the "no arbitrary execution" rule only if the shell is the investigator interface. Keep checkpoints outside the writable workspace or read-only at the filesystem level.
- Give builder and investigator separate git branches/worktrees if two agents run at once. Use a shared `notebook.md` as the handoff.

### 8.4 Claude subscription vs API

- Claude Pro: US$20 per month per Anthropic's support page; an India listing from July 2026 reports about Rs 2,000 per month including GST (BusinessToday). Max tiers cost more (entry about Rs 11,999 in that report). Confirm at claude.ai/upgrade.
- Pro includes Claude Code and usage limits: a per-session limit plus a weekly limit across models, shared between chat and Claude Code. A Claude Code pricing review says heavy Opus users on big repos usually hit caps.
- A weekly cap resets at a fixed day/time, so "continue tomorrow" may not work after hitting it. Usage credits can extend limits.
- Pro does not include API usage. API is billed separately.
- NOT verified: whether running Claude Code in an unattended scripted loop on a subscription is permitted. Check Anthropic's usage terms. For unattended loops, prefer the API with a spend cap.

### 8.5 API prices (USD per million tokens)

| Model | Input | Output | Cache read | Cache write | Notes |
|---|---|---|---|---|---|
| Claude Opus 5.5 | 4 | 20 | 0.20 | 5 (5 min), 8 (1 hr) | batch 2 / 10; fast mode 8 / 40; US-only inference 1.1x; 1M context default |
| Claude Sonnet 5.5 | 2 | 10 | 0.10 | not verified | half of Opus 5.5 on each meter per one source |
| Claude Haiku 5.5 | not found | not found | not found | not found | look up on the pricing page |
| Mistral Small 4 | 0.15 | 0.6 | n/a | n/a | open weights (Apache 2.0) |
| Mistral Large 3 | 0.5 | 1.5 | n/a | n/a | open weights |
| Mistral Large 4 | 0.7 | 2.1 | n/a | n/a | third-party source lists a higher regular rate (about 1.36 / 4.18) with a launch discount; check live page |
| Mistral Medium 3.5 | 1.5 | 7.5 | n/a | n/a | priced above Large |

Output tokens include thinking. An output token costs about 100 times a cache read on Opus 5.5.

Sources: claude.com changelog and blog for Opus 5.5; CloudZero blog for cache-write/batch/Sonnet comparison; docs.mistral.ai pricing; developer.puter.com Mistral breakdown.

### 8.6 Cost model

```text
session_cost = steps * [ avg_context   * cache_read_price
                       + new_tokens    * cache_write_price
                       + output_tokens * output_price ]
```

Illustrative scenarios (assumptions, not measurements), Opus 5.5:

| Scenario | Steps | Avg context | New tokens/step | Output/step | Cache reads | Cache writes | Output | Total |
|---|---|---|---|---|---|---|---|---|
| Light | 100 | 30K | 1K | 1K | $0.60 | $0.50 | $2.00 | about $3 |
| Middle | 200 | 50K | 3K | 2K | $2.00 | $3.00 | $8.00 | about $13 |
| Heavy | 400 | 120K | 5K | 4K | $9.60 | $10.00 | $32.00 | about $52 |

The middle case on Sonnet 5.5 would be about half. Output dominates in every scenario.

Inputs needed to replace the assumptions with real numbers:

1. Steps per hypothesis (tool calls per neuron/edit investigation).
2. Average context size (system prompt, tool schemas, notebook reload, history).
3. Output tokens per step, including thinking.
4. Tool result size caps (sets "new tokens").
5. Workload: number of neurons, hypotheses per neuron, edit attempts.
6. Opus vs Sonnet split.
7. Cache behavior: steps slower than the cache lifetime pay more (consider the 1-hour cache write).
8. Batch eligibility for bulk labelling (50% off in the Opus 5.5 listing).

Flat plan vs API: on the middle scenario, one session per day is about 30 x 13 = $390 per month on API Opus, versus about $100 to $200 for Max plans. API suits sporadic or unattended runs.

### 8.7 Practical model plan

- Investigator: a top-tier model (Opus-class). Use cheaper tiers for routine runs.
- Bulk labelling: Sonnet/Haiku-class or Mistral Large 3 / Small 4, after the pilot confirms quality.
- Skeptic: a model from a different lab than the investigator.
- Mistral: cheap per token; no evidence found on interpretability analysis quality; treat as a candidate for bulk labelling and plumbing tests.

### 8.8 Pilot before committing

Pick about 10 neurons or directions whose role is already known from a conventional exemplar analysis. Run two or three candidate models with identical tools. Record: known answers recovered, steps, tokens (fresh input, cache reads, cache writes, output), and cost. Use the measured numbers in section 8.6.

## 9. Loop protocol and state `[NEW]`

- Keep a research notebook (`notebook.md`) updated after every step: hypothesis, prediction, tool call IDs, result, decision, edit ID.
- State lives on disk: activation handles, edit transactions, baselines. A new session reads the notebook first and continues.
- Hard budgets: maximum edits, maximum forward passes, and an explicit stop condition with a final summary.
- Protocol for the system prompt: baseline first; hypothesis with a falsifiable prediction; experiment with read/steer tools; edit only after a causal test; verify with `evaluate` against a random-edit control and collateral metrics; undo if collateral exceeds a threshold.
- Rules: no raw tensors in context; do not infer or game the hidden test set; every claim cites tool call IDs; no success claim without evaluation evidence.
- Skeptic pass: a second model tries to refute the claims from logs.

## 10. Learned helper components (small NNs) `[NEW]`

| Component | What it gives the LLM | Answers | Trust |
|---|---|---|---|
| Linear probes | concept readability per layer with held-out accuracy | what a layer/direction is about | high if held-out accuracy reported |
| SAE per layer | sparse features with exemplars and decoder directions | what a neuron/feature is for | medium; validate reconstruction, stability, causal effect |
| Edit-effect surrogate | fast estimate of output change for a dW | W to W + dW screening | low until validated against true forward passes |
| Activation oracle | natural-language answers about activations | both, loosely | research-grade, heavy |

Rule: every tool result keeps measured facts and learned estimates in separate fields, with the estimator's held-out error beside each estimate.

```json
{ "measured": {"logit_delta": -0.42, "kl_neutral": 0.003},
  "estimate": {"source": "surrogate_v1", "logit_delta": -0.38,
               "heldout_mae": 0.06, "n_train": 20000} }
```

Questions the user must answer: how many token-level activations does the activation bank hold, and at which layers? That decides whether an SAE is feasible now.

## 11. Acceptance criteria for the first usable chain `[ORIGINAL, extended]`

- The LLM can answer "what is the shape of layer 1's hidden state for these examples?" by calling a structured tool and reports `(batch, tokens, hidden)` with the actual observed dimensions.
- It can compare two selected examples and distinguish a CLS vector `(hidden,)` from token-level output `(tokens, hidden)`.
- It cannot modify the loaded checkpoint or execute arbitrary Python through the tensor interface.
- Results include checkpoint/model identifier, sample IDs, tensor/module identity, dtype/device, operation, and truncation information.
- Large tensors are summarized or referenced by handle; output volume has explicit caps.
- The operation is reproducible from logged arguments and the project assets/revisions.

Additions `[NEW]`:

- Every edit is a logged transaction with undo; originals verified unchanged after a session.
- `evaluate` returns target metric, collateral metric on neutral data, and a random-edit control for the same edit size.
- Estimates are labelled and carry held-out error.
- Pilot (8.8) completed and token/cost numbers recorded before long loops are run.

## 12. Risks and open questions `[NEW]`

- Most agent-editing evidence targets small networks and localized faults; do not assume it generalizes to a BERT classifier or to diffuse behaviors.
- Agent improvements on a benchmark may come from search, not understanding: keep hidden test sets and random-edit controls.
- Sources are mostly 2026 preprints seen only as excerpts. Verify before citing.
- Logit-lens/Patchscope ideas assume a vocabulary unembedding; the classifier has a classification head only. Confirm the exact architecture (pooler/pre-classifier layers) of the SST-2 checkpoint before designing probes.
- Scripted unattended use of a subscription is unverified.
- Prices change; section 8 must be refreshed.
- Decisions needed from the project owner: typed tools only vs later kernel; Codex vs Claude Code for investigator sessions; subscription vs API; whether to train an SAE; whether the surrogate is worth building.

## 13. Immediate next implementation step `[ORIGINAL, updated]`

Create a small `src/tensor_tools.py` (or equivalent) service with `model_summary`, `list_tensors`, `capture_activations`, and `tensor_summary`; reuse the currently loaded model and existing activation-bank conventions. Keep the interface local and read-only first.

Next, in order `[NEW]`: group activation differences and exemplar tables; reversible steering/ablation; a first-order (JVP) effect estimate alongside an exact edited-copy forward pass; then the pilot in 8.8. This research pass did not add packages or change the baseline experiment.

## Appendix A: sources to verify `[NEW]`

Status for all rows: `Seen: excerpt`. Codex: confirm each and write `confirmed`, `partly`, or `wrong`.

| Topic | Reference |
|---|---|
| MAIA | arXiv 2404.14394 |
| Automated interpretability agents talk | simons.berkeley.edu/talks/sarah-schwettmann-mit-2024-09-24 |
| InterpAgent | arXiv 2605.01555 |
| Circuit-explanation agent study | aclanthology.org/2026.findings-emnlp.725.pdf |
| Activation Difference Lens / narrow finetuning | arXiv 2510.13900 |
| Weight-space programming (Q&A on reasoning vs memorization) | arXiv 2611.08070 |
| Weight-space programming replication | arXiv 2611.21449 |
| Weight-space programming critique ("Extinguishing the Sparks") | arXiv 2612.07194 |
| WeightBench | arXiv 2611.18553 |
| How Much Weight Can Your LLM Bench | arXiv 2611.36676 |
| Bench the Weights | arXiv 2611.37936 |
| Physics foundation model editing | arXiv 2611.27079 |
| Hide and restore facts | arXiv 2612.15395 |
| Scalpel and Brush | arXiv 2611.33426 |
| Patch, Don't Retrain | arXiv 2612.10458 |
| Weights & Caches | arXiv 2611.20174 |
| Weight Coding | arXiv 2611.29613 |
| DataCamp weight-space programming summary | datacamp.com/blog/weight-space-programming |
| Oxford automated interpretability research agenda | aigi.ox.ac.uk/wp-content/uploads/2026/01/Automated_interp_Research_Agenda.pdf |
| Edit at your own risk | arXiv 2303.00046 |
| Ripple effects in model editing | arXiv 2403.07825 |
| Revisiting parameter-based knowledge editing | arXiv 2606.00570 |
| Activation Oracles | arXiv 2512.15674 |
| SciTrek | arXiv 2509.21028 |
| Automating ML for Science | arXiv 2610.28763 |
| BiomniBench | biorxiv.org 10.64898/2026.05.12.724604 |
| Opus 5.5 pricing | claude.com/changelog/claude-opus-5-5; claude.com/blog/what-a-task-costs-on-opus-5-5; cloudzero.com/blog/claude-opus-pricing |
| Claude Pro | support.claude.com/en/articles/8325606-what-is-the-pro-plan |
| India pricing report | businesstoday.in (2026-07-14) |
| Claude Code pricing review | superblocks.com/blog/claude-code-pricing |
| Mistral pricing | docs.mistral.ai/inference/pricing; developer.puter.com/tutorials/mistral-api-pricing |
| Codex sandbox/approvals | developers.openai.com/codex; dev.to explainer; github.com/openai/codex/issues/24135 |
| Model data-analysis comparison | plotly.com/blog/gemini-4-neon-vs-carbon-vs-hydrogen |