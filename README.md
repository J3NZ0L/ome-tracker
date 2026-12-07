# Open-Model Ecosystem Tracker

A static dashboard of open LLMs: downloads, licenses, model sizes, fine-tune family trees, quantization variants and the "derived from" graph, plus a small classifier that predicts a derivative's relation type.

**Repository URL:** https://github.com/J3NZ0L/ome-tracker/

**Deployed URL:** https://j3nz0l.github.io/ome-tracker/

## Usage

Needs [uv](https://docs.astral.sh/uv/). No tokens are required.

```sh
uv run scripts/fetch.py     # writes site/data/snapshot.json and history.json
uv run scripts/train.py     # writes site/data/results.json
python -m http.server -d site 8000   # open http://localhost:8000
```

`GITHUB_TOKEN` is read from the environment if set (the workflow passes its built-in one); without it GitHub allows 60 requests per hour. The page loads Plotly and Cytoscape.js from public CDNs.

**Deployment:** set *Settings → Pages → Source* to *GitHub Actions*. `.github/workflows/refresh.yml` runs daily and on manual dispatch: fetch, train, commit `site/data`, deploy `site/`. If fetch or training fails, nothing is committed or deployed, so the previous data stays online. Code changes go live at the next run.

## Data

- **Seeds:** 15 popular open text-generation models from 11 families (list in `scripts/fetch.py`). These are the checkpoints people derive from; some are instruct models that the Hub itself lists as derived from a "-Base" model.
- **Sample:** per seed and relation, the 200 most downloaded direct derivatives. Then one more level below each seed's top 3 derivatives and top 3 fine-tunes, 20 per relation. This is not a crawl of the Hub.
- **Downloads** are the Hub's last-30-days counts, not all-time.
- **License** is the `license:*` tag; **size** is `safetensors.total` or `gguf.total` (parameter count). Missing values are kept, shown as "unknown" and counted on the page.
- **Trend:** one summary per day, replaced if run again that day, never backfilled. Downloads per family are sums over the *sample*, so they also move when the sample changes. Derivative counts per relation are the Hub's own totals of direct children of the seeds.
- **GitHub:** stars, last push and archived flag of one official repository per family.

## Method

- **Task:** reproduce the Hub's own `baseModels.relation` label (finetune / adapter / quantized / merge) for a derivative from the metadata that is present: name and tags. The Hub derives that label largely from the same tags (`peft`, `lora`, `gguf-my-repo`, merge-paper IDs), so the tool is a *tag-to-label mapper*. It does not infer the relation for models whose metadata is missing or wrong, and its scores do not claim that.
- **Features:** TF-IDF (word unigrams and bigrams) of the repository name, without the author, plus tags. Every `base_model:*` tag is removed; the other tags stay on purpose, because they are the input the task is about.
- **Model:** logistic regression with balanced class weights.
- **Split:** `GroupShuffleSplit` by family (seed 42, 25% of *families* held out), so no family is in both train and test. Families differ in size: the three held-out families hold about 40% of the models. Models without a label or reached from two families are left out.
- **Leave-one-family-out:** besides the main split, each of the 11 families is held out in turn and the model is trained on the other ten. This shows how much the result depends on which families are held out.
- **Comparisons:** majority-class floor (share of the most common class in the test set), a keyword-rule baseline, and an exact McNemar test between the baseline and the model. Because models from one uploader share names and tags, the McNemar test is complemented by a paired bootstrap that resamples uploaders instead of single models (5,000 draws, seed 0) and gives a 95% interval for the accuracy difference.

## Results

Snapshot of 2026-12-06. The dashboard shows the current numbers, which change with each refresh.

8,952 models. Missing: license 2,129, size 3,105, relation 3. Train: 5,366 models from 8 families. Test: 3,564 models from DeepSeek, Llama and Qwen (finetune 1,160, adapter 1,043, quantized 991, merge 370).

| | Accuracy | Macro-F1 | Cohen's κ |
|---|---|---|---|
| Majority class | 32.5% | – | – |
| Keyword rules | 87.5% | 0.881 | 0.827 |
| TF-IDF + logistic regression | 89.3% | 0.899 | 0.850 |

| Recall | finetune | adapter | quantized | merge |
|---|---|---|---|---|
| Keyword rules | 86.6% | 84.7% | 91.3% | 88.4% |
| Model | 96.1% | 81.1% | 90.9% | 86.5% |

Confusion matrix of the model (rows: Hub label, columns: prediction):

| | finetune | adapter | quantized | merge |
|---|---|---|---|---|
| finetune | 1115 | 14 | 29 | 2 |
| adapter | 148 | 846 | 49 | 0 |
| quantized | 87 | 3 | 901 | 0 |
| merge | 45 | 1 | 4 | 320 |

**Reading this:**

- The model is about 2 points better than a few keyword rules on this split, and not everywhere (table below). Both read the same tags, so the gap is about how well TF-IDF learns the tag-to-label mapping compared with hand-written rules.
- McNemar: the model alone is right on 285 test models, the rules alone on 222 (p ≈ 0.006). The test treats every model as independent, which they are not.
- Uploader bootstrap: resampling the 2,058 uploaders in the test set, the model is 1.8 points more accurate than the rules, with a 95% interval of −0.6 to +4.1 points. The interval includes zero, so on this split the model is not clearly better than the rules once the clustering is taken into account. Across families (leave-one-family-out, below) it is better more often than not.

Main split, per held-out family:

| Held-out family | n | Model | Rules |
|---|---|---|---|
| Llama | 1,532 | 94.1% | 88.0% |
| Qwen | 1,622 | 89.6% | 86.1% |
| DeepSeek | 410 | 70.0% | 91.5% |

Leave-one-family-out (each family held out once, trained on the other ten):

| Held-out family | n | Model | Rules |
|---|---|---|---|
| DeepSeek | 410 | 65.1% | 91.5% |
| Gemma | 1,343 | 88.8% | 80.6% |
| GLM | 242 | 97.5% | 93.0% |
| gpt-oss | 691 | 90.3% | 88.7% |
| Granite | 122 | 86.9% | 77.9% |
| Llama | 1,532 | 95.0% | 88.0% |
| Mistral | 1,624 | 92.5% | 82.7% |
| OLMo | 316 | 98.4% | 97.2% |
| Phi | 605 | 95.2% | 85.6% |
| Qwen | 1,622 | 90.3% | 86.1% |
| SmolLM | 423 | 92.7% | 87.7% |

The model beats the rules in 10 of 11 families. Averaged over families it reaches 90.3% against 87.2% for the rules, a mean gap of 3.1 points, but the standard deviation of the gap is 10.2 points, and the one loss (DeepSeek) is large. So the direction is fairly stable and the size is not.

## Limitations

- The Hub labels may be wrong (uploader metadata or Hub inference). For example, SmolLM2-135M-Instruct was listed as a "quantized" version of SmolLM2-135M.
- The sample is capped and sorted by downloads, so class shares and scores do not describe the whole Hub.
- Names and tags often state the answer ("GGUF", "lora"), and the Hub assigns the label from the same tags. The scores say how well that mapping is learned for unseen families. They do not show that the method would fix missing or wrong labels.
- The main split holds out only three families. The leave-one-family-out table above shows the spread; individual families range from 65% to 98% for the model.
- McNemar assumes independent examples; models from one uploader are not, so its p-value is too optimistic. The uploader bootstrap accounts for that, but only for the comparison. Uploaders are not used as a group in the split, so an uploader's naming template can appear in both train and test.
- Class shares come from the crawl caps (per seed and relation), not from the Hub. Accuracy describes this sample; per-class recall and macro-F1 are the fairer figures.
- Quantization formats on the dashboard are guessed from names and tags. Parameter counts of packed quantized weights may be inaccurate.
- The graph shows at most a few hundred models per family and omits edges to models outside that set.

## AI usage: experiences and lessons learned

The full log, kept while working, is in [`AI_USAGE.md`](AI_USAGE.md). This section is my summary of it.

### Tools and agents

- **Claude Code** (CLI) as the coding agent, with the model Claude Sonnet 5.5 for the build, the review and the fixes.
- An **advisor** tool (a stronger model that reads the session transcript), consulted before choosing the approach and before asking to publish.
- **`/code-review medium`**, which ran a forked reviewer agent, with additional focus on label leakage and the train/test split.

### Key prompts

1. **Initial build** One detailed specification: architecture, data sources, the classifier and its evaluation, deliverables, "ask before publishing", "verify, then tell me what you could not verify", "record only what really happened". The full prompt can be seen below.
2. **Publishing** Asked whether to publish; I chose "Push to main + Pages".
3. **Review** `/code-review medium`, focused on label leakage and the train/test split; fix only what genuinely needs fixing, log it, do not commit.
4. **Fixing the findings.** "I deem both issues valid. I want you to fix them in two separate commits." (the single split, and McNemar assuming independent pairs).

<details>
<summary>Prompt 1, verbatim</summary>

```text
You are a senior full-stack and machine learning engineer who favors simple, verifiable solutions.

Build a simple web app, plus an ML prediction model in this empty repo, named "Open-Model Ecosystem Tracker". Keep it minimal: meet every point below, add nothing beyond it.

**Goal:** a dashboard of open LLMs: downloads, licenses, model sizes, fine-tune family trees, quantization variants, and a visualization of the "derived from" graph.

**Architecture**
- A Python script (use `uv`) fetches the data and writes a JSON snapshot that is committed to the repo.
- A GitHub Actions workflow refreshes daily (cron, plus manual `workflow_dispatch`): fetch, retrain, commit the data and deploy Pages in the same workflow. If a run fails, keep the previous data.
- Each run records one dated summary (downloads per family, derivative counts per relation type), replacing any entry for the same day. The site shows a trend chart and "last updated". Never invent or backfill history.
- Label download counts as the last 30 days, not all-time.
- A static site (plain HTML/JS, no build step) reads that JSON. Plotly for charts, Cytoscape.js or vis-network for the graph.
- Deploy on GitHub Pages. No backend, no tokens in the browser or the repo.

**Data (anonymous access checked and working)**
- Hugging Face Hub API, `/api/models`. Seed with about 15 popular open text-generation base models (Llama, Qwen, Mistral, Gemma, Phi, DeepSeek, ...).
- Retrieve derivatives by constructing a filter, sort by downloads and cap per relation. Do not crawl the whole Hub. Follow one further level for the most downloaded derivatives, so the trees have depth.
- List all of the relevant fields, because by default, only the requested ones come back.
- License: the `license:*` tag. Size: `safetensors.total` or `gguf.total` (parameter counts); show missing values as "unknown".
- GitHub REST API: one small use, e.g. stars and last push of the seed families' official repos, fetched at build time.
- Handle rate limits and pagination. Report how many records have missing fields instead of dropping them silently.

**Analysis component (keep it simple and explainable)**
- Task: predict a derivative's relation type (finetune / adapter / quantized / merge) from its model name and tags. Labels come from `baseModels.relation`.
- Model: TF-IDF + logistic regression (scikit-learn).
- Avoid leakage: remove every `base_model:*` tag from the features. Make sure that one family is never in both train and test; but also report correctly.
- Evaluate on the held-out set: accuracy next to the majority-class floor, macro-F1, Cohen's kappa, per-class recall, confusion matrix. Compare with a simple keyword-rule baseline using McNemar's test.
- Show the results in one section of the dashboard. State the limitations honestly (e.g. the Hub labels themselves may be wrong; the sample is capped by downloads).

**Deliverables**
- `README.md`: usage, deployed URL, method and results.
- `AI_USAGE.md`: log the following as you work: tools and agents used, my key prompts, and what had to be fixed by hand or after my feedback. Record only what really happened.
- A public GitHub repo with Pages enabled. Ask me before creating or pushing anything public.

Verify before saying you are done: run the fetch and training from a clean state, open the page, and check that the charts and graph render. Then tell me what you could not verify.
```

</details>

### What had to be fixed

- **By hand:** nothing. I did not have to edit any source code file by hand.
- **After my feedback** (the review and prompt 4):
  - Wording: the README and the page now describe the classifier as a mapper from tags to the Hub's label, not as a detector of missing or wrong labels.
  - A leave-one-family-out evaluation over all 11 families, next to the single split.
  - A paired bootstrap over uploaders, next to McNemar.
- **By the agent after its own checks:**
  - A 404 for a missing favicon in the browser console.
  - No retry on GitHub's rate limit (HTTP 403), found by the advisor.
  - Nearly flat fine-tune trees: the second level now also follows the top fine-tunes. This changed the sample after the first classifier results had been seen (model 89.0% vs rules 87.5% before, 89.6% vs 87.6% after); the model, features, rules and split seed stayed the same.

### Lessons learned

- **A detailed first prompt paid off.** With explicit constraints ("add nothing beyond it", "ask before publishing", "verify, then say what you could not verify"), the first session produced a working, deployed app with no hand edits.
- **The agent builds what the spec says and does not question it.** It implemented the classifier I specified without pointing out that the Hub derives the relation label largely from the same tags the model reads. That came up only when I asked for a review focused on leakage.
- **Reviews found problems in the claims, not in the code.** The reviewer found no bug in the split; the issues were what the numbers were said to mean. Asking a reviewer about the conclusions, not only the code, was the useful part.
- **Better evaluation weakened the headline.** On the single split, the model beat the rules by about 2 points with a McNemar p ≈ 0.006. Resampling uploaders gives a 95% interval of −0.6 to +4.1 points, which includes zero, and leave-one-family-out shows the model winning in 10 of 11 families but losing badly on DeepSeek (69.0% vs 91.5%). One split and a test that assumes independent examples overstated the certainty.
- **Fix the protocol before looking at results.** The sample was changed after the first scores had been seen. It was logged and the effect was small, but the evaluation is cleaner if data and split are fixed first.
- **"Ask before publishing" mattered.** The agent found that the GitHub repository already existed and was public, and pushed nothing until I agreed.
- **Asking for verification produced real checks:** a rerun from a clean state, the page in headless Chromium, a simulated API failure, and a lint of the workflow. Asking what could *not* be verified kept the final report honest.
- **A second machine is a cheap reproducibility check.** A run on my homelab reproduced the main-split numbers exactly; only the last digit of two leave-one-family-out means differed.
