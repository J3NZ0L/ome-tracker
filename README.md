# Open-Model Ecosystem Tracker

A static dashboard of open LLMs: downloads, licenses, model sizes, fine-tune family trees, quantization variants and the "derived from" graph, plus a small classifier that predicts a derivative's relation type.

**Deployed URL:** https://j3nz0l.github.io/ome-tracker/ (live once GitHub Pages is enabled and the workflow has run)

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

- **Task:** predict `baseModels.relation` (finetune / adapter / quantized / merge) for a derivative.
- **Features:** TF-IDF (word unigrams and bigrams) of the repository name, without the author, plus tags. Every `base_model:*` tag is removed.
- **Model:** logistic regression with balanced class weights.
- **Split:** `GroupShuffleSplit` by family (seed 42, 25% of families held out), so no family is in both train and test. Models without a label or reached from two families are left out.
- **Comparisons:** majority-class floor (share of the most common class in the test set), a keyword-rule baseline, and an exact McNemar test between the baseline and the model.

## Results

Snapshot of 2026-12-05. The dashboard shows the current numbers, which change with each refresh.

8,950 models. Missing: license 2,125, size 3,122, relation 3. Train: 5,363 models from 8 families. Test: 3,565 models from DeepSeek, Llama and Qwen (finetune 1,160, adapter 1,043, quantized 991, merge 371).

| | Accuracy | Macro-F1 | Cohen's κ |
|---|---|---|---|
| Majority class | 32.5% | – | – |
| Keyword rules | 87.6% | 0.882 | 0.828 |
| TF-IDF + logistic regression | 89.6% | 0.903 | 0.855 |

| Recall | finetune | adapter | quantized | merge |
|---|---|---|---|---|
| Keyword rules | 86.6% | 85.4% | 90.8% | 88.4% |
| Model | 96.4% | 81.7% | 91.1% | 86.8% |

Confusion matrix of the model (rows: Hub label, columns: prediction):

| | finetune | adapter | quantized | merge |
|---|---|---|---|---|
| finetune | 1118 | 12 | 28 | 2 |
| adapter | 149 | 852 | 42 | 0 |
| quantized | 85 | 3 | 903 | 0 |
| merge | 44 | 1 | 4 | 322 |

McNemar: the model alone is right on 288 test models, the rules alone on 216 (p ≈ 0.0015).

**Reading this:** the model is only about 2 points better than a few keyword rules, and not everywhere:

| Held-out family | n | Model | Rules |
|---|---|---|---|
| Llama | 1,532 | 94.3% | 87.9% |
| Qwen | 1,623 | 90.2% | 86.4% |
| DeepSeek | 410 | 70.0% | 91.5% |

## Limitations

- The Hub labels may be wrong (uploader metadata or Hub inference). For example, SmolLM2-135M-Instruct was listed as a "quantized" version of SmolLM2-135M.
- The sample is capped and sorted by downloads, so class shares and scores do not describe the whole Hub.
- Names and tags often state the answer ("GGUF", "lora"), so the task measures reading those hints.
- One split with three test families. Another choice of families could change the numbers noticeably.
- McNemar assumes independent examples; models from one family or uploader are not, so the p-value is likely too optimistic.
- Quantization formats on the dashboard are guessed from names and tags. Parameter counts of packed quantized weights may be inaccurate.
- The graph shows at most a few hundred models per family and omits edges to models outside that set.
