# Open-Model Ecosystem Tracker

A static dashboard of open LLMs: downloads, licenses, model sizes, fine-tune family trees, quantization variants and the "derived from" graph, plus a small classifier that predicts a derivative's relation type.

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
