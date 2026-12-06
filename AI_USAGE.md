# AI usage log

## Tools and agents
- Claude Code (CLI), model Claude Sonnet 5.5, acting as the coding agent.
- An `advisor` reviewer tool (a stronger model that reads the session transcript), consulted before choosing the approach and again before asking to publish.
- No subagents.
- The agent tried to load a `superpowers:brainstorming` skill; it was not installed, so the work went on without it.

## Key prompts
1. 2026-12-05, initial request (summarised): act as a senior full-stack/ML engineer; build a minimal "Open-Model Ecosystem Tracker" in this repo (uv fetch script, committed JSON snapshot, daily GitHub Actions refresh + Pages deploy, static dashboard, TF-IDF + logistic regression relation-type classifier with family-disjoint evaluation and McNemar comparison, README, this log); ask before publishing anything; verify, then say what could not be verified.

## Log
- Probed the Hugging Face API and the existing GitHub remote before writing code. Found that `J3NZ0L/ome-tracker` already exists and is public, so nothing is pushed without the user's approval.
- Checked seed model IDs and GitHub repo names against the live APIs.
- Wrote `scripts/fetch.py`, `scripts/train.py`, the static site and the workflow; ran fetch and training against the live APIs.
- Checked the page in headless Chromium (Playwright).
- Reran fetch and training after deleting `.venv` and the data files; simulated an API failure to confirm the data files are left untouched; linted the workflow with actionlint.

## Fixed by hand or after user feedback
- Nothing was edited by hand, and the user gave no feedback during the first build.

## Fixed by the agent after its own checks
- A 404 in the browser console (missing favicon).
- GitHub's rate limit (HTTP 403) was not retried; found by the advisor review.
- Fine-tune trees were nearly flat because the followed derivatives were mostly quantized builds. The second level now also follows the top 3 fine-tunes, and the graph reserves slots for second-level nodes. This changed the sample after first classifier results had been seen (accuracy 89.0% vs rules 87.5% before, 89.6% vs 87.6% after). The model, features, rules and split seed were not changed.

## Publishing (2026-12-05)
- Key prompt 2: asked whether to publish, the user chose "Push to main + Pages".
- The agent pushed `main`, enabled Pages (source: GitHub Actions) and dispatched the workflow once (run 47567033610, succeeded).
- Checked the live page in headless Chromium: charts and graphs rendered, no console errors. The bot data commit landed and `history.json` still had one entry for the day.

## Review of label leakage and the split (2026-12-06)
- Key prompt 3: `/code-review medium`, focus on label leakage and the train/test split; fix only what genuinely needs fixing, log it, do not commit. A forked reviewer found no bug in the split code (families are disjoint, vectorizer fitted on train only) and made no edits. It raised concerns about how far the numbers can be trusted, mainly that tags such as `peft` carry the label.
- Final change: wording only. `README.md` (Method, Results, Limitations) and `site/index.html` (heading, description, one limitation) now say the tool maps tags to the Hub's label and does not detect missing or wrong labels. The README results table uses the numbers already in the committed `results.json` (snapshot 2026-12-06); older figures from 2026-12-05 were replaced. No code and no data changed.
- Not committed, so that the result can be reviewed first, as asked.

### Continuation of the review: fixing the remaining findings (2026-12-06)
- Key prompt 4: "I deem both issues valid. I want you to fix them in two separate commits." (the two remaining important findings: the single split, and McNemar assuming independent pairs).
- Fix 1, single split (`scripts/train.py`): added a leave-one-family-out evaluation over all 11 families next to the main split, with per-family accuracy of the model and the rules, the mean gap, its standard deviation and the number of families where the model wins. Renamed `TEST_SHARE` to `TEST_FAMILY_SHARE` and added `test_share_of_models` (0.40) to the results. The main-split numbers are unchanged (model 89.3%). Result: the model wins in 10 of 11 families, mean gap +3.1 points, standard deviation 10.2 points, DeepSeek is a large loss (65.1% vs 91.5%). Shown in `results.json`, on the page and in the README.
- Fix 2, McNemar (`scripts/train.py`): kept the exact McNemar test but added a paired bootstrap that resamples uploaders (`id.split("/")[0]`) instead of single models, 5,000 draws, seed 0, written to `results.json` as `uploader_bootstrap`. Result: model minus rules +1.8 points, 95% interval −0.6 to +4.1 over 2,058 uploaders, so the advantage is not clear on the main split. Page and README now say so.
- Training for fix 1 ran locally (about 1 minute). After the user asked for it, the final training run, which produced the committed `results.json` for fix 2, ran on the user's homelab (`ssh debian-server`, plain venv with scikit-learn 1.9.1 in `~/ome-tracker-run`, not `hl`, since the project has no compose file). It took 26 s and reproduced the local main-split numbers exactly. Only the last digit of two leave-one-family-out means differs from the local run (floating-point noise).
