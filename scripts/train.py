"""Predict a derivative's relation type from its name and tags; evaluate on unseen families."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
LABELS = ["finetune", "adapter", "quantized", "merge"]
SPLIT_SEED = 42      # fixed before looking at any result
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 0
TEST_FAMILY_SHARE = 0.25  # share of FAMILIES held out; the share of models is larger or smaller


def features(model):
    """Repository name (without author) plus tags, minus every base_model:* tag."""
    tags = [t for t in model["tags"] if not t.lower().startswith("base_model:")]
    return " ".join([model["id"].split("/")[-1], *tags]).lower()


def keyword_rule(text):
    if re.search(r"gguf|gptq|awq|exl[23]|quant|bnb|[2-8]-?bit|mlx|imatrix", text):
        return "quantized"
    if re.search(r"lora|adapter|peft", text):
        return "adapter"
    if re.search(r"merge", text):
        return "merge"
    return "finetune"


def mcnemar(truth, first, second):
    """Exact McNemar test on the discordant pairs."""
    only_first = sum(a == t != b for t, a, b in zip(truth, first, second))
    only_second = sum(b == t != a for t, a, b in zip(truth, first, second))
    n = only_first + only_second
    p = binomtest(only_first, n, 0.5).pvalue if n else 1.0
    return {"model_only_correct": only_first, "baseline_only_correct": only_second, "p_value": float(p)}


def cluster_bootstrap(truth, first, second, clusters):
    """95% interval of accuracy(first) - accuracy(second), resampling uploaders instead of models.

    Models from one uploader share names and tags, so they are not independent pairs; each uploader
    is drawn as a whole, which keeps that dependence in the interval."""
    rows = {}
    for t, a, b, c in zip(truth, first, second, clusters):
        n, x, y = rows.get(c, (0, 0, 0))
        rows[c] = (n + 1, x + (a == t), y + (b == t))
    counts = np.array(list(rows.values()), dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(counts), size=(BOOTSTRAP_DRAWS, len(counts)))
    picked = counts[draws].sum(axis=1)
    diff = (picked[:, 1] - picked[:, 2]) / picked[:, 0]
    low, high = np.percentile(diff, [2.5, 97.5])
    return {"uploaders": len(counts), "draws": BOOTSTRAP_DRAWS,
            "accuracy_diff": float((counts[:, 1].sum() - counts[:, 2].sum()) / counts[:, 0].sum()),
            "ci95": [float(low), float(high)]}


def scores(truth, predicted):
    present = [label for label in LABELS if label in truth]
    recall = recall_score(truth, predicted, labels=present, average=None, zero_division=0)
    by_label = dict(zip(present, map(float, recall)))
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        # averaged over the classes that occur in the test set
        "macro_f1": float(f1_score(truth, predicted, labels=present, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(truth, predicted, labels=LABELS)),
        "recall": {label: by_label.get(label) for label in LABELS},  # None: class absent from test
        "confusion": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
    }


def fit_predict(texts, labels, train, test):
    model = make_pipeline(
        TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )
    model.fit([texts[i] for i in train], [labels[i] for i in train])
    return model.predict([texts[i] for i in test]).tolist()


def leave_one_family_out(texts, labels, families):
    """Hold out each family in turn, so no single choice of test families decides the result."""
    folds = {}
    for family in sorted(set(families)):
        test = [i for i, f in enumerate(families) if f == family]
        train = [i for i, f in enumerate(families) if f != family]
        truth = [labels[i] for i in test]
        predicted = fit_predict(texts, labels, train, test)
        rules = [keyword_rule(texts[i]) for i in test]
        folds[family] = {"n": len(test),
                         "model": float(accuracy_score(truth, predicted)),
                         "baseline": float(accuracy_score(truth, rules))}
    gaps = [f["model"] - f["baseline"] for f in folds.values()]
    mean_gap = sum(gaps) / len(gaps)
    sd_gap = (sum((g - mean_gap) ** 2 for g in gaps) / (len(gaps) - 1)) ** 0.5
    return {"folds": folds,
            "mean_model": sum(f["model"] for f in folds.values()) / len(folds),
            "mean_baseline": sum(f["baseline"] for f in folds.values()) / len(folds),
            "mean_gap": mean_gap, "sd_gap": sd_gap,
            "folds_model_better": sum(g > 0 for g in gaps), "folds_total": len(gaps)}


def main():
    snapshot = json.loads((DATA / "snapshot.json").read_text())
    derived = [m for m in snapshot["models"] if m["depth"] > 0]
    labelled = [m for m in derived if m["relation"] in LABELS]
    # a model reached from two families could leak across the split, so it is left out
    sample = [m for m in labelled if len(m["families_reached"]) == 1]

    texts = [features(m) for m in sample]
    assert not any("base_model:" in t for t in texts), "label leaked into features"
    labels = [m["relation"] for m in sample]
    families = [m["family"] for m in sample]

    split = GroupShuffleSplit(n_splits=1, test_size=TEST_FAMILY_SHARE, random_state=SPLIT_SEED)
    train, test = next(split.split(texts, labels, families))
    train_families = sorted({families[i] for i in train})
    test_families = sorted({families[i] for i in test})
    assert not set(train_families) & set(test_families)

    truth = [labels[i] for i in test]
    predicted = fit_predict(texts, labels, train, test)
    baseline = [keyword_rule(texts[i]) for i in test]

    majority_label, majority_count = Counter(truth).most_common(1)[0]
    results = {
        "snapshot_updated": snapshot["updated"],
        "labels": LABELS,
        "split_seed": SPLIT_SEED,
        "excluded": {"no_label": len(derived) - len(labelled), "multi_family": len(labelled) - len(sample)},
        "train": {"n": len(train), "families": train_families,
                  "support": {l: sum(labels[i] == l for i in train) for l in LABELS}},
        "test": {"n": len(test), "families": test_families,
                 "support": {l: truth.count(l) for l in LABELS}},
        "majority": {"label": majority_label, "accuracy": majority_count / len(truth)},
        "model": scores(truth, predicted),
        "baseline": scores(truth, baseline),
        "mcnemar": mcnemar(truth, predicted, baseline),  # treats every model as independent
        "uploader_bootstrap": cluster_bootstrap(
            truth, predicted, baseline, [sample[i]["id"].split("/")[0].lower() for i in test]),
        "test_share_of_models": len(test) / len(sample),
        "leave_one_family_out": leave_one_family_out(texts, labels, families),
        "accuracy_by_test_family": {
            f: {"n": sum(families[i] == f for i in test),
                "model": sum(p == t for p, t, i in zip(predicted, truth, test) if families[i] == f)
                / sum(families[i] == f for i in test),
                "baseline": sum(b == t for b, t, i in zip(baseline, truth, test) if families[i] == f)
                / sum(families[i] == f for i in test)}
            for f in test_families},
    }
    (DATA / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
