"""Predict a derivative's relation type from its name and tags; evaluate on unseen families."""
import json
import re
from collections import Counter
from pathlib import Path

from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
LABELS = ["finetune", "adapter", "quantized", "merge"]
SPLIT_SEED = 42      # fixed before looking at any result
TEST_SHARE = 0.25    # share of families held out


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

    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=SPLIT_SEED)
    train, test = next(split.split(texts, labels, families))
    train_families = sorted({families[i] for i in train})
    test_families = sorted({families[i] for i in test})
    assert not set(train_families) & set(test_families)

    model = make_pipeline(
        TfidfVectorizer(token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), min_df=2),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )
    model.fit([texts[i] for i in train], [labels[i] for i in train])
    truth = [labels[i] for i in test]
    predicted = model.predict([texts[i] for i in test]).tolist()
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
        "mcnemar": mcnemar(truth, predicted, baseline),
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
