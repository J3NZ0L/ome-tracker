"""Fetch a capped sample of the Hugging Face derivative graph into site/data/."""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
HF = "https://huggingface.co/api/models"
RELATIONS = ["finetune", "adapter", "quantized", "merge"]
FIELDS = ["downloads", "likes", "tags", "baseModels", "safetensors", "gguf", "createdAt"]

SEEDS = {  # model id -> family
    "meta-llama/Llama-3.1-8B-Instruct": "llama",
    "meta-llama/Llama-3.2-1B-Instruct": "llama",
    "Qwen/Qwen2.5-7B-Instruct": "qwen",
    "Qwen/Qwen3-8B": "qwen",
    "mistralai/Mistral-7B-v0.1": "mistral",
    "mistralai/Mistral-7B-Instruct-v0.2": "mistral",
    "google/gemma-2-2b-it": "gemma",
    "google/gemma-3-1b-it": "gemma",
    "microsoft/Phi-3-mini-4k-instruct": "phi",
    "deepseek-ai/DeepSeek-R1": "deepseek",
    "openai/gpt-oss-20b": "gpt-oss",
    "HuggingFaceTB/SmolLM2-135M": "smollm",
    "zai-org/GLM-4.7-Flash": "glm",
    "ibm-granite/granite-4.1-3b": "granite",
    "allenai/Olmo-3-7B-Instruct": "olmo",
}
GITHUB_REPOS = {
    "llama": "meta-llama/llama-models",
    "qwen": "QwenLM/Qwen3",
    "mistral": "mistralai/mistral-inference",
    "gemma": "google-deepmind/gemma",
    "phi": "microsoft/PhiCookBook",
    "deepseek": "deepseek-ai/DeepSeek-V3",
    "gpt-oss": "openai/gpt-oss",
    "smollm": "huggingface/smollm",
    "glm": "zai-org/GLM-4.5",
    "granite": "ibm-granite/granite-4.0-language-models",
    "olmo": "allenai/OLMo",
}

PAGE_SIZE = 100
CAP_LEVEL1 = 200      # per seed and relation
EXPAND_PER_SEED = 3   # follow the top N derivatives, and also the top N fine-tunes
CAP_LEVEL2 = 20       # per expanded derivative and relation


def get(url, headers=None):
    """GET JSON with retries; returns (body, response headers)."""
    request = urllib.request.Request(url, headers={"User-Agent": "ome-tracker", **(headers or {})})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = json.load(response)
                # Hugging Face: ratelimit: "api";r=<remaining>;t=<seconds to reset>
                limit = re.search(r"r=(\d+);t=(\d+)", response.headers.get("ratelimit", ""))
                if limit and int(limit[1]) <= 2:
                    time.sleep(int(limit[2]) + 1)
                return body, response.headers
        except urllib.error.HTTPError as error:
            reset = re.search(r"t=(\d+)", error.headers.get("ratelimit", ""))
            wait = error.headers.get("Retry-After") or (reset and reset[1])
            # GitHub signals its rate limit with 403; wait only if the reset is near
            if error.code == 403 and error.headers.get("x-ratelimit-remaining") == "0":
                wait = max(0, int(error.headers["x-ratelimit-reset"]) - time.time())
                if wait > 600:
                    raise RuntimeError(f"rate limit exhausted for {int(wait)} s: {url}") from error
            elif error.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 5:
                raise
            time.sleep(int(wait) + 1 if wait else 2**attempt * 5)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise
            time.sleep(2**attempt * 5)


def expand(fields):
    return [("expand[]", field) for field in fields]


def derivatives(model_id, relation, cap):
    """Top `cap` direct derivatives by downloads, following Link pagination."""
    query = [("filter", f"base_model:{relation}:{model_id}"), ("sort", "downloads"),
             ("limit", min(cap, PAGE_SIZE)), *expand(FIELDS)]
    url = f"{HF}?{urllib.parse.urlencode(query)}"
    found = []
    while url and len(found) < cap:
        page, headers = get(url)
        found += page
        next_link = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link", ""))
        url = next_link[1] if next_link else None
    return found[:cap]


def detail(model_id):
    query = urllib.parse.urlencode(expand(FIELDS + ["childrenModelCount"]))
    return get(f"{HF}/{model_id}?{query}")[0]


def record(raw, family, depth, queried_parent=None):
    tags = raw.get("tags") or []
    base = raw.get("baseModels") or {}
    params = (raw.get("safetensors") or {}).get("total") or (raw.get("gguf") or {}).get("total")
    parents = [m["id"] for m in base.get("models", [])]
    if queried_parent and queried_parent not in parents:
        parents.append(queried_parent)
    return {
        "id": raw["id"],
        "family": family,
        "families_reached": [family],
        "depth": depth,
        "relation": base.get("relation"),
        "parents": parents,
        "downloads": raw.get("downloads"),
        "likes": raw.get("likes"),
        "license": next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None),
        "params": params or None,
        "tags": tags,
        "created": raw.get("createdAt"),
    }


def add(models, raw, family, depth, parent):
    known = models.get(raw["id"])
    if known is None:
        models[raw["id"]] = record(raw, family, depth, parent)
        return
    if family not in known["families_reached"]:
        known["families_reached"].append(family)
    if parent not in known["parents"]:
        known["parents"].append(parent)


def fetch_models():
    models, children = {}, {}
    for seed, family in SEEDS.items():
        raw = detail(seed)
        models[seed] = record(raw, family, 0)
        children[seed] = raw["childrenModelCount"]

    for seed, family in SEEDS.items():
        found = 0
        for relation in RELATIONS:
            for raw in derivatives(seed, relation, CAP_LEVEL1):
                add(models, raw, family, 1, seed)
                found += 1
        if not found:
            raise RuntimeError(f"no derivatives returned for seed {seed}")
        print(f"level 1: {seed}: {found}", flush=True)

    for seed, family in SEEDS.items():
        level1 = [m for m in models.values() if m["depth"] == 1 and seed in m["parents"]]
        level1.sort(key=lambda m: m["downloads"] or 0, reverse=True)
        top = level1[:EXPAND_PER_SEED]
        finetunes = [m for m in level1 if m["relation"] == "finetune"][:EXPAND_PER_SEED]
        for parent in top + [m for m in finetunes if m not in top]:
            counts = detail(parent["id"])["childrenModelCount"]
            for relation in RELATIONS:
                if counts.get(relation):
                    for raw in derivatives(parent["id"], relation, CAP_LEVEL2):
                        add(models, raw, family, 2, parent["id"])
        print(f"level 2: {seed}: done", flush=True)
    return list(models.values()), children


def fetch_github():
    token = os.environ.get("GITHUB_TOKEN")  # set by Actions; optional locally
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    repos = {}
    for family, name in GITHUB_REPOS.items():
        repo = get(f"https://api.github.com/repos/{name}", headers)[0]
        repos[family] = {"repo": name, "stars": repo["stargazers_count"],
                         "pushed_at": repo["pushed_at"], "archived": repo["archived"]}
    return repos


def upsert(history, entry):
    """Replace any entry for the same day; keep dates ordered."""
    kept = [e for e in history if e["date"] != entry["date"]]
    return sorted(kept + [entry], key=lambda e: e["date"])


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def main():
    github = fetch_github()
    models, children = fetch_models()
    now = datetime.now(timezone.utc)
    missing = {field: sum(m[field] is None for m in models)
               for field in ["license", "params", "downloads", "likes", "created"]}
    missing["relation"] = sum(m["relation"] is None for m in models if m["depth"] > 0)

    downloads = {}
    for m in models:
        downloads[m["family"]] = downloads.get(m["family"], 0) + (m["downloads"] or 0)
    entry = {
        "date": now.date().isoformat(),
        "downloads_by_family": downloads,
        "derivatives_by_relation": {r: sum(c.get(r, 0) for c in children.values()) for r in RELATIONS},
    }

    DATA.mkdir(parents=True, exist_ok=True)
    history_path = DATA / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    write_json(DATA / "snapshot.json", {
        "updated": now.isoformat(timespec="seconds"),
        "caps": {"level1": CAP_LEVEL1, "level2": CAP_LEVEL2, "expanded_per_seed": EXPAND_PER_SEED},
        "seeds": [{"id": s, "family": f, "children": children[s]} for s, f in SEEDS.items()],
        "github": github,
        "missing": missing,
        "models": models,
    })
    write_json(history_path, upsert(history, entry))
    print(f"{len(models)} models; records with missing fields: {missing}")


if __name__ == "__main__":
    main()
