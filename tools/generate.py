#!/usr/bin/env python3
"""Embedding generator for thermal-embedding-playground.

Connects to a configurable local Ollama endpoint, embeds term sets with selected
models, validates responses, caches by (model, terms, settings), and exports a
versioned, documented data bundle consumed by the static viewer.

Replaces the ad-hoc curl calls in the original build scripts. Works for any model
without code changes; changing term sets reuses cached embeddings and refits PCA.

Usage:
  python3 generate.py --endpoint http://localhost:11434 \
      --themes themes.json --models nomic-embed-text mxbai-embed-large all-minilm \
      --out data/exports/site-data.json

Requirements: numpy, scikit-learn (see requirements.txt)
"""
import argparse, hashlib, json, math, sys, datetime, os
import urllib.request
import numpy as np
from sklearn.decomposition import PCA

GENERATOR_VERSION = "2.0.0"
DATA_FORMAT_VERSION = "2.0.0"
THERMAL_STOPS = [(0,(40,10,90)),(.25,(30,90,180)),(.45,(0,190,170)),
                 (.65,(120,210,60)),(.82,(250,190,20)),(1,(255,60,40))]

# ---------- model-specific prefixes ----------
# Documented per model. nomic-embed-text is a SYMMETRIC embedder: do NOT apply its
# retrieval "search_query/search_document" prefixes here — this is a symmetric
# concept-comparison use, and the original public site embedded bare terms.
# mxbai and minilm are also used symmetric. Exact embedded text = the term itself.
MODEL_PREFIXES = {
    "nomic-embed-text": "",
    "mxbai-embed-large": "",
    "all-minilm": "",
}

def embed(endpoint, model, terms, timeout=60):
    text = [MODEL_PREFIXES.get(model, "") + t for t in terms]
    body = json.dumps({"model": model, "input": text}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/api/embed", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode())
    if "embeddings" not in out or not out["embeddings"]:
        raise RuntimeError(f"{model}: no embeddings in response: {out}")
    embs = np.array(out["embeddings"], dtype=np.float64)
    # --- validation: count, dims, finiteness, nonzero norms ---
    if embs.shape[0] != len(terms):
        raise RuntimeError(f"{model}: expected {len(terms)} vectors, got {embs.shape[0]}")
    dims = {e.shape[0] for e in embs}
    if len(dims) != 1:
        raise RuntimeError(f"{model}: inconsistent dims {dims}")
    if not np.all(np.isfinite(embs)):
        raise RuntimeError(f"{model}: non-finite values present")
    norms = np.linalg.norm(embs, axis=1)
    if np.any(norms == 0):
        zero = [terms[i] for i in np.where(norms == 0)[0]]
        raise RuntimeError(f"{model}: zero-norm vectors for {zero}")
    return embs

def cache_key(endpoint, model, terms):
    h = hashlib.sha256()
    h.update(model.encode()); h.update(b"|")
    h.update(json.dumps(terms).encode())
    return hashlib.sha256(h.hexdigest().encode()).hexdigest()[:24]

def get_embeddings(endpoint, model, terms, cache_dir):
    key = cache_key(endpoint, model, terms)
    path = os.path.join(cache_dir, f"{model.replace('/','_')}__{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            rec = json.load(f)
        if rec["terms"] == terms:  # exact input match
            return np.array(rec["embeddings"]), rec
    embs = embed(endpoint, model, terms)
    rec = {"terms": terms, "model": model, "embedded_text": [MODEL_PREFIXES.get(model, "") + t for t in terms],
           "embeddings": embs.tolist(),
           "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with open(path, "w") as f:
        json.dump(rec, f)
    return embs, rec

def analyze(emb, terms):
    """Full analysis from raw embeddings. Returns documented data structure."""
    norm = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    cos = norm @ norm.T
    n = len(terms)
    # self-EXCLUDED centrality: mean of cosines to all OTHER terms
    centrality = (cos.sum(axis=1) - np.diag(cos)) / (n - 1)
    # flag duplicates (cos >= 0.999) without removing them
    dupes = [(terms[i], terms[j], round(float(cos[i,j]), 3))
             for i in range(n) for j in range(i+1, n) if cos[i,j] >= 0.999]
    # PCA on CENTERED embeddings
    pca = PCA(n_components=min(3, n - 1)).fit(norm)
    coords = pca.transform(norm)
    evr = pca.explained_variance_ratio_.tolist()
    retained = float(sum(evr))
    # degenerate-input guard: identical points → zero variance on some PCs
    if retained <= 0 or not all(np.isfinite(coords).flatten()):
        raise RuntimeError("degenerate input: zero-variance embedding set")
    lo, hi = centrality.min(), centrality.max()
    def th(t):
        t = 0.0 if hi == lo else max(0.0, min(1.0, (t - lo) / (hi - lo)))
        for (t0, c0), (t1, c1) in zip(THERMAL_STOPS, THERMAL_STOPS[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0) if t1 > t0 else 0
                return '#%02x%02x%02x' % tuple(int(a + (b - a) * f) for a, b in zip(c0, c1))
    return {
        "terms": terms,
        "coordinates": {f"PC{k+1}": coords[:, k].tolist() for k in range(coords.shape[1])},
        "cosine_matrix": [[round(float(x), 6) for x in row] for row in cos],
        "centrality_self_excluded": [float(x) for x in centrality],
        "colors": [th(x) for x in centrality],
        "pca": {
            "centered": True,
            "center_mean": pca.mean_.tolist(),
            "components": pca.components_.tolist(),      # PC = w·d coefficients, full weight vectors
            "explained_variance": pca.explained_variance_.tolist(),
            "explained_variance_ratio": evr,
            "retained_variance": retained,
        },
        "duplicates_flagged_not_removed": dupes,
        "degenerate": n < 4,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("OLLAMA_ENDPOINT", "http://localhost:11434"))
    ap.add_argument("--themes", default="themes.json", help="JSON file: {theme: [terms]}")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", default="data/exports/site-data.json")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--full-precision-out", default=None,
                    help="optional path for raw-embeddings verification artifact")
    args = ap.parse_args()
    themes = json.load(open(args.themes))
    os.makedirs(args.cache_dir, exist_ok=True)
    out = {"format_version": DATA_FORMAT_VERSION, "generator_version": GENERATOR_VERSION,
           "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "endpoint": args.endpoint,
           "model_prefixes": MODEL_PREFIXES, "sets": {}}
    full = {}
    for setname, terms in themes.items():
        out["sets"][setname] = {"__terms__": terms}
        full[setname] = {}
        for model in args.models:
            emb, rec = get_embeddings(args.endpoint, model, terms, args.cache_dir)
            res = analyze(emb, terms)
            res["model"] = model
            res["dim"] = int(emb.shape[1])
            out["sets"][setname][model] = res
            full[setname][model] = {"raw_embeddings": rec["embeddings"],
                                    "normalized_normalized": (emb / np.linalg.norm(emb, axis=1, keepdims=True)).tolist()}
            print(f"{setname} x {model}: dim={res['dim']} evr={res['pca']['retained_variance']*100:.0f}% links dupes={res['duplicates_flagged_not_removed']}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    if args.full_precision_out:
        os.makedirs(os.path.dirname(args.full_precision_out), exist_ok=True)
        json.dump(full, open(args.full_precision_out, "w"))
        print(f"full-precision artifact: {args.full_precision_out}")
    print(f"site data: {args.out}")

if __name__ == "__main__":
    main()
