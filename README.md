# 🔥 What an LLM Sees — Same Terms, Three Embedding Models

Interactive 3D visualization of real LLM embedding geometry, rendered with a
thermal-camera palette. Pick an AI-governance theme; the same terms are embedded
by three real models (nomic-embed-text, mxbai-embed-large, all-minilm) and each
model's geometry renders side-by-side.

**Live site:** https://dustytext-bot.github.io/thermal-embedding-playground/

## Pages

| File | What it is |
|---|---|
| `index.html` | Model-comparison viewer: theme dropdown, three panels, pair inspector, threshold slider, shared-scale & surface toggles |
| `lookfor.html` | "Things to look for" — seven curated structural findings with measured cosines |
| `about.html` | Who made this and how |
| `topics.html` | Alternate view: three topic sets through one model |
| `tools/generate.py` | Reproducible build pipeline (embeddings → PCA → site data) |
| `data/exports/` | Versioned site data + full-precision verification artifacts |

## Reproduce the data

Requirements: Python 3.10+, `pip install -r requirements.txt` (numpy, scikit-learn), and a running
[Ollama](https://ollama.com) with the three embedding models pulled.

```bash
# 1. Edit themes.json (any term sets you like) — cache keys on exact model+terms,
#    so unchanged sets reuse cached embeddings byte-identically.
# 2. Regenerate (endpoint configurable; OLLAMA_ENDPOINT env var also works):
python3 tools/generate.py \
    --endpoint http://localhost:11434 \
    --models nomic-embed-text mxbai-embed-large all-minilm \
    --themes themes.json \
    --out data/exports/site-data.json \
    --full-precision-out data/exports/raw-embeddings.json

# 3. Paste the regenerated JSON into index.html (replace the DATA constant),
#    commit, push — GitHub Pages redeploys.
```

The pipeline validates every embedding response (count, dims, finiteness, zero-norm guard),
flags duplicate/near-identical vectors, caches by `hash(model + exact terms)`, and records
the exact embedded text, timestamps, and generator version in each artifact.

## The math (v2 of the data format)

- **Raw embeddings:** exact model vectors, L2-normalized.
- **Cosine matrix:** full pairwise matrix, exported for verification (and used by the pair inspector).
- **Centrality (point color):** `centrality = (Σᵢ cos(x, tᵢ) − 1) / (n − 1)` — mean similarity to all
  *other* terms, self-similarity excluded.
- **Positions:** PCA on centered normalized vectors; PC1–3 = top-variance axes; retained variance
  reported per panel (axes carry no inherent meaning — only distances between points do).
- **Mesh:** Delaunay-triangulated over the projected points (`alphahull: -1`); its colors interpolate
  the measured point centralities — intermediate surface regions are interpolation, not independent
  measurements.
- **Duplicate/degenerate handling:** duplicates flagged, never silently removed; <4 terms refuses to build (guard).

## Verification artifacts

- `data/exports/site-data.json` — what the page renders (documented format, `format_version: 2.0.0`)
- `data/exports/raw-embeddings.json` — full-precision raw vectors per (theme, model)
- `data/exports/full-pca-artifact.json` — PC weight vectors + centering means (too heavy for the page,
  kept verifiable). Given these, every point position on the site is independently recomputable.

## Honest caveats

- The thermal palette encodes **mathematical similarity, not temperature**.
- Each map shows a model's *final* embedding geometry — training corpus + curation + any guardrail
  shaping, inseparable from outside. Cross-model divergence (e.g., consent↔coercion 0.45 → 0.70) is
  evidence these layers differ between models. Fingerprints of training recipes, not ground truth.

## License

MIT — see [LICENSE](LICENSE).
