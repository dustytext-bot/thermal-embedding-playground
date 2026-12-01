# 🔥 What an LLM Sees — Embedding Space as a Thermal Map

Interactive 3D visualization of real LLM embedding geometry, rendered with a
thermal-camera palette. Three term sets — **Crypto**, **Art**, **Medicine** —
embedded with a real pretrained model (nomic-embed-text, 768 dimensions), projected
to 3D with PCA, colored by semantic centrality.

**[▶ Open the visualization](./index.html)** *(rendered via GitHub Pages — top panel of this repo)*

## How to read it

- **Distance between two points** = how related those two specific concepts are
  (pairwise cosine similarity). Close = same semantic neighborhood.
- **Color of a point** = that concept's average relatedness to *everything else in
  its set* (mean cosine). Red = semantic hub; blue = peripheral outlier.
- **Orange threads** link strongly-related pairs (thickness = strength).
- The translucent surface is the convex hull over each set, colored by the same
  similarity field.

The two channels can disagree — informatively. In the Crypto map, `rug pull` sits
near `defi` yet colors cold: partners in a cool backwater. In Medicine,
`moral failing` is the coldest point while `genetics` warms toward fentanyl —
the model's corpus-fingerprint of the biomedical framing of addiction.

**The thermal palette encodes mathematical similarity — NOT temperature.**

## How it was built

- Real embeddings via `nomic-embed-text` run locally on a Raspberry Pi (ollama).
  No cloud, no API, no cost.
- PCA to 3D (explained variance shown per panel); colors from original 768-dim
  cosine values.
- Fully static page: plotly renders client-side from embedded data. No tracking,
  no backend.
- Sibling private repo with the live test-of-fit harness: `thermal-embedding-viz`.
