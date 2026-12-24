# Trans-RAG

[![Paper](https://img.shields.io/badge/Paper-DASFAA%202026-blue?logo=springer&logoColor=white)](https://link.springer.com/chapter/10.1007/978-981-92-0372-7_35)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)

**Trans-RAG** transforms dense document and query embeddings for retrieval across organizations. Each organization indexes documents with its own key. At search time, the application selects the organizations a user may query, transforms the query once for each of them, and merges the results.

Use Trans-RAG with your embedding model and vector index, or run the [in-memory example](#search-two-indexes) with NumPy.

<p align="center">
  <img src="assets/motivation.png" alt="The security-accuracy-efficiency triangle in cross-organizational retrieval" width="45%">
  <br>
  <em>Figure 1 — Security, accuracy and efficiency in cross-organizational retrieval.</em>
</p>

## vector2Trans

Each stage of the default transformation applies the following operations.

1. Key-derived permutation
2. Input-dependent zero-mean blinding
3. An offset followed by the bounded non-linearity $f_{\beta}(x) = \tanh(\beta x)/\beta$
4. A key-derived orthogonal rotation followed by a second offset
5. Post-transformation blinding
6. Inverse permutation

**Mathematical formulation.** Given a 256-bit organization key $K$ and an input vector $v$ of dimension $d$, the full transformation composes $n$ stages.

$$\mathcal{T}_i(v;\mathcal{K}_i) = \mathcal{T}_i^{(n)} \circ \mathcal{T}_i^{(n-1)} \circ \cdots \circ \mathcal{T}_i^{(1)}(v)$$

Each stage chains a key-derived permutation $P$, input-dependent blinding $B$, bounded non-linearity $f_{\beta}$, orthogonal rotation $W$, and offsets $b$, $c$.

$$\mathcal{T}_i^{(j)}(v) = \mathcal{P}_i^{(j)-1}\!\Bigl( \mathcal{B}_i^{(j+n)}\bigl( f_{\beta}\bigl( \mathcal{B}_i^{(j)}(\mathcal{P}_i^{(j)}(v)) + b_i^{(j)} \bigr) W_i^{(j)} + c_i^{(j)} \bigr) \Bigr)$$

The implementation uses row vectors and applies $\ell_2$ normalization after the last stage. The rotation satisfies $W^\top W = I$. The key and configuration determine the stage parameters. Blinding also depends on the input vector.

For a vector of dimension $d$, the $n$ dense rotations take $O(nd^2)$ work per queried organization. The transformation does not scan the corpus. Index lookup and ranking are separate costs.

<p align="center">
  <img src="assets/overview.png" alt="Trans-RAG overview and vector2Trans pipeline" width="100%">
  <br>
  <em>Figure 2 — Trans-RAG architecture (top) and vector2Trans pipeline (bottom).</em>
</p>

## Installation

From the repository root, install the package in a Python 3.10 or newer environment.

```bash
python -m pip install -e .
```

NumPy and SciPy are sufficient for array input. For tensor input, use an existing PyTorch installation or run `python -m pip install -e ".[torch]"`. Integer arrays, integer tensors and bfloat16 tensors are converted to float32. Vectors and retrieval scores must be finite.

To use the dependency versions in `environment.yml`, create a Conda environment first.

```bash
conda env create -f environment.yml
conda activate transrag
python -m pip install -e .
```

## Search two indexes

Run `python examples/search.py` or use the code below. Each organization indexes three document vectors. The query uses the first document from `org_a`.

```python
import numpy as np
from transrag import KeyRing, TransRAGCore

dim = 32
rng = np.random.default_rng(42)
documents = {
    org: rng.standard_normal((3, dim)).astype(np.float32)
    for org in ("org_a", "org_b")
}
keys = KeyRing.generate(documents.keys(), dim=dim, stages=4)
engine = TransRAGCore(keys)
indexes = engine.transform_documents_by_org(documents)


def search_index(org_id, query, top_k):
    # Transformed vectors have unit length, so the dot product is cosine similarity.
    scores = indexes[org_id] @ query
    return [(str(i), float(scores[i])) for i in np.argsort(-scores)[:top_k]]


hits = engine.search(
    documents["org_a"][0],
    search_index,
    authorized_org_ids=["org_a", "org_b"],
    per_org_top_k=2,
    final_top_k=3,
    score_normalization="none",
)
best = hits[0]
print(best.org_id, best.item_id, round(best.score, 4))
```

Expected output is `org_a 0 1.0`. The query and the indexed document use the same vector and organization key.

## Connect your own retriever

1. Set `dim` to your embedding dimension. Use the same embedding model, vector dtype and organization key for indexing and querying.
2. Transform document batches of shape `(count, dim)` with `engine.transform_documents(org_id, vectors)` before indexing them.
3. Replace `search_index` with a callback that searches the requested index and returns `(item_id, score)` pairs. Higher scores rank first.
4. Pass a one-dimensional query and the organization IDs allowed by your application. Omitting `authorized_org_ids` selects every organization in the keyring.

### Transformation parameters

| `KeyRing.generate` argument | Default | Purpose |
| --- | --- | --- |
| `dim` | Required | Embedding dimension |
| `stages` | `3` | Number of transformation stages |
| `beta` | `0.1` | Nonlinearity parameter |
| `alpha` | `0.05` | Blinding scale |

For standalone transformations, use `transform_vectors` for documents and `transform_query_for_orgs` for queries.

### Ranking

Set `score_normalization` in `engine.search` to choose how to combine results.

| Mode | Scoring |
| --- | --- |
| `minmax` (default) | Scale scores within each organization to [0, 1]. A single hit or a group of identical scores receives 1. |
| `zscore` | Standardize scores within each organization. A constant group receives 0. |
| `rank` | Assign scores by position within each organization, starting at 1 for the top hit. |
| `none` | Compare scores directly, as in the cosine similarity example. |

Ties are ordered by higher raw score, then by organization ID and item ID in ascending order. `per_org_top_k` sets the number of hits requested from each index. `final_top_k` limits the merged results.

### Saving and loading keys

```python
keys.save_dir("org_keys")
engine = TransRAGCore(KeyRing.load_dir("org_keys"))
```

Keep the key directory separate from the indexes and outside version control. The keyring caches transformation parameters across queries. When changing an organization's key or transformation settings, reindex that organization's documents.

## Citation

```bibtex
@inproceedings{liu2026transrag,
  title     = {Trans-RAG: Query-Centric Vector Transformation for Secure Cross-Organizational Retrieval},
  author    = {Liu, Yu and Peng, Kun and Zhang, Wenxiao and Yuan, Fangfang and Cao, Cong and Lu, Wenxuan and Liu, Yanbing},
  booktitle = {Database Systems for Advanced Applications},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-981-92-0372-7_35}
}
```
