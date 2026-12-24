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
