import numpy as np


def embed(model, texts):
    """Turn texts into lists of numbers."""
    return model.encode(texts, normalize_embeddings=True)


def top_chunks(model, question, chunks, vectors, k=6):
    """Return the closest chunks, with a fair share for each document."""
    q = embed(model, [question])[0]
    scores = vectors @ q
    n_docs = len({c["doc"] for c in chunks})
    per_doc = max(1, k // n_docs)

    picked, count = [], {}
    for i in np.argsort(scores)[::-1]:
        doc = chunks[i]["doc"]
        if count.get(doc, 0) < per_doc:
            picked.append(chunks[i])
            count[doc] = count.get(doc, 0) + 1
        if len(picked) == k:
            break
    return picked
