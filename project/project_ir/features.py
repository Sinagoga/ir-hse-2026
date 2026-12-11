from collections import Counter
import math
import re

import numpy as np
import pandas as pd

from .dataset import document_text, documents

WORDS = re.compile(r"[^\W_]+")
LEXICAL = ["BM25F", "TitleCoverage", "BodyCoverage", "PassageCoverage", "TitleLength", "BodyLength"]


def tokens(text):
    return WORDS.findall(text.casefold().replace("ё", "е"))


def corpus_stats(data, vocabulary):
    counts = Counter()
    n = title_size = body_size = 0
    for _, _, title, body in documents(data):
        t, b = tokens(title), tokens(body)
        n += 1
        title_size += len(t)
        body_size += len(b)
        counts.update(vocabulary.intersection(set(t).union(b)))
    return n, counts, max(1, title_size / n), max(1, body_size / n)


def build(data, queries, pairs, encoder=None):
    terms = {q: set(tokens(queries[q])) for q in pairs.QueryId.unique()}
    n, df, avg_t, avg_b = corpus_stats(data, set().union(*terms.values()))
    idf = {w: math.log1p((n - freq + .5) / (freq + .5)) for w, freq in df.items()}
    groups = pairs.groupby("DocumentId", sort=False).indices
    names = LEXICAL + (["E5"] if encoder else [])
    result = np.full((len(pairs), len(names)), np.nan, dtype=np.float32)
    query_ids = pairs.QueryId.to_numpy()
    if encoder:
        qvec = dict(zip(terms, encoder.embed(["query: " + queries[q] for q in terms])))
    pending = []

    def flush():
        vectors = encoder.embed(["passage: " + text for _, text in pending])
        for (indices, _), vector in zip(pending, vectors):
            for i in indices:
                result[i, -1] = encoder.score(qvec[query_ids[i]], vector)
        pending.clear()

    for doc, _, title, body in documents(data):
        if doc not in groups:
            continue
        indices = groups[doc]
        t, b = tokens(title), tokens(body)
        tc, bc = Counter(t), Counter(b)
        chunks = [set(b[i:i + 64]) for i in range(0, min(len(b), 1024), 64)]
        for i in indices:
            words = terms[query_ids[i]]
            size = max(1, len(words))
            score = 0.
            for w in words:
                tf = 3 * tc[w] / (.7 + .3 * len(t) / avg_t) + bc[w] / (.25 + .75 * len(b) / avg_b)
                score += idf.get(w, 0.) * 2.2 * tf / (1.2 + tf)
            result[i, :6] = [score, len(words.intersection(tc)) / size,
                             len(words.intersection(bc)) / size,
                             max((len(words & chunk) for chunk in chunks), default=0) / size,
                             len(t), len(b)]
        if encoder:
            pending.append((indices, document_text(title, body)))
            if len(pending) == 32:
                flush()
    if pending:
        flush()
    if np.isnan(result).any():
        raise ValueError("Для части кандидатов отсутствуют документы или признаки")
    return pd.DataFrame(result, columns=names)
