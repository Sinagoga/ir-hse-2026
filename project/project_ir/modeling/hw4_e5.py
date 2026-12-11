import math
import random

import torch
from huggingface_hub import snapshot_download
from torch.nn import functional as F

from project_ir.dataset import document_text, documents, load
from .encoder import load_encoder


def dcg(labels):
    return sum(value / math.log2(i + 2) for i, value in enumerate(labels[:10]))


def fit(data, destination, allowed_queries=None):
    torch.manual_seed(42)
    queries, pairs = load(data, True)
    if allowed_queries is not None:
        pairs = pairs[pairs.QueryId.isin(allowed_queries)]
        queries = {q: text for q, text in queries.items() if q in allowed_queries}
    groups = {q: list(zip(rows.DocumentId, rows.Label))
              for q, rows in pairs.groupby("QueryId", sort=False)}
    wanted = set(pairs.DocumentId)
    texts = {d: document_text(t, b) for d, _, t, b in documents(data) if d in wanted}
    ids = sorted(groups)
    random.Random(42).shuffle(ids)
    if len(ids) < 2:
        raise ValueError("Для обучения и валидации проекции E5 нужны хотя бы два запроса")
    cut = max(1, len(ids) // 5)
    base = snapshot_download("intfloat/multilingual-e5-small",
                             revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
                             allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model"])
    fit_projection(load_encoder(base), destination, groups, queries, texts, ids[cut:], ids[:cut], 6)


def similarity(query, document, weight):
    return F.cosine_similarity(query * weight, document, dim=-1)


def embeddings(encoder, queries, documents):
    query_vectors = encoder.embed(["query: " + text for text in queries.values()])
    doc_vectors = encoder.embed(["passage: " + text for text in documents.values()])
    return dict(zip(queries, query_vectors)), dict(zip(documents, doc_vectors))


def fit_projection(encoder, destination, groups, queries, documents, train, valid, epochs):
    query_vectors, doc_vectors = embeddings(encoder, queries, documents)
    batches = {}
    for q, rows in groups.items():
        vectors = torch.stack([doc_vectors[d] for d, _ in rows])
        labels = torch.tensor([label for _, label in rows])
        batches[q] = query_vectors[q], vectors, labels

    weight = torch.nn.Parameter(torch.ones_like(query_vectors[train[0]]))
    optimizer = torch.optim.AdamW([weight], lr=0.0005)
    rng = random.Random(42)
    best = -1
    for epoch in range(epochs):
        rng.shuffle(train)
        for q in train:
            query, docs, labels = batches[q]
            scores = 50 * similarity(query, docs, weight)
            preferred = labels[:, None] > labels[None, :]
            if preferred.any():
                differences = scores[None, :] - scores[:, None]
                loss = F.softplus(differences[preferred]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total = 0.0
        with torch.no_grad():
            for q in valid:
                query, docs, labels = batches[q]
                order = similarity(query, docs, weight).argsort(descending=True)
                ideal = dcg(sorted(labels.tolist(), reverse=True))
                if ideal:
                    total += dcg(labels[order].tolist()) / ideal
        metric = total / len(valid)
        print(f"Epoch {epoch + 1} nDCG@10 {metric:.5f}", flush=True)
        if metric > best:
            if best < 0:
                encoder.model.save_pretrained(destination)
                encoder.tokenizer.save_pretrained(destination)
            torch.save(weight.detach(), destination / "projection.pt")
            best = metric
