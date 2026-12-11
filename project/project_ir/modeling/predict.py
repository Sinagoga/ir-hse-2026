import numpy as np

from project_ir.config import MODELS
from project_ir.dataset import document_text, documents, load
from project_ir.features import build


def predict(data, output, test_features=None, *, model_path=MODELS / "ltr_passage_e5.cbm",
            e5_path=MODELS / "e5"):
    from catboost import CatBoostRanker

    model = CatBoostRanker()
    model.load_model(str(model_path))
    queries, pairs = load(data, False)
    if test_features is None:
        from .encoder import load_encoder

        frame = build(data, queries, pairs, load_encoder(e5_path))
    else:
        import pandas as pd

        frame = pd.read_parquet(test_features, engine="fastparquet")
        if not frame[pairs.columns].equals(pairs):
            raise ValueError("Кэш признаков не соответствует objects.csv")
    scores = model.predict(frame[model.feature_names_])
    pairs[["ObjectId"]].assign(Score=scores).to_csv(output, index=False)


def submission(data, weights):
    from .encoder import load_encoder

    queries, pairs = load(data, False)
    encoder = load_encoder(weights)
    qvec = dict(zip(queries, encoder.embed(["query: " + q for q in queries.values()])))
    groups = pairs.groupby("DocumentId").indices
    ids = pairs.QueryId.to_numpy()
    scores = np.full(len(pairs), np.nan)
    pending = []

    def flush():
        vectors = encoder.embed(["passage: " + text for _, text in pending])
        for (doc, _), vec in zip(pending, vectors):
            for i in groups[doc]:
                scores[i] = encoder.score(qvec[ids[i]], vec)
        pending.clear()

    for doc, _, title, body in documents(data):
        if doc in groups:
            pending.append((doc, document_text(title, body)))
            if len(pending) == 32:
                flush()
    if pending:
        flush()
    if not np.isfinite(scores).all():
        raise ValueError("Отсутствуют скоры для части кандидатов")
    return pairs[["ObjectId"]].assign(Score=scores)
