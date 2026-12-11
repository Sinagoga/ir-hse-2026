import argparse
from pathlib import Path

from catboost import CatBoostRanker, Pool
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from project_ir.config import DATA, MODELS, REPORTS
from project_ir.dataset import load
from project_ir.features import build, LEXICAL
from project_ir.plots import plot


def metric(pairs, scores):
    values = []
    for _, group in pairs.assign(score=scores).groupby("QueryId"):
        labels = group.Label.to_numpy()
        weights = 1 / np.log2(np.arange(min(len(labels), 10)) + 2)
        ideal = np.sort(labels)[::-1][:10] @ weights
        order = np.argsort(-group.score.to_numpy(), kind="stable")[:10]
        values.append(labels[order] @ weights / ideal if ideal else 0.)
    return np.mean(values)


def ranker(iterations):
    return CatBoostRanker(loss_function="LambdaMart", eval_metric="NDCG:top=10",
                          iterations=iterations, depth=5, learning_rate=.05, random_seed=42,
                          verbose=100, allow_writing_files=False)


def train(data, lexical_only=False, output=MODELS / "ranker.cbm", final_only=False,
          e5_path=MODELS / "e5", train_e5=False):
    queries, pairs = load(data, True)
    pairs = pairs.sort_values("QueryId", kind="stable").reset_index(drop=True)
    train, valid = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                        .split(pairs, groups=pairs.QueryId))
    if train_e5:
        from .hw4_e5 import fit
        fit(data, e5_path, set(pairs.QueryId.iloc[train]))
    encoder = None
    if not lexical_only:
        from .encoder import load_encoder
        encoder = load_encoder(e5_path)
    features = build(data, queries, pairs, encoder)
    results = {"BM25F": metric(pairs.iloc[valid], features.BM25F.iloc[valid])}
    if encoder:
        results["E5"] = metric(pairs.iloc[valid], features.E5.iloc[valid])
    variants = {"LTR": [f for f in LEXICAL if f != "PassageCoverage"],
                "LTR + passage": LEXICAL}
    if encoder:
        variants["LTR + passage + E5"] = list(features.columns)
    if final_only:
        variants = {"LTR + passage + E5": [*LEXICAL, "E5"]}
    best = -1
    for name, columns in variants.items():
        def pool(indices):
            return Pool(features.iloc[indices][columns], pairs.Label.iloc[indices],
                        group_id=pairs.QueryId.iloc[indices])
        model = ranker(1000)
        model.fit(pool(train), eval_set=pool(valid), early_stopping_rounds=100)
        results[name] = metric(pairs.iloc[valid], model.predict(pool(valid)))
        if results[name] > best:
            best, chosen, trees = results[name], columns, model.tree_count_
    final = ranker(trees)
    final.fit(Pool(features[chosen], pairs.Label, group_id=pairs.QueryId))
    final.save_model(str(output))
    if final_only:
        return
    table = pd.Series(results, name="nDCG@10").rename_axis("variant")
    table.to_csv(REPORTS / "validation.csv")
    plot(table)
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", type=Path, default=DATA)
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()
    train(args.data, args.lexical_only)


if __name__ == "__main__":
    main()
