#!/usr/bin/env python3
import argparse
from pathlib import Path

from project_ir.config import MODELS
from project_ir.modeling.predict import predict, submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train-catboost", action="store_true")
    action.add_argument("--finetune-e5", action="store_true")
    action.add_argument("--submission_file", type=Path)
    parser.add_argument("--ranker", choices=["e5", "catboost", "catboost-new"], default=None)
    parser.add_argument("--test-features", type=Path)
    parser.add_argument("--hw2-data", type=Path)
    args = parser.parse_args()
    if args.hw2_data is not None and not args.train_catboost:
        parser.error("--hw2-data используется только с --train-catboost")
    if not args.submission_file and (args.ranker or args.test_features):
        parser.error("--ranker и --test-features используются при создании сабмишена")
    if args.train_catboost:
        from project_ir.modeling.hw4_e5 import fit
        from project_ir.modeling.train import train
        if args.hw2_data is None:
            train(args.data, output=MODELS / "catboost_new.cbm", final_only=True,
                  e5_path=MODELS / "e5_new", train_e5=True)
        else:
            fit(args.hw2_data, MODELS / "e5")
            train(args.data, output=MODELS / "ltr_passage_e5.cbm", final_only=True)
    elif args.finetune_e5:
        from project_ir.modeling.finetune_e5 import fit
        fit(args.data, MODELS / "e5", MODELS / "e5_project")
    elif args.ranker == "e5":
        if args.test_features:
            parser.error("--test-features доступен только для CatBoost")
        submission(args.data, MODELS / "e5_project").to_csv(args.submission_file, index=False)
    elif args.ranker == "catboost-new":
        if args.test_features:
            parser.error("--test-features содержит признаки для исходного CatBoost")
        predict(args.data, args.submission_file, model_path=MODELS / "catboost_new.cbm",
                e5_path=MODELS / "e5_new")
    else:
        predict(args.data, args.submission_file, args.test_features)
