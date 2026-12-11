import pandas as pd


def load(data, train):
    split = "train" if train else "eval"
    path = data / f"vkmarco-doc{split}-queries.tsv"
    with path.open(encoding="utf-8") as source:
        queries = dict(line.rstrip("\r\n").split("\t", 1) for line in source)
    if train:
        pairs = pd.read_csv(data / "vkmarco-doctrain-qrels.tsv", sep=r"\s+", header=None,
                            names=["QueryId", "unused", "DocumentId", "Label"],
                            dtype={"QueryId": str, "DocumentId": str}).drop(columns="unused")
    else:
        pairs = pd.read_csv(data / "objects.csv", dtype=str, keep_default_na=False)
    return queries, pairs.reset_index(drop=True)


def documents(data):
    with (data / "vkmarco-docs.tsv").open(encoding="utf-8") as source:
        for line in source:
            yield line.rstrip("\r\n").split("\t", 3)


def document_text(title, body):
    return (title[:1500] + " " + body[:4000]).strip()
