import random

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from project_ir.config import REPORTS
from project_ir.dataset import document_text, documents, load
from project_ir.modeling.encoder import Encoder


class Preferences(Dataset):
    def __init__(self, groups, queries, texts):
        self.groups = [group for group in groups if group.Label.nunique() > 1]
        self.queries = queries
        self.texts = texts

    def __len__(self):
        return 2 * len(self.groups)

    def __getitem__(self, index):
        group = self.groups[index // 2]
        low, high = sorted(random.sample(list(group.Label.unique()), 2))
        positive = random.choice(group.DocumentId[group.Label == high].tolist())
        negative = random.choice(group.DocumentId[group.Label == low].tolist())
        return self.queries[group.QueryId.iloc[0]], self.texts[positive], self.texts[negative]


class E5Ranker(pl.LightningModule):
    def __init__(self, source, destination, lr):
        super().__init__()
        encoder = Encoder(source, "cpu")
        self.backbone = encoder.model.train()
        self.backbone.requires_grad_(False)
        self.backbone.encoder.layer[-2:].requires_grad_(True)
        self.tokenizer = encoder.tokenizer
        self.weight = torch.nn.Parameter(torch.load(source / "projection.pt", weights_only=True))
        self.destination = destination
        self.lr = lr
        self.best = -1.

    def encode(self, texts, prefix):
        tokens = self.tokenizer([prefix + text for text in texts], padding=True, truncation=True,
                                max_length=128, return_tensors="pt").to(self.device)
        hidden = self.backbone(**tokens).last_hidden_state
        return F.normalize((hidden * tokens.attention_mask.unsqueeze(-1)).sum(1), dim=1)

    def log_step_loss(self, name, loss, batch_idx):
        self.logger.log_metrics({"epoch": self.current_epoch, "batch_idx": batch_idx, "series": name,
                                 name: loss}, step=self.global_step)

    def training_step(self, batch, batch_idx):
        queries, positive, negative = batch
        q = F.normalize(self.encode(queries, "query: ") * self.weight, dim=1)
        pos, neg = self.encode([*positive, *negative], "passage: ").chunk(2)
        loss = F.softplus(50 * (q * (neg - pos)).sum(1)).mean()
        self.log("loss", loss, prog_bar=True, logger=False, batch_size=len(queries))
        self.log_step_loss("train_loss", loss.detach().item(), batch_idx)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        split = ("train", "val")[dataloader_idx]
        query, texts, labels = batch
        q = F.normalize(self.encode([query], "query: ") * self.weight, dim=1)[0]
        scores = torch.cat([self.encode(texts[i:i + 8], "passage: ") @ q
                            for i in range(0, len(texts), 8)]).tolist()
        labels = np.asarray(labels)
        discount = 1 / np.log2(np.arange(min(10, len(labels))) + 2)
        ideal = np.sort(labels)[::-1][:10] @ discount
        ranked = labels[np.argsort(-np.asarray(scores), kind="stable")[:10]]
        self.log(f"{split}_ndcg@10", float(ranked @ discount / ideal if ideal else 0),
                 on_epoch=True, batch_size=1, prog_bar=True, add_dataloader_idx=False)
        high, low = np.where(labels[:, None] > labels[None, :])
        loss = float("nan")
        if len(high):
            values = np.asarray(scores)
            loss = np.logaddexp(0, 50 * (values[low] - values[high])).mean()
        name = "val_loss" if split == "val" else "train_eval_loss"
        self.log_step_loss(name, float(loss), batch_idx)

    def on_validation_epoch_end(self):
        score = self.trainer.callback_metrics["val_ndcg@10"].item()
        if score > self.best:
            self.best = score
            self.backbone.save_pretrained(self.destination)
            self.tokenizer.save_pretrained(self.destination)
            torch.save(self.weight.detach().cpu(), self.destination / "projection.pt")

    def configure_optimizers(self):
        return torch.optim.AdamW((p for p in self.parameters() if p.requires_grad), lr=self.lr)


def fit(data, source, destination, epochs=2, batch_size=2, lr=1e-5, accumulate_grad_batches=4):
    pl.seed_everything(42, workers=True)
    queries, pairs = load(data, True)
    pairs = pairs.sort_values("QueryId", kind="stable")
    train, valid = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                        .split(pairs, groups=pairs.QueryId))
    wanted = set(pairs.DocumentId)
    texts = {d: document_text(t, b) for d, _, t, b in documents(data) if d in wanted}
    groups = [g for _, g in pairs.iloc[train].groupby("QueryId", sort=False)]
    preferences = Preferences(groups, queries, texts)
    def evaluation_loader(indices):
        examples = [(queries[q], [texts[d] for d in g.DocumentId], g.Label.tolist())
                    for q, g in pairs.iloc[indices].groupby("QueryId", sort=False)]
        return DataLoader(examples, batch_size=None)

    logger = CSVLogger(str(REPORTS), name="e5_finetune", flush_logs_every_n_steps=1)
    print(f"CSV: {logger.log_dir}/metrics.csv", flush=True)
    model = E5Ranker(source, destination, lr)
    trainer = pl.Trainer(accelerator="auto", devices=1, max_epochs=epochs, logger=logger,
                         enable_checkpointing=False, num_sanity_val_steps=0,
                         accumulate_grad_batches=accumulate_grad_batches)
    trainer.fit(model, DataLoader(preferences, batch_size=batch_size, shuffle=True),
                [evaluation_loader(train), evaluation_loader(valid)])
    return model.best
