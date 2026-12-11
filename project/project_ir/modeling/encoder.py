from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


class Encoder:
    def __init__(self, path, device):
        self.model = AutoModel.from_pretrained(path).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path)

    @torch.no_grad()
    def embed(self, texts):
        vectors = []
        for start in range(0, len(texts), 32):
            tokens = self.tokenizer(texts[start:start + 32], padding=True, truncation=True,
                                    max_length=128, return_tensors="pt").to(self.model.device)
            hidden = self.model(**tokens).last_hidden_state
            pooled = (hidden * tokens.attention_mask.unsqueeze(-1)).sum(1)
            vectors.append(F.normalize(pooled, dim=1).cpu())
        return torch.cat(vectors)

    def score(self, query, document):
        return F.cosine_similarity(query * self.weight, document, dim=0).item()


def load_encoder(path):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = Encoder(path, device)
    projection = Path(path) / "projection.pt"
    encoder.weight = torch.load(projection, map_location="cpu", weights_only=True) if projection.exists() else 1.
    return encoder
