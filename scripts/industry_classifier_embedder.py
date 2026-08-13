"""
Wraps sampathkethineedi/industry-classification (a DistilBERT fine-tuned
with a 62-class GICS-style classification head, NOT a sentence-embedding
model) to expose a SentenceTransformer-compatible .encode() interface via
mean-pooled last-hidden-state, so it can be dropped into the existing
compare/optimize scripts unmodified. See module docstring caveat: hidden
states from a classification-fine-tuned model have no guarantee of good
cosine-similarity geometry for retrieval -- this is an experiment, not an
assumption that it will work well.
"""

import torch
from transformers import AutoModel, AutoTokenizer


class MeanPoolingEmbedder:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path)
        self.model.eval()

    def get_sentence_embedding_dimension(self) -> int:
        return self.model.config.hidden_size

    def encode(self, texts, batch_size: int = 32):
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
                out = self.model(**enc)
                token_embeddings = out.last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                pooled = summed / counts
                # L2-normalize so cosine similarity behaves like the other models'
                pooled = pooled / pooled.norm(dim=1, keepdim=True).clamp(min=1e-9)
                all_embeddings.append(pooled)

        result = torch.cat(all_embeddings, dim=0)
        return result[0].tolist() if single else result.tolist()
