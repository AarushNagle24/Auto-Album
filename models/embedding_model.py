from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from models.caption_model import default_device

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"


class ClipEmbeddingModel:
    def __init__(self, model_name: str = CLIP_MODEL_NAME, device: str | None = None) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or default_device()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self._text_embedding_cache: dict[tuple[str, ...], np.ndarray] = {}

    def embed_image(self, image: Any) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.detach().cpu().numpy()[0].astype(np.float32)

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        text_tuple = tuple(texts)
        if text_tuple in self._text_embedding_cache:
            return self._text_embedding_cache[text_tuple]

        inputs = self.processor(
            text=list(text_tuple),
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_text_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        embeddings = features.detach().cpu().numpy().astype(np.float32)
        self._text_embedding_cache[text_tuple] = embeddings
        return embeddings
