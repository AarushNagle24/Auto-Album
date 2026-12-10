from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from models.caption_model import default_device

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Off: on the Imagenette tuning split, mirror averaging lowered the best
# clustering ARI from 0.970 to 0.952 (see README, Evaluation).
DEFAULT_MIRROR_AVERAGE = False


class ClipEmbeddingModel:
    """Local CLIP image and text embeddings.

    ``mirror_average=True`` embeds each image and its left-right mirror and
    averages the two (test-time augmentation). It is off by default because it
    did not help in the evaluation.
    """

    def __init__(self, model_name: str = CLIP_MODEL_NAME, device: str | None = None, mirror_average: bool = DEFAULT_MIRROR_AVERAGE) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or default_device()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.mirror_average = mirror_average
        self._text_embedding_cache: dict[tuple[str, ...], np.ndarray] = {}

    def embed_image(self, image: Any) -> np.ndarray:
        return self.embed_images([image])[0]

    def embed_images(self, images: Sequence[Any], mirror_average: bool | None = None) -> np.ndarray:
        """Embed several images in one forward pass; returns normalized rows."""
        if not images:
            return np.zeros((0, 0), dtype=np.float32)
        from PIL import ImageOps

        mirror = self.mirror_average if mirror_average is None else mirror_average
        batch = list(images)
        if mirror:
            batch += [ImageOps.mirror(image) for image in images]
        inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            features = self.model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
            if mirror:
                count = len(images)
                features = features[:count] + features[count:]
                features = features / features.norm(dim=-1, keepdim=True)
        return features.detach().cpu().numpy().astype(np.float32)

    def embed_texts(self, texts: Iterable[str], use_cache: bool = True) -> np.ndarray:
        text_tuple = tuple(texts)
        if use_cache and text_tuple in self._text_embedding_cache:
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
        if use_cache:
            self._text_embedding_cache[text_tuple] = embeddings
        return embeddings
