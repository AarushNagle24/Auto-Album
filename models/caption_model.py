from __future__ import annotations

from typing import Any

BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class BlipCaptionModel:
    def __init__(self, model_name: str = BLIP_MODEL_NAME, device: str | None = None) -> None:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        self.device = device or default_device()
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def caption(self, image: Any, max_new_tokens: int = 24) -> str:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.processor.decode(output[0], skip_special_tokens=True).strip()

