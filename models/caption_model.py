from __future__ import annotations

from collections.abc import Sequence
from typing import Any

BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"

# Block repeated 3-word phrases: BLIP sometimes loops ("dot dot dot dot ..."),
# and stopping the loop early also makes generation finish sooner.
GENERATION_KWARGS = {"max_new_tokens": 24, "no_repeat_ngram_size": 3}


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class BlipCaptionModel:
    """Local BLIP captioner.

    ``quantize=True`` (Fast mode) converts the linear layers of BLIP's text
    decoder to 8-bit integers on CPU. The decoder writes the caption word by
    word, so it is where most of the time goes; the image encoder stays at full
    precision. On the Imagenette test split this was about 1.3x faster than the
    normal batched pipeline, with folder-sorting ARI 0.945 instead of 0.966.
    Quantizing the whole model was faster still, but ARI fell to 0.797.
    """

    def __init__(self, model_name: str = BLIP_MODEL_NAME, device: str | None = None, quantize: bool = False) -> None:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        self.device = device or default_device()
        self.processor = BlipProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(model_name)
        model.eval()
        self.quantized = False
        if quantize and self.device == "cpu":
            model.text_decoder = torch.ao.quantization.quantize_dynamic(
                model.text_decoder, {torch.nn.Linear}, dtype=torch.qint8
            )
            self.quantized = True
        self.model = model.to(self.device)

    def caption(self, image: Any) -> str:
        return self.caption_batch([image])[0]

    def caption_batch(self, images: Sequence[Any]) -> list[str]:
        """Caption several images in one forward pass (faster than one at a time)."""
        if not images:
            return []
        inputs = self.processor(images=list(images), return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **GENERATION_KWARGS)
        return [text.strip() for text in self.processor.batch_decode(output, skip_special_tokens=True)]
