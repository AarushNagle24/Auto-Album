from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from typing import Any

from image_sorter.config.settings import DEFAULT_MODEL, DEVICE_AUTOMATIC, DEVICE_CPU, DEVICE_CUDA
from image_sorter.services.naming import tokenize_text, unique_preserving_order


class ModelUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class VisionAnalysis:
    caption: str | None
    concepts: list[str]
    error: str | None = None


class VisionModelService:
    def __init__(self, model_name: str = DEFAULT_MODEL, device_mode: str = DEVICE_AUTOMATIC) -> None:
        self.model_name = model_name
        self.device_mode = device_mode
        self.device = "cpu"
        self.processor: Any | None = None
        self.model: Any | None = None
        self._torch: Any | None = None

    def load_model(self, *, allow_download: bool = False) -> None:
        if self.model is not None and self.processor is not None:
            return

        missing_dependencies = self._missing_runtime_dependencies()
        if missing_dependencies:
            names = ", ".join(missing_dependencies)
            raise ModelUnavailableError(
                "Setup is incomplete. Missing local runtime dependencies: "
                f"{names}. Run scripts/setup_windows.ps1 or reinstall with pip install -e ."
            )

        try:
            import torch
            from transformers import PretrainedConfig
            from transformers import AutoModelForCausalLM, AutoProcessor
        except Exception as exc:
            raise ModelUnavailableError(
                "PyTorch and Transformers are required for local AI analysis."
            ) from exc

        # Florence-2 remote config code from Hugging Face expects this legacy
        # PretrainedConfig attribute. Some Transformers releases moved it into
        # generation config, so keep local model loading resilient.
        if not hasattr(PretrainedConfig, "forced_bos_token_id"):
            PretrainedConfig.forced_bos_token_id = None

        self._torch = torch
        self.device = self._select_device(torch)

        processor_kwargs = {
            "trust_remote_code": True,
            "local_files_only": not allow_download,
        }
        model_kwargs = {
            **processor_kwargs,
            "attn_implementation": "eager",
        }
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_name, **processor_kwargs)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        except Exception as exc:
            if not allow_download:
                raise ModelUnavailableError(
                    "The local AI model is not available yet. Download it before analysis."
                ) from exc
            raise ModelUnavailableError(f"Could not load AI model: {exc}") from exc

        self.model.to(self.device)
        self.model.eval()

    def analyze_image(self, image, *, allow_download: bool = False) -> VisionAnalysis:
        try:
            self.load_model(allow_download=allow_download)
            assert self.processor is not None
            assert self.model is not None
            assert self._torch is not None

            prompt = "<DETAILED_CAPTION>"
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            inputs = {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }

            with self._torch.inference_mode():
                generated_ids = self.model.generate(
                    input_ids=inputs.get("input_ids"),
                    attention_mask=inputs.get("attention_mask"),
                    pixel_values=inputs.get("pixel_values"),
                    max_new_tokens=96,
                    num_beams=1,
                    do_sample=False,
                    use_cache=False,
                )

            generated_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=False,
            )[0]
            parsed = self.processor.post_process_generation(
                generated_text,
                task=prompt,
                image_size=(image.width, image.height),
            )
            caption = parsed.get(prompt) if isinstance(parsed, dict) else None
            caption = caption or generated_text
            caption = self._clean_caption(caption)
            return VisionAnalysis(caption=caption, concepts=self._extract_concepts(caption))
        except ModelUnavailableError:
            raise
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self._torch is not None:
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass
            return VisionAnalysis(caption=None, concepts=[], error=str(exc))
        except Exception as exc:
            return VisionAnalysis(caption=None, concepts=[], error=str(exc))

    def unload(self) -> None:
        self.model = None
        self.processor = None
        if self._torch is not None:
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass

    def device_label(self) -> str:
        if self._torch is None:
            try:
                import torch

                return self._device_label(torch)
            except Exception:
                return "CPU"
        return self._device_label(self._torch)

    def _select_device(self, torch) -> str:
        if self.device_mode == DEVICE_CPU:
            return "cpu"
        if self.device_mode == DEVICE_CUDA:
            if not torch.cuda.is_available():
                raise ModelUnavailableError("CUDA was selected but is not available.")
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _device_label(self, torch) -> str:
        if self.device_mode == DEVICE_CUDA or (
            self.device_mode == DEVICE_AUTOMATIC and torch.cuda.is_available()
        ):
            if torch.cuda.is_available():
                return f"{torch.cuda.get_device_name(0)} (CUDA)"
        return "CPU"

    def _clean_caption(self, caption: str) -> str:
        caption = caption.replace("<s>", "").replace("</s>", "")
        caption = caption.replace("<CAPTION>", "")
        caption = caption.replace("<DETAILED_CAPTION>", "")
        caption = caption.replace("<MORE_DETAILED_CAPTION>", "")
        return " ".join(caption.split()).strip()

    def _extract_concepts(self, caption: str | None) -> list[str]:
        tokens = tokenize_text(caption)
        return unique_preserving_order(tokens)[:12]

    def _missing_runtime_dependencies(self) -> list[str]:
        return [
            package
            for package in ("einops", "timm", "torchvision")
            if importlib.util.find_spec(package) is None
        ]
