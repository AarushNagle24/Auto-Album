from __future__ import annotations

import argparse
import sys

from image_sorter.config.settings import DEFAULT_MODEL
from image_sorter.services.vision_model import ModelUnavailableError, VisionModelService


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and cache the local Image Sorter vision model."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "automatic"])
    args = parser.parse_args()

    service = VisionModelService(model_name=args.model, device_mode=args.device)
    try:
        service.load_model(allow_download=True)
    except ModelUnavailableError as exc:
        print(f"Model prefetch failed: {exc}", file=sys.stderr)
        return 1
    finally:
        service.unload()

    print(f"Model cached locally: {args.model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

