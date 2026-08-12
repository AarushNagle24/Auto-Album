from __future__ import annotations

from pathlib import Path
from typing import Iterable

from image_sorter.config.settings import AppSettings
from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.categories import CategoryService
from image_sorter.services.collision_resolver import CollisionResolver
from image_sorter.services.image_loader import ImageLoader, is_supported_image
from image_sorter.services.naming import NamingService
from image_sorter.services.recognition_quality import RecognitionQualityService
from image_sorter.services.similarity import SimilarityService
from image_sorter.services.thumbnail_cache import ThumbnailCache
from image_sorter.services.vision_model import ModelUnavailableError, VisionModelService


class AnalysisPipeline:
    def __init__(
        self,
        settings: AppSettings,
        *,
        vision_model: VisionModelService | None = None,
        image_loader: ImageLoader | None = None,
        naming_service: NamingService | None = None,
        category_service: CategoryService | None = None,
        quality_service: RecognitionQualityService | None = None,
        similarity_service: SimilarityService | None = None,
        collision_resolver: CollisionResolver | None = None,
        thumbnail_cache: ThumbnailCache | None = None,
    ) -> None:
        self.settings = settings
        self.vision_model = vision_model or VisionModelService(
            settings.model_name,
            settings.device_mode,
        )
        self.image_loader = image_loader or ImageLoader()
        self.naming_service = naming_service or NamingService(settings.naming_detail)
        self.category_service = category_service or CategoryService()
        self.quality_service = quality_service or RecognitionQualityService(
            settings.unsorted_sensitivity
        )
        self.similarity_service = similarity_service or SimilarityService(
            settings.similarity_sensitivity
        )
        self.collision_resolver = collision_resolver or CollisionResolver()
        self.thumbnail_cache = thumbnail_cache or ThumbnailCache()

    def process_paths(
        self,
        paths: Iterable[Path],
        mode: AnalysisMode,
        *,
        allow_download: bool = False,
        progress_callback=None,
        cancel_requested=None,
    ) -> list[ImageItem]:
        items: list[ImageItem] = []
        path_list = list(paths)

        for index, path in enumerate(path_list, start=1):
            if cancel_requested and cancel_requested():
                break
            item = self.process_one(Path(path), mode, allow_download=allow_download)
            items.append(item)
            if progress_callback:
                progress_callback(index, len(path_list), item)

        self.similarity_service.apply_similarity_groups(items)
        self.collision_resolver.assign_preview_filenames(items, mode)
        return items

    def process_one(
        self,
        path: Path,
        mode: AnalysisMode,
        *,
        allow_download: bool = False,
    ) -> ImageItem:
        item = ImageItem(source_path=path)

        if not path.exists():
            item.status = AnalysisStatus.FAILED
            item.analysis_error = "Source file is missing."
            self._apply_unsorted(item, mode)
            return item

        if not is_supported_image(path):
            item.status = AnalysisStatus.UNSUPPORTED
            item.unsupported_reason = "Unsupported image format."
            self._apply_unsorted(item, mode)
            return item

        item.thumbnail_path = self.thumbnail_cache.thumbnail_for(path)
        item.perceptual_hash = self.similarity_service.compute_perceptual_hash(path)

        try:
            image = self.image_loader.open_for_model(path)
            analysis = self.vision_model.analyze_image(image, allow_download=allow_download)
        except ModelUnavailableError:
            raise
        except Exception as exc:
            item.status = AnalysisStatus.FAILED
            item.analysis_error = str(exc)
            self._apply_unsorted(item, mode)
            return item

        item.ai_caption = analysis.caption
        item.concepts = analysis.concepts
        item.analysis_error = analysis.error
        status = self.quality_service.assess(
            caption=analysis.caption,
            concepts=analysis.concepts,
            inference_error=analysis.error,
        )

        base_name = None if status.export_as_unsorted else self.naming_service.base_name_from_analysis(
            analysis.caption,
            analysis.concepts,
        )
        if not base_name:
            status = AnalysisStatus.UNSORTED if status is not AnalysisStatus.FAILED else status

        filename = (
            self.naming_service.filename_from_base(base_name, item.original_filename)
            if base_name
            else item.original_filename
        )
        category = self.category_service.assign_category(
            caption=analysis.caption,
            concepts=analysis.concepts,
            original_filename=item.original_filename,
            status=status,
            mode=mode,
        )
        item.set_ai_suggestion(
            base_name=base_name,
            filename=filename,
            category=category,
            status=status,
            caption=analysis.caption,
            concepts=analysis.concepts,
        )
        return item

    def _apply_unsorted(self, item: ImageItem, mode: AnalysisMode) -> None:
        item.proposed_base_name = None
        item.ai_base_name = None
        item.proposed_filename = item.original_filename
        item.proposed_category = "Unsorted" if mode is AnalysisMode.RENAME_SORT else None
        item.ai_category = item.proposed_category
