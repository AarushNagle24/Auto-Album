from __future__ import annotations

from pathlib import Path

from image_sorter.config.settings import AppSettings
from image_sorter.models.image_item import AnalysisMode, AnalysisStatus
from image_sorter.services.analysis_pipeline import AnalysisPipeline
from image_sorter.services.vision_model import VisionAnalysis


class MockVisionModel:
    def __init__(self, analysis: VisionAnalysis) -> None:
        self.analysis = analysis

    def analyze_image(self, image, *, allow_download: bool = False) -> VisionAnalysis:
        return self.analysis


def test_analysis_pipeline_preserves_source_bytes(tmp_path: Path, make_image, read_bytes) -> None:
    source = make_image(tmp_path / "IMG_2001.jpg")
    before = read_bytes(source)
    pipeline = AnalysisPipeline(
        AppSettings(),
        vision_model=MockVisionModel(
            VisionAnalysis("Pepperoni pizza on a table", ["pizza", "table"])
        ),
    )

    items = pipeline.process_paths([source], AnalysisMode.RENAME_SORT)

    assert read_bytes(source) == before
    assert items[0].proposed_filename == "pepperoni_pizza.jpg"
    assert items[0].proposed_category == "Pepperoni Pizza"
    assert items[0].status in {AnalysisStatus.RECOGNIZED, AnalysisStatus.LOW_CONFIDENCE}


def test_uncertain_analysis_becomes_unsorted(tmp_path: Path, make_image) -> None:
    source = make_image(tmp_path / "IMG_4001.jpg")
    pipeline = AnalysisPipeline(
        AppSettings(),
        vision_model=MockVisionModel(VisionAnalysis(None, [])),
    )

    items = pipeline.process_paths([source], AnalysisMode.RENAME_SORT)

    assert items[0].status == AnalysisStatus.UNSORTED
    assert items[0].proposed_filename == "IMG_4001.jpg"
    assert items[0].proposed_category == "Unsorted"


def test_short_chart_title_is_named_and_sorted_as_chart(tmp_path: Path, make_image) -> None:
    source = make_image(tmp_path / "IMG_5001.jpg")
    pipeline = AnalysisPipeline(
        AppSettings(),
        vision_model=MockVisionModel(VisionAnalysis("Pers with blue bars", ["bars"])),
    )

    items = pipeline.process_paths([source], AnalysisMode.RENAME_SORT)

    assert items[0].proposed_filename == "bar_chart.jpg"
    assert items[0].proposed_category == "Charts"
