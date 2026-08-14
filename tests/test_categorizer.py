import numpy as np

from services.categorizer import categorize_caption, candidate_folder_labels, derive_dynamic_categories
from services.records import ProcessedImage
from utils.constants import STATUS_RECOGNIZED, UNSORTED_FOLDER


def test_folder_label_is_derived_from_caption_subject() -> None:
    assert categorize_caption("brown dog running through grass") == "Dog"
    assert categorize_caption("pizza on a wooden table") == "Pizza"


def test_caption_derived_compound_labels_are_kept_when_natural() -> None:
    assert categorize_caption("red sports car parked on street") == "Sports Car"
    assert categorize_caption("mountain lake at sunset") == "Mountain Lake"


def test_uncertain_caption_goes_unsorted() -> None:
    assert categorize_caption("an image") == UNSORTED_FOLDER


def test_color_only_label_is_not_used_as_folder() -> None:
    assert categorize_caption("yellow") == UNSORTED_FOLDER
    assert "Yellow" not in candidate_folder_labels("yellow light shining on black background")


def test_visual_descriptors_are_skipped_for_meaningful_subjects() -> None:
    assert categorize_caption("yellow light shining on black background") == "Light"
    assert categorize_caption("fire bright yellow flames") == "Fire"
    assert categorize_caption("heat map showing temperature air") == "Heat Map"
    assert categorize_caption("spiral galaxies in deep space") == "Galaxy"


def test_code_and_new_do_not_become_folder_labels() -> None:
    assert categorize_caption("new code on a computer screen") == "Computer Screen"
    assert categorize_caption("code new window screenshot") == "Screenshot"
    assert "Code New" not in candidate_folder_labels("code new window screenshot")
    assert "Code" not in candidate_folder_labels("new code on a computer screen")
    assert "New" not in candidate_folder_labels("new code on a computer screen")


def test_ui_text_words_do_not_become_folder_labels() -> None:
    assert categorize_caption("version displayed") == UNSORTED_FOLDER
    assert categorize_caption("version displayed on screen") == UNSORTED_FOLDER
    assert categorize_caption("version displayed on a computer screen") == "Computer Screen"
    assert "Version" not in candidate_folder_labels("version displayed on a computer screen")
    assert "Displayed" not in candidate_folder_labels("version displayed on a computer screen")


def test_malformed_name_fragments_fall_back_to_real_subjects() -> None:
    assert categorize_caption("pleiae") == UNSORTED_FOLDER
    assert categorize_caption("pleiae star cluster in the night sky") == "Star Cluster"
    assert categorize_caption("pleiades star cluster in the night sky") == "Star Cluster"
    assert "Pleiae" not in candidate_folder_labels("pleiae star cluster in the night sky")


def test_ambiguous_object_caption_goes_unsorted_instead_of_junk_folder() -> None:
    assert categorize_caption("close up of objects on a surface") == UNSORTED_FOLDER


def test_dynamic_categories_prefer_repeated_batch_labels() -> None:
    items = [
        ProcessedImage(
            id="one",
            original_name="IMG_1.jpg",
            original_bytes=b"1",
            extension=".jpg",
            clean_caption="yellow dog running through grass",
            embedding=np.array([1.0, 0.0]),
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="two",
            original_name="IMG_2.jpg",
            original_bytes=b"2",
            extension=".jpg",
            clean_caption="black dog sitting on couch",
            embedding=np.array([0.99, 0.01]),
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="three",
            original_name="IMG_3.jpg",
            original_bytes=b"3",
            extension=".jpg",
            clean_caption="pizza on a wooden table",
            embedding=np.array([0.0, 1.0]),
            status=STATUS_RECOGNIZED,
        ),
    ]

    categories = derive_dynamic_categories(items)

    assert categories["one"] == "Dog"
    assert categories["two"] == "Dog"
    assert categories["three"] == "Pizza"


def test_dynamic_categories_merge_specific_variant_with_broader_subject() -> None:
    items = [
        ProcessedImage(
            id="one",
            original_name="IMG_1.jpg",
            original_bytes=b"1",
            extension=".jpg",
            clean_caption="spiral galaxy in deep space",
            embedding=np.array([1.0, 0.0]),
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="two",
            original_name="IMG_2.jpg",
            original_bytes=b"2",
            extension=".jpg",
            clean_caption="galaxies and stars in space",
            embedding=np.array([0.99, 0.01]),
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="three",
            original_name="IMG_3.jpg",
            original_bytes=b"3",
            extension=".jpg",
            clean_caption="distant galaxy with stars",
            embedding=np.array([0.98, 0.02]),
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="four",
            original_name="IMG_4.jpg",
            original_bytes=b"4",
            extension=".jpg",
            clean_caption="space galaxy image",
            embedding=np.array([0.97, 0.03]),
            status=STATUS_RECOGNIZED,
        ),
    ]

    categories = derive_dynamic_categories(
        items,
        similarity_groups={item.id: "space-group" for item in items},
    )

    assert set(categories.values()) == {"Galaxy"}
