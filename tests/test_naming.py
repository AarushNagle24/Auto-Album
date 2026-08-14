from services.naming import clean_caption, filename_stem_from_caption, is_uncertain_caption
from utils.filenames import ensure_extension, make_unique_names, safe_original_filename


def test_caption_cleanup_and_filename_generation() -> None:
    caption = "A picture of a golden retriever running on the beach."

    assert clean_caption(caption) == "golden retriever running on the beach"
    assert filename_stem_from_caption(caption) == "golden_retriever_running_on_beach"


def test_generic_caption_is_uncertain() -> None:
    assert is_uncertain_caption("an image")
    assert is_uncertain_caption("a picture of something")
    assert not is_uncertain_caption("black cat on couch")


def test_manual_filename_is_sanitized_and_original_extension_is_preserved() -> None:
    assert ensure_extension("../Cat: on couch.png", ".JPG") == "cat_on_couch.JPG"


def test_safe_original_filename_preserves_normal_unsorted_name() -> None:
    assert safe_original_filename("IMG_92837.JPG") == "IMG_92837.JPG"


def test_duplicate_names_are_numbered_for_all_members() -> None:
    assert make_unique_names(["dog_at_beach.jpg", "dog_at_beach.jpg", "cat.jpg"]) == [
        "dog_at_beach_1.jpg",
        "dog_at_beach_2.jpg",
        "cat.jpg",
    ]


def test_case_insensitive_collisions_are_numbered() -> None:
    assert make_unique_names(["Dog.jpg", "dog.jpg"]) == ["Dog_1.jpg", "Dog_2.jpg"]

