from services.records import ProcessedImage
from ui.gallery import album_label, photo_grid_html, result_details, result_headline
from utils.constants import UNSORTED_FOLDER


def _item(name: str, final: str, category: str = "Dogs") -> ProcessedImage:
    return ProcessedImage(
        id=name, original_name=name, original_bytes=b"", extension=".jpg",
        final_name=final, category=category, thumbnail_bytes=b"\xff\xd8fake",
    )


def test_grid_escapes_file_names() -> None:
    html = photo_grid_html([_item('<img src=x onerror="alert(1)">.jpg', "dog.jpg")])
    assert "onerror=\"alert" not in html
    assert "&lt;img" in html


def test_grid_shows_old_name_only_when_renamed_and_staggers_tiles() -> None:
    html = photo_grid_html([_item("IMG_1.jpg", "dog_on_grass.jpg"), _item("same.jpg", "same.jpg")])
    assert ">IMG_1.jpg<" in html and "was " not in html
    assert 'data-photo-id="IMG_1.jpg"' in html and 'tabindex="0"' in html
    assert "Name unchanged" in html
    assert "--delay:0ms" in html and "--delay:28ms" in html


def test_grid_can_label_albums_for_search_results() -> None:
    html = photo_grid_html([_item("a.jpg", "b.jpg", UNSORTED_FOLDER)], show_album=True)
    assert 'class="aa-tile-album">Unsorted<' in html


def test_headline_and_details_read_naturally() -> None:
    assert result_headline(30, 8, 30, sorting=True) == "30 photos, sorted into 8 albums"
    assert result_headline(1, 1, 1, sorting=True) == "1 photo, sorted into 1 album"
    assert result_headline(5, 0, 3, sorting=False) == "5 photos, 3 renamed"
    assert album_label(UNSORTED_FOLDER) == "Unsorted"
    lines = result_details(2, 0, {"images": 10, "seconds": 4.25, "captions_reused": 3, "cache_hits": 0})
    assert lines == [
        "2 photos couldn't be placed and stay in Unsorted with their original names.",
        "Analyzed in 4.2 seconds; 3 near-duplicates shared a description",
    ]


def test_ambient_palette_picks_light_colors_from_photos() -> None:
    from io import BytesIO

    from PIL import Image

    from ui.gallery import ambient_palette

    def jpeg(color: tuple[int, int, int]) -> bytes:
        buffer = BytesIO()
        Image.new("RGB", (40, 40), color).save(buffer, format="JPEG")
        return buffer.getvalue()

    items = [_item("a.jpg", "a.jpg"), _item("b.jpg", "b.jpg")]
    items[0].thumbnail_bytes = jpeg((200, 30, 30))
    items[1].thumbnail_bytes = jpeg((20, 60, 200))
    colors = ambient_palette(items)

    assert len(colors) == 2
    red, blue = (tuple(int(color[i : i + 2], 16) for i in (1, 3, 5)) for color in colors)
    assert red[0] > red[2] and blue[2] > blue[0]  # hue kept
    assert min(red) > 120 and min(blue) > 120  # lightened to a pastel
    assert ambient_palette([_item("c.jpg", "c.jpg")]) == []  # fake thumbnail bytes are skipped
