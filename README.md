# Image Sorter

Image Sorter is a local Streamlit application that analyzes uploaded images with local AI models, proposes descriptive filenames, optionally sorts copies into folders, previews the complete result, and exports the processed copies.

Image Sorter never renames, moves, edits, overwrites, or deletes your original images. Uploaded image bytes are treated as immutable input. ZIP and local-folder exports write new copies from the original bytes so JPEGs and other images are not recompressed just because they were renamed.

## What Image Sorter Does

- Upload many images at once.
- Generate local BLIP captions with `Salesforce/blip-image-captioning-base`.
- Generate local CLIP image embeddings with `openai/clip-vit-base-patch32`.
- Create short, readable, filesystem-safe filenames.
- Group similar images with deterministic numeric suffixes.
- Create folder names dynamically from the analyzed captions in the current upload batch.
- Choose either **Rename images only** or **Rename and sort into folders**.
- Send uncertain images to `unsorted` and preserve their original filenames.
- Preview folders, thumbnails, original names, new names, and AI descriptions.
- Manually edit filenames and folders before export.
- Export as a ZIP, or export copies to a local folder when running locally.

No OpenAI, Gemini, Anthropic, or other paid/cloud AI API is required.

## Installation

Python 3.11 or newer is required.

```bash
git clone <your-repo-url>
cd image-sorter
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

The Hugging Face models download automatically the first time they are used. Expect roughly 1 to 2 GB of local model cache usage depending on the installed Transformers/PyTorch cache contents.

## GPU and CPU Support

Image Sorter automatically uses CUDA when PyTorch detects it:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

A GPU is not required. CPU inference works, but large uploads will be slower. The app processes images sequentially and uses resized copies only for model inference; exported files are written from the original upload bytes.

## Privacy

Your images are analyzed locally and the original files are never modified by Image Sorter. The application does not send images to external AI providers.

## Export Options

ZIP export is always available from the browser and preserves the preview folder structure.

Local folder export is intended for locally hosted Streamlit. Browser security prevents a web app from opening a native folder picker reliably across environments, so Image Sorter provides a destination path field. The destination is validated and created if needed. Existing files are never overwritten silently; numeric suffixes are added when needed.

## Testing

Run:

```bash
pytest
```

Tests cover filename sanitization, duplicate numbering, dynamic folder assignment, unsorted behavior, similarity grouping, ZIP structure, original-byte preservation, invalid images, local export collision safety, and manual preview corrections.
