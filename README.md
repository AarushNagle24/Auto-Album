# Auto Album

Auto Album is a local Streamlit application that analyzes uploaded images with local AI models, proposes descriptive filenames, optionally sorts copies into folders, previews the complete result, and exports the processed copies.

Auto Album never renames, moves, edits, overwrites, or deletes your original images. Uploaded image bytes are treated as immutable input. ZIP and local-folder exports write new copies from the original bytes so JPEGs and other images are not recompressed just because they were renamed.

## What Auto Album Does

- Upload many images at once.
- Generate local BLIP captions with `Salesforce/blip-image-captioning-base`.
- Generate local CLIP image embeddings with `openai/clip-vit-base-patch32`.
- Create short, readable, filesystem-safe filenames.
- Group near-duplicate images with deterministic numeric suffixes.
- Sort images into folders by clustering their CLIP embeddings, then name each folder with CLIP zero-shot matching.
- Learn your folder choices: correct a few images and similar photos go to the same folders next time.
- Search your photos by typing a description, such as "dog on the beach".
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

Auto Album automatically uses CUDA when PyTorch detects it:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

A GPU is not required. CPU inference works, but large uploads will be slower. The app processes images sequentially and uses resized copies only for model inference; exported files are written from the original upload bytes.

## Speed

The analysis pipeline (`services/image_analyzer.py`) uses the same models but avoids wasted work:

- **Batching.** BLIP captions 8 images per forward pass, and CLIP embeds a whole chunk at once.
- **Fast decoding.** JPEGs are decoded straight at reduced size (Pillow draft mode) in parallel threads, and the preview thumbnail reuses that decode.
- **Near-duplicate caption reuse.** Images that CLIP rates at 0.97 similarity or higher (burst shots, re-saves) share one BLIP caption.
- **Result cache.** Photos analyzed earlier while the app is running are not analyzed again.
- **Loop guard.** BLIP is stopped from repeating phrases ("dot dot dot ..."), which also ends generation sooner.
- **Fast mode** (toggle in the app, off by default). BLIP's text decoder runs in 8-bit: a little faster on CPU, slightly less accurate sorting (see Results).

On 24 phone-sized (12 MP) JPEGs on CPU, batching and fast decoding alone took 0.92 s per image down to 0.45 s (2.1x). Run `python -m evaluation.run_eval --data eval_data --benchmark 50` to measure this on your own photos.

## Privacy

Your images are analyzed locally and the original files are never modified by Auto Album. The application does not send images to external AI providers.

Learned folder choices are stored in `~/.auto_album/folder_memory.npz`. The file holds CLIP embeddings (lists of numbers) and folder names, never the images themselves. **Forget learned folders** in the app deletes it.

## How the AI Works

1. **Captions and embeddings.** BLIP writes a caption for each image (used for the filename). CLIP turns each image into an embedding, a vector where similar-looking images sit close together.
2. **Folder sorting.** Images are grouped with average-linkage agglomerative clustering on their embeddings (`services/clustering.py`). Average linkage only merges groups that are similar on average, so it avoids the "chaining" of single-link grouping, where A is like B and B is like C puts A and C together.
3. **Folder names.** Each cluster's average embedding is compared against CLIP text embeddings of candidate names: words from the members' captions plus a list of common photo categories. The best match wins, with a small bonus for names many captions agree on (`services/semantic_categorizer.py`).
4. **Learning from corrections.** When you move images to a folder and click **Remember my folder choices**, each folder becomes a prototype (the average embedding of its examples). New clusters close enough to a prototype, and clearly closer to it than to any other, go to that folder (`services/feedback.py`).
5. **Accuracy helpers.** Each image's clustering vector blends 35% of its caption's CLIP text embedding into its image embedding. Folder names are matched using several phrasings at once ("a photo of X", "a picture of X", ...). Mirror averaging (`mirror_average`) and sending in-between images to `unsorted` (`ambiguity_margin`) are available but off, because they did not help in the evaluation.
6. **Search.** Your text is embedded with CLIP and compared with every image embedding; the best matches are shown (`services/search.py`).

The original caption-keyword sorter is kept as `folder_strategy="keyword"` and serves as the baseline in the evaluation.

## Evaluation

`evaluation/run_eval.py` measures the AI against a hand-labeled image set.

1. Put images in `eval_data/`, one subfolder per true category (for example `eval_data/Dogs/`, `eval_data/Receipts/`). Aim for 200 or more images across 8 or more categories. Use realistic photos, including some that are hard to tell apart.
2. Run:

```bash
python -m evaluation.run_eval --data eval_data
```

The report is saved to `evaluation/results/latest.md`. It compares the keyword baseline with embedding clustering on Adjusted Rand Index, NMI, purity and unsorted rate. It also sweeps the folder threshold, measures folder accuracy after 1, 3 and 5 corrections per folder, and scores search with mean average precision and precision@5. Captions and embeddings are cached in `.eval_cache/`, so runs after the first take seconds.

To report a fair number, choose the threshold on one labeled set and score on a different one. Then set `DEFAULT_FOLDER_THRESHOLD` in `services/semantic_categorizer.py` to the chosen value.

### Results

Dataset: [Imagenette](https://github.com/fastai/imagenette) (320 px), 10 classes of real photos. Settings were tuned by grid search over 1,040 combinations on 300 images from its train split. All scores below are on 400 *different* images from its validation split, which were never used for tuning.

| | Original keyword sorter | New embedding sorter |
| --- | --- | --- |
| Adjusted Rand Index | 0.513 | **0.966** |
| Purity (images in a folder of the right kind) | 81.0% | **98.8%** |
| Folders created (true: 10) | 54 | **13** |

What each change contributed (ARI on the test images):

| Change | ARI |
| --- | --- |
| Keyword sorter (original) | 0.513 |
| Embedding clustering | 0.926 |
| + several phrasings per folder name | 0.926 (no change; it only affects folder names) |
| + caption blending (35%) | **0.966** |
| Mirror averaging (tested, left off) | 0.853 |
| Ambiguous images to unsorted (tested, left off) | 0.966, with 1.5% of images unsorted |

The threshold tuned on the tuning images (0.575) scored 0.966 on the test images. The best threshold for the test images themselves (0.600) scored 0.967, so the tuning carried over.

- **Learning from corrections:** after correcting 1 image per folder, 80.1% of the remaining images went to the right folder; after 3 per folder, 97.6%.
- **Search:** typing each class name gave mean average precision 0.978 and precision@5 of 100%.
- **Speed (CPU, no cache):** on these 320 px images, 0.77 → 0.48 s per image (1.6x). On 12 MP phone photos, 0.92 → 0.45 s (2.1x), because faster JPEG decoding matters more for large photos. Fast mode brings the 320 px images to 0.42 s per image (1.8x), with ARI 0.945 instead of 0.966. Compressing all of BLIP was faster but dropped ARI to 0.797, so Fast mode compresses only the text decoder.

## Export Options

ZIP export is always available from the browser and preserves the preview folder structure.

Local folder export is intended for locally hosted Streamlit. Browser security prevents a web app from opening a native folder picker reliably across environments, so Auto Album provides a destination path field. The destination is validated and created if needed. Existing files are never overwritten silently; numeric suffixes are added when needed.

## Testing

Run:

```bash
pytest
```

Tests cover filename sanitization, duplicate numbering, dynamic folder assignment, unsorted behavior, similarity grouping, ZIP structure, original-byte preservation, invalid images, local export collision safety, manual preview corrections, average-linkage clustering, CLIP folder naming, learned folders, search, and the evaluation metrics.
