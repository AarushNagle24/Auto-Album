# Image Sorter

A local AI-powered desktop application that intelligently renames and optionally organizes image collections without modifying the original files.

**Image Sorter never modifies original images.** Originals are read-only inputs. Export creates renamed and optionally sorted copies only after the user reviews the proposed plan and clicks **Export Copies**.

## Features

- Add individual images, folders, recursive folders, or drag-and-drop inputs.
- Analyze images locally with the default `microsoft/Florence-2-base` vision model.
- Rename images with short, filesystem-safe descriptive filenames.
- Choose between **Rename + Sort** and **Rename Only** modes.
- Group similar images so related photos receive the same base name with `_1`, `_2`, `_3` numbering.
- Generate specific folders from the analyzed image batch, such as `Golden Retrievers`, `Pepperoni Pizza`, `Fire`, `Amazon Orders`, or `Sports Cars`.
- Merge related images into a shared theme folder when the batch shows they belong together, such as spiral galaxies and star clusters under `Space`.
- Preview the complete proposed folder structure before export.
- Edit proposed filenames, move images between folders, mark images as Unsorted, reset AI suggestions, and reanalyze individual images.
- Export copies with `shutil.copy2()` while preserving original files and metadata where practical.
- Detect and safely resolve duplicate destination filenames without overwriting existing files.
- Use CUDA automatically when available, with CPU fallback.

## Screenshots

Screenshot placeholder:

```text
assets/screenshots/import.png
assets/screenshots/preview.png
```

## Demo GIF

Demo GIF placeholder:

```text
assets/demo.gif
```

## How It Works

```text
Source Image
    -> Image Loader and EXIF orientation correction
    -> VisionModelService
    -> RecognitionQualityService
    -> NamingService
    -> CategoryService
    -> SimilarityService
    -> CollisionResolver
    -> Preview
    -> ExportService copies originals into the selected destination
```

The model output is never used directly as a filesystem path. Captions and concepts are passed through deterministic sanitization and collision resolution first.

## AI Model

The default model is:

```text
microsoft/Florence-2-base
```

The model is loaded through Hugging Face Transformers and runs locally through PyTorch. If the model is not already downloaded, the app prompts before downloading it into the user's local model cache.

For clone-and-run development, `scripts/setup_windows.ps1` downloads the model during setup so the app does not need to ask on first analysis.

## Privacy

Image Sorter is local-first. It does not upload images, thumbnails, filenames, captions, or export plans to hosted AI services. No OpenAI, Gemini, Claude, or other hosted AI APIs are used.

## Installation

Python 3.11 or newer is required.

Recommended Windows setup:

```powershell
.\scripts\setup_windows.ps1
```

That script creates a virtual environment, installs all Python runtime dependencies, and downloads the default local Florence-2 model into the Hugging Face cache. After it finishes, launching the app should not ask the user to install more Python packages.

To skip the up-front model download:

```powershell
.\scripts\setup_windows.ps1 -SkipModelDownload
```

Manual setup:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .[dev]
python .\scripts\prefetch_model.py --device cpu
```

PyTorch installation can vary by machine. For CUDA builds, use the PyTorch install command that matches your GPU and driver from the official PyTorch selector.

## GPU Support

Image Sorter checks:

```python
torch.cuda.is_available()
```

When CUDA is available and the device mode is Automatic, inference runs on the GPU. The Settings dialog shows the detected device.

## CPU Support

A GPU is not required. CPU inference works, but Florence-2 analysis can be much slower on large batches.

## Development Setup

Run the application:

```powershell
python -m image_sorter.main
```

Run tests:

```powershell
python -m pytest
```

The unit tests mock AI inference and do not download the model.

## Building Windows EXE

The project uses PyInstaller with an initial `onedir` build. The model is not embedded in the executable.

```powershell
.\scripts\build_windows.ps1
```

Expected output:

```text
dist/
    ImageSorter/
        ImageSorter.exe
```

## Testing

Current tests cover:

- Source protection and byte-for-byte original preservation.
- Safe export copies.
- Destination collision handling.
- Filename sanitization.
- Similar image grouping and numbering.
- Unsorted behavior in both modes.
- Dynamic category generation.
- Recursive image discovery.
- Missing source files.
- Manual preview rename, move, unsorted, and reset behavior.
- Export cancellation.

## Architecture

```text
src/image_sorter/
    main.py
    config/
    models/
    services/
    ui/
    workers/
    utils/
tests/
assets/
scripts/
.github/workflows/
```

Key services:

- `VisionModelService`: local Florence-2 loading and inference.
- `NamingService`: deterministic safe filename generation.
- `CategoryService`: batch-derived folder generation from captions, concepts, and proposed names.
- `SimilarityService`: perceptual and semantic grouping.
- `CollisionResolver`: preview and destination filename collision handling.
- `ExportService`: copy-only export. It never renames, moves, deletes, or modifies source files.

## Folder Structure

The application keeps original and proposed state separate:

```text
source_path          original read-only file
original_filename   original file name
proposed_filename   editable export copy name
proposed_category   editable export folder
status              Recognized, Low Confidence, Unsorted, Failed, or Unsupported
```

## Limitations

- First local model download can be large and slow.
- CPU inference may be slow for hundreds or thousands of files.
- HEIC and HEIF support depends on Pillow and `pillow-heif` support on the target machine.
- Florence-style captioning does not provide a calibrated universal confidence percentage, so the app uses recognition status labels instead.

## Future Improvements

- Multi-select folder moves.
- Undo stack for preview edits.
- More detailed download progress from Hugging Face.
- Optional custom model selection profiles.
- Better virtualization for very large preview grids.
