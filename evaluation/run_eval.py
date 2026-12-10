"""Benchmark Auto Album's AI against a hand-labeled set of images.

Dataset layout: one subfolder per true category, images inside it::

    eval_data/
        Dogs/      dog1.jpg dog2.jpg ...
        Beach/     ...
        Receipts/  ...

Run from the project root::

    python -m evaluation.run_eval --data eval_data

Captions and embeddings are cached in ``.eval_cache/`` so later runs (for
example after changing the clustering) take seconds instead of minutes.

The report covers:
  * Folder sorting: the original keyword sorter (baseline) vs embedding
    clustering, scored with Adjusted Rand Index, NMI and purity, plus how many
    images were left unsorted.
  * Threshold sweep: the folder similarity threshold that scores best.
  * Learning from corrections: folder accuracy on the remaining images after
    the user corrects 1, 3 or 5 images per folder.
  * Search: mean average precision and precision@5 when each folder's name is
    typed as a search.
  * Accuracy breakdown: each accuracy change switched on one at a time.
  * Speed (``--benchmark N``): seconds per image for the original one-at-a-time
    steps vs the batched pipeline vs Fast mode, measured on N images with no
    cache, and how often Fast mode's captions match the normal ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (  # noqa: E402
    adjusted_rand_index,
    average_precision,
    normalized_mutual_info,
    precision_at_k,
    purity,
)
from services.feedback import FolderMemory  # noqa: E402
from dataclasses import replace  # noqa: E402

from services.image_analyzer import ImageAnalyzer, Upload, build_output_plan  # noqa: E402
from services.records import ProcessedImage  # noqa: E402
from services.search import ImageIndex  # noqa: E402
from services.semantic_categorizer import (  # noqa: E402
    DEFAULT_CAPTION_WEIGHT,
    DEFAULT_FOLDER_THRESHOLD,
    PROMPT_TEMPLATE,
    LabelEmbedder,
)
from models.embedding_model import DEFAULT_MIRROR_AVERAGE  # noqa: E402
from utils.images import create_thumbnail_bytes, decode_for_inference, open_image_from_bytes, prepare_inference_image  # noqa: E402
from services.similarity import similarity_threshold_from_ui  # noqa: E402
from utils.constants import (  # noqa: E402
    DEFAULT_SIMILARITY,
    FOLDER_STRATEGY_KEYWORD,
    FOLDER_STRATEGY_SEMANTIC,
    MODE_RENAME_AND_SORT,
    STATUS_RECOGNIZED,
    SUPPORTED_EXTENSIONS,
    UNSORTED_FOLDER,
)

CACHE_VERSION = 2
NEAR_DUPLICATE_THRESHOLD = similarity_threshold_from_ui(DEFAULT_SIMILARITY)


@dataclass(slots=True)
class LabeledImage:
    path: Path
    label: str


def load_dataset(root: Path) -> list[LabeledImage]:
    items: list[LabeledImage] = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        for file in sorted(folder.iterdir()):
            if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS:
                items.append(LabeledImage(file, folder.name))
    return items


def _label_key(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip().casefold()


class Models:
    """Load BLIP and CLIP only when something actually needs them."""

    def __init__(self) -> None:
        self._caption = None
        self._embedding = None

    @property
    def caption(self):
        if self._caption is None:
            from models.caption_model import BlipCaptionModel

            self._caption = BlipCaptionModel()
        return self._caption

    @property
    def embedding(self):
        if self._embedding is None:
            from models.embedding_model import ClipEmbeddingModel

            self._embedding = ClipEmbeddingModel()
        return self._embedding


def _vector(values) -> np.ndarray | None:
    return None if values is None else np.asarray(values, dtype=np.float32)


def _listed(vector) -> list[float] | None:
    return None if vector is None else [float(value) for value in vector]


def analyze_dataset(dataset: list[LabeledImage], models: Models, cache_dir: Path) -> list[ProcessedImage]:
    """Run the app's batched pipeline on every image (cached by file content).

    Also stores each image's plain CLIP embedding (without mirror averaging) so
    the accuracy breakdown can switch that change off.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "analysis.json"
    cache: dict[str, dict] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("_version") != CACHE_VERSION:
            cache = {}
    cache["_version"] = CACHE_VERSION

    datas = [item.path.read_bytes() for item in dataset]
    digests = [hashlib.sha1(data).hexdigest() for data in datas]
    missing = [index for index, digest in enumerate(digests) if digest not in cache]
    if missing:
        print(f"  analyzing {len(missing)} new image(s) with the batched pipeline...")
        analyzer = ImageAnalyzer(models.caption, models.embedding)
        started = time.perf_counter()
        records = analyzer.analyze_many([Upload(dataset[i].path.name, datas[i], i) for i in missing])
        elapsed = time.perf_counter() - started
        for index, record in zip(missing, records, strict=True):
            plain = mirrored = None
            if record.embedding is not None:
                image = decode_for_inference(datas[index])
                plain = models.embedding.embed_images([image], mirror_average=False)[0]
                mirrored = models.embedding.embed_images([image], mirror_average=True)[0]
            cache[digests[index]] = {
                "caption": record.caption,
                "clean_caption": record.clean_caption,
                "status": record.status,
                "embedding": _listed(mirrored),
                "embedding_plain": _listed(plain),
                "caption_embedding": _listed(record.caption_embedding),
                "proposed_name": record.proposed_name,
            }
        print(f"  analyzed {len(missing)} image(s) in {elapsed:.1f}s ({elapsed / len(missing):.2f}s per image)")
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    results: list[ProcessedImage] = []
    for index, (item, digest) in enumerate(zip(dataset, digests, strict=True)):
        cached = cache[digest]
        results.append(
            ProcessedImage(
                id=f"{index:05d}",
                original_name=item.path.name,
                original_bytes=b"",
                extension=item.path.suffix,
                caption=cached["caption"],
                clean_caption=cached["clean_caption"],
                embedding=_vector(cached["embedding"] if DEFAULT_MIRROR_AVERAGE else cached["embedding_plain"]),
                caption_embedding=_vector(cached["caption_embedding"]),
                proposed_name=cached["proposed_name"],
                final_name=cached["proposed_name"],
                status=cached["status"],
                metadata={
                    "true_label": item.label,
                    "embedding_plain": _vector(cached["embedding_plain"]),
                    "embedding_mirror": _vector(cached["embedding"]),
                },
            )
        )
    return results


def score_folders(images: list[ProcessedImage], planned: list[ProcessedImage]) -> dict[str, float]:
    truth = [image.metadata["true_label"] for image in images]
    # Each unsorted image counts as its own one-image folder, so leaving images
    # unsorted is penalized instead of hidden.
    predicted = [
        f"__unsorted_{item.id}" if item.category == UNSORTED_FOLDER else item.category.casefold()
        for item in planned
    ]
    unsorted = sum(1 for item in planned if item.category == UNSORTED_FOLDER)
    folders = {item.category.casefold() for item in planned if item.category != UNSORTED_FOLDER}
    return {
        "ari": adjusted_rand_index(truth, predicted),
        "nmi": normalized_mutual_info(truth, predicted),
        "purity": purity(truth, predicted),
        "unsorted_rate": unsorted / max(1, len(planned)),
        "folders": len(folders),
        "true_folders": len(set(truth)),
    }


def plan(
    images,
    strategy,
    label_embedder=None,
    memory=None,
    threshold=DEFAULT_FOLDER_THRESHOLD,
    caption_weight=DEFAULT_CAPTION_WEIGHT,
    ambiguity_margin=None,
):
    return build_output_plan(
        images,
        sort_mode=MODE_RENAME_AND_SORT,
        similarity_threshold=NEAR_DUPLICATE_THRESHOLD,
        folder_strategy=strategy,
        label_embedder=label_embedder,
        folder_memory=memory,
        folder_threshold=threshold,
        caption_weight=caption_weight,
        ambiguity_margin=ambiguity_margin,
    )


def accuracy_breakdown(images, embed_texts, threshold: float) -> list[tuple[str, dict[str, float]]]:
    """Score folder sorting with each accuracy change added one at a time."""
    plain = [replace(image, embedding=image.metadata["embedding_plain"]) for image in images]
    mirrored = [replace(image, embedding=image.metadata["embedding_mirror"]) for image in images]
    single_phrase = LabelEmbedder(embed_texts, templates=PROMPT_TEMPLATE)
    ensemble = LabelEmbedder(embed_texts)
    w = DEFAULT_CAPTION_WEIGHT
    steps = [
        ("Keyword sorter (original baseline)", plain, FOLDER_STRATEGY_KEYWORD, None, 0.0, None),
        ("Embedding clustering, one phrase per name", plain, FOLDER_STRATEGY_SEMANTIC, single_phrase, 0.0, None),
        ("+ several phrases per name", plain, FOLDER_STRATEGY_SEMANTIC, ensemble, 0.0, None),
        (f"+ caption blending ({w:.2f}) = app default", plain, FOLDER_STRATEGY_SEMANTIC, ensemble, w, None),
        ("Default + mirror averaging (off in app)", mirrored, FOLDER_STRATEGY_SEMANTIC, ensemble, w, None),
        ("Default + ambiguous to unsorted 0.02 (off in app)", plain, FOLDER_STRATEGY_SEMANTIC, ensemble, w, 0.02),
    ]
    rows = []
    for name, subset, strategy, embedder, weight, margin in steps:
        planned = plan(subset, strategy, embedder, threshold=threshold, caption_weight=weight, ambiguity_margin=margin)
        rows.append((name, score_folders(subset, planned)))
    return rows


def benchmark_speed(dataset: list[LabeledImage], models: Models, count: int) -> dict:
    """Seconds per image with no cache: original steps vs batched pipeline vs Fast mode."""
    from models.caption_model import BlipCaptionModel

    sample = dataset[:count]
    datas = [item.path.read_bytes() for item in sample]
    uploads = [Upload(item.path.name, data, index) for index, (item, data) in enumerate(zip(sample, datas, strict=True))]
    blip, clip = models.caption, models.embedding
    blip.caption_batch([decode_for_inference(datas[0])])  # warm-up

    def original() -> None:
        # The app's original per-image steps: full-size decode, a second decode
        # for the thumbnail, one BLIP call and one CLIP call per image.
        for data in datas:
            image = prepare_inference_image(open_image_from_bytes(data))
            create_thumbnail_bytes(data)
            blip.caption_batch([image])
            clip.embed_images([image], mirror_average=False)

    def timed(fn) -> float:
        started = time.perf_counter()
        fn()
        return (time.perf_counter() - started) / len(datas)

    results = {"images": len(datas)}
    results["original"] = timed(original)
    plain_analyzer = ImageAnalyzer(blip, clip, reuse_duplicate_captions=False)
    results["batched"] = timed(lambda: plain_analyzer.analyze_many(uploads))
    reuse_analyzer = ImageAnalyzer(blip, clip, reuse_duplicate_captions=True)
    normal_records: list[ProcessedImage] = []
    results["batched_reuse"] = timed(lambda: normal_records.extend(reuse_analyzer.analyze_many(uploads)))
    results["captions_reused"] = reuse_analyzer.stats["captions_reused"]

    fast_blip = BlipCaptionModel(quantize=True)
    fast_blip.caption_batch([decode_for_inference(datas[0])])
    fast_analyzer = ImageAnalyzer(fast_blip, clip, reuse_duplicate_captions=True)
    fast_records: list[ProcessedImage] = []
    results["fast"] = timed(lambda: fast_records.extend(fast_analyzer.analyze_many(uploads)))

    same = sum(1 for a, b in zip(normal_records, fast_records, strict=True) if a.clean_caption == b.clean_caption)
    pairs = [
        (a.clean_caption, b.clean_caption)
        for a, b in zip(normal_records, fast_records, strict=True)
        if a.clean_caption and b.clean_caption
    ]
    similarity = 0.0
    if pairs:
        left = clip.embed_texts([a for a, _b in pairs], use_cache=False)
        right = clip.embed_texts([b for _a, b in pairs], use_cache=False)
        similarity = float((left * right).sum(axis=1).mean())
    results["fast_identical_captions"] = same / len(datas)
    results["fast_caption_similarity"] = similarity
    return results


def evaluate_feedback(
    images: list[ProcessedImage],
    label_embedder,
    threshold: float,
    shots: list[int],
    seeds: int,
) -> list[dict[str, float]]:
    recognized = [image for image in images if image.status == STATUS_RECOGNIZED and image.embedding is not None]
    by_label: dict[str, list[ProcessedImage]] = {}
    for image in recognized:
        by_label.setdefault(image.metadata["true_label"], []).append(image)

    rows: list[dict[str, float]] = []
    for k in shots:
        accuracies: list[float] = []
        aris: list[float] = []
        for seed in range(seeds):
            rng = random.Random(seed)
            memory = FolderMemory(path=None)
            taught: set[str] = set()
            for label, members in by_label.items():
                for example in rng.sample(members, min(k, len(members) - 1)):
                    memory.add(example.id, label, example.embedding)
                    taught.add(example.id)
            held_out = [image for image in images if image.id not in taught]
            if not held_out or not len(memory):
                continue
            planned = plan(held_out, FOLDER_STRATEGY_SEMANTIC, label_embedder, memory, threshold)
            correct = sum(
                1
                for image, item in zip(held_out, planned, strict=True)
                if _label_key(item.category) == _label_key(image.metadata["true_label"])
            )
            accuracies.append(correct / len(held_out))
            aris.append(score_folders(held_out, planned)["ari"])
        if accuracies:
            rows.append({"shots": k, "accuracy": float(np.mean(accuracies)), "ari": float(np.mean(aris))})
    return rows


def evaluate_search(images: list[ProcessedImage], embed_texts) -> dict[str, float]:
    index = ImageIndex(images)
    labels = sorted({image.metadata["true_label"] for image in index.images})
    average_precisions: list[float] = []
    precisions: list[float] = []
    per_query: dict[str, float] = {}
    for label in labels:
        query = label.replace("_", " ").replace("-", " ")
        query_vector = np.asarray(embed_texts([f"a photo of {query}"]), dtype=np.float32)[0]
        order = np.argsort(-index.scores(query_vector))
        relevant = [index.images[int(position)].metadata["true_label"] == label for position in order]
        average_precisions.append(average_precision(relevant))
        precisions.append(precision_at_k(relevant, 5))
        per_query[query] = average_precisions[-1]
    return {
        "map": float(np.mean(average_precisions)) if average_precisions else 0.0,
        "p_at_5": float(np.mean(precisions)) if precisions else 0.0,
        "per_query": per_query,
    }


def format_report(
    dataset_root: Path, images, baseline, semantic, sweep, best_threshold, feedback, search, breakdown, speed
) -> str:
    labels = sorted({image.metadata["true_label"] for image in images})
    lines = [
        "# Auto Album evaluation",
        "",
        f"Dataset: `{dataset_root}`, {len(images)} images in {len(labels)} labeled folders.",
        "",
        "## Folder sorting",
        "",
        "| Method | ARI | NMI | Purity | Unsorted | Folders made |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, scores in [
        ("Keyword sorter (baseline)", baseline),
        (f"Embedding clustering (threshold {DEFAULT_FOLDER_THRESHOLD:.3f})", semantic),
        (f"Embedding clustering (best threshold on this set, {best_threshold:.3f}; optimistic)", sweep[best_threshold]),
    ]:
        lines.append(
            f"| {name} | {scores['ari']:.3f} | {scores['nmi']:.3f} | {scores['purity']:.1%} | "
            f"{scores['unsorted_rate']:.1%} | {scores['folders']} (true: {scores['true_folders']}) |"
        )
    lines += ["", "### Threshold sweep", "", "| Threshold | ARI | NMI | Folders |", "| --- | --- | --- | --- |"]
    for threshold, scores in sweep.items():
        lines.append(f"| {threshold:.3f} | {scores['ari']:.3f} | {scores['nmi']:.3f} | {scores['folders']} |")
    lines += [
        "",
        "Tuning on the same images you score on flatters the result. For a fair number, pick the",
        "threshold on one labeled set and report the score on a different one.",
        "",
        "## Learning from corrections",
        "",
        "Folder accuracy on the remaining images after correcting k images per folder "
        "(exact folder-name match, averaged over seeds).",
        "",
        "| Corrections per folder | Folder accuracy | ARI |",
        "| --- | --- | --- |",
    ]
    for row in feedback:
        lines.append(f"| {row['shots']} | {row['accuracy']:.1%} | {row['ari']:.3f} |")
    lines += [
        "",
        "## Search",
        "",
        f"Each folder name typed as a search: mean average precision **{search['map']:.3f}**, "
        f"precision@5 **{search['p_at_5']:.1%}**.",
        "",
        "| Query | Average precision |",
        "| --- | --- |",
    ]
    for query, score in search["per_query"].items():
        lines.append(f"| {query} | {score:.3f} |")
    lines += [
        "",
        "## Accuracy breakdown",
        "",
        f"Each change added one at a time (default folder threshold {DEFAULT_FOLDER_THRESHOLD:.3f}).",
        "",
        "| Configuration | ARI | NMI | Purity | Unsorted |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, scores in breakdown:
        lines.append(
            f"| {name} | {scores['ari']:.3f} | {scores['nmi']:.3f} | {scores['purity']:.1%} | {scores['unsorted_rate']:.1%} |"
        )
    if speed:
        original = speed["original"]
        lines += [
            "",
            "## Speed",
            "",
            f"Seconds per image on {speed['images']} images, models already loaded, no cache.",
            "",
            "| Pipeline | Seconds per image | Speedup |",
            "| --- | --- | --- |",
            f"| Original (one image at a time) | {original:.3f} | 1.0x |",
            f"| Batched + fast decoding | {speed['batched']:.3f} | {original / speed['batched']:.1f}x |",
            f"| + near-duplicate caption reuse ({speed['captions_reused']} reused) | {speed['batched_reuse']:.3f} | "
            f"{original / speed['batched_reuse']:.1f}x |",
            f"| + Fast mode (8-bit BLIP) | {speed['fast']:.3f} | {original / speed['fast']:.1f}x |",
            "",
            f"Fast mode captions identical to normal: {speed['fast_identical_captions']:.1%}; "
            f"average CLIP similarity between the two captions: {speed['fast_caption_similarity']:.3f}.",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "eval_data", help="labeled dataset folder")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / ".eval_cache")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "evaluation" / "results")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--benchmark", type=int, default=0, metavar="N", help="also time the pipelines on N images")
    args = parser.parse_args(argv)

    if not args.data.is_dir():
        parser.error(f"dataset folder not found: {args.data}")
    dataset = load_dataset(args.data)
    if not dataset:
        parser.error(f"no labeled images in {args.data}; expected one subfolder per category")
    print(f"Loaded {len(dataset)} images in {len({item.label for item in dataset})} labeled folders.")

    models = Models()
    images = analyze_dataset(dataset, models, args.cache)
    embed_texts = models.embedding.embed_texts
    label_embedder = LabelEmbedder(embed_texts)

    print("Scoring folder sorting...")
    baseline = score_folders(images, plan(images, FOLDER_STRATEGY_KEYWORD))
    semantic = score_folders(images, plan(images, FOLDER_STRATEGY_SEMANTIC, label_embedder))
    sweep = {
        round(float(threshold), 3): score_folders(
            images, plan(images, FOLDER_STRATEGY_SEMANTIC, label_embedder, threshold=float(threshold))
        )
        for threshold in np.arange(0.45, 0.876, 0.025)
    }
    best_threshold = max(sweep, key=lambda threshold: sweep[threshold]["ari"])

    print("Scoring learning from corrections...")
    feedback = evaluate_feedback(images, label_embedder, DEFAULT_FOLDER_THRESHOLD, args.shots, args.seeds)

    print("Scoring search...")
    search = evaluate_search(images, embed_texts)

    print("Scoring accuracy breakdown...")
    breakdown = accuracy_breakdown(images, embed_texts, DEFAULT_FOLDER_THRESHOLD)

    speed = None
    if args.benchmark:
        print(f"Benchmarking speed on {min(args.benchmark, len(dataset))} images...")
        speed = benchmark_speed(dataset, models, args.benchmark)

    report = format_report(
        args.data, images, baseline, semantic, sweep, best_threshold, feedback, search, breakdown, speed
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latest.md").write_text(report, encoding="utf-8")
    (args.out / "latest.json").write_text(
        json.dumps(
            {
                "baseline": baseline,
                "semantic": semantic,
                "sweep": {str(key): value for key, value in sweep.items()},
                "best_threshold": best_threshold,
                "feedback": feedback,
                "search": search,
                "breakdown": breakdown,
                "speed": speed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(report)
    print(f"Saved to {args.out / 'latest.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
