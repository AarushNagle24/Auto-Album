"""Sort images into folders by clustering their CLIP embeddings.

1. Cluster the batch's image embeddings with average linkage (images that look
   alike end up together, whatever words BLIP used to describe them).
2. Send a cluster to a folder the user taught Auto Album, when one matches.
3. Otherwise name the cluster with CLIP zero-shot matching: score candidate names
   (words from the members' captions plus a list of common photo categories)
   against the cluster's average embedding, and give a small bonus to names many
   captions agree on.

Accuracy helpers, all from the same models:
  * Several phrasings per folder name ("a photo of X", "a picture of X", ...),
    averaged, so a name does not hinge on one wording (prompt ensembling).
  * Each image's clustering vector blends its image embedding with the CLIP
    embedding of its BLIP caption (``caption_weight``), so two signals vote.
  * Optionally, an image nearly as close to another folder as to its own goes to
    ``unsorted`` instead of a likely-wrong folder (``ambiguity_margin``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from services.categorizer import candidate_folder_labels, derive_dynamic_categories
from services.clustering import centroid, cluster_ids, normalize_rows
from services.feedback import FolderMemory
from services.records import ProcessedImage
from utils.constants import UNSORTED_FOLDER

TextEmbedFn = Callable[[list[str]], np.ndarray]

# Average cosine similarity two clusters need to share a folder. Tuned by grid
# search on the Imagenette tuning split (scored separately on the test split).
DEFAULT_FOLDER_THRESHOLD = 0.575
# How much one caption vote is worth next to a CLIP similarity score.
CAPTION_VOTE_WEIGHT = 0.03
PROMPT_TEMPLATE = "a photo of {}"
PROMPT_TEMPLATES = (
    "a photo of {}",
    "a picture of {}",
    "a close-up photo of {}",
    "a cropped photo of {}",
    "a bright photo of {}",
    "an image of {}",
)
# Share of the caption's text embedding in each image's clustering vector
# (tuned the same way; 0.35 beat 0, 0.15, 0.25 and 0.5).
DEFAULT_CAPTION_WEIGHT = 0.35

GENERAL_LABELS = [
    "Animals", "Architecture", "Art", "Baby", "Beach", "Bicycles", "Birds", "Boats", "Books",
    "Buildings", "Cars", "Cats", "Charts", "City", "Clothing", "Concert", "Desert", "Diagrams",
    "Documents", "Dogs", "Drawings", "Fireworks", "Fish", "Flowers", "Food", "Forest", "Furniture",
    "Games", "Garden", "Groups Of People", "Horses", "Insects", "Kitchen", "Lake", "Maps", "Memes",
    "Mountains", "Night Sky", "Ocean", "Paintings", "Parties", "People", "Pets", "Plants", "Portraits",
    "Receipts", "Rivers", "Screenshots", "Selfies", "Shoes", "Snow", "Space", "Sports", "Streets",
    "Sunset", "Text", "Toys", "Trains", "Trees", "Vehicles", "Weddings",
]


class LabelEmbedder:
    """Embed folder names as CLIP text prompts, caching each name once.

    Each name is written with every template and the embeddings are averaged.
    """

    def __init__(self, embed_texts: TextEmbedFn, templates: Sequence[str] | str = PROMPT_TEMPLATES) -> None:
        self._embed_texts = embed_texts
        self._templates = (templates,) if isinstance(templates, str) else tuple(templates)
        self._cache: dict[str, np.ndarray] = {}

    def __call__(self, labels: Sequence[str]) -> np.ndarray:
        missing = [label for label in dict.fromkeys(labels) if label not in self._cache]
        if missing:
            per_template = len(self._templates)
            prompts = [template.format(label.lower()) for label in missing for template in self._templates]
            vectors = normalize_rows(np.asarray(self._embed_texts(prompts), dtype=np.float32))
            for index, label in enumerate(missing):
                block = vectors[index * per_template : (index + 1) * per_template]
                self._cache[label] = normalize_rows(block.mean(axis=0))[0]
        return np.stack([self._cache[label] for label in labels])


def derive_semantic_categories(
    images: Iterable[ProcessedImage],
    label_embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    folder_memory: FolderMemory | None = None,
    folder_threshold: float = DEFAULT_FOLDER_THRESHOLD,
    general_labels: Sequence[str] = GENERAL_LABELS,
    caption_weight: float = DEFAULT_CAPTION_WEIGHT,
    ambiguity_margin: float | None = None,
) -> dict[str, str]:
    """Return ``{image id: folder}`` for recognized images.

    Images without an embedding fall back to the caption keyword sorter.
    """
    images = list(images)
    with_embedding = [image for image in images if image.embedding is not None]
    without_embedding = [image for image in images if image.embedding is None]

    assignments: dict[str, str] = {}
    if without_embedding:
        assignments.update(derive_dynamic_categories(without_embedding))
    if not with_embedding:
        return assignments

    by_id = {image.id: image for image in with_embedding}
    vectors = {image.id: clustering_vector(image, caption_weight) for image in with_embedding}
    clusters = cluster_ids(list(vectors.items()), folder_threshold)
    ambiguous = _ambiguous_members(clusters, vectors, ambiguity_margin) if ambiguity_margin is not None else set()
    caption_candidates = {image.id: candidate_folder_labels(image.clean_caption)[:3] for image in with_embedding}

    for members in clusters.values():
        member_images = [by_id[member] for member in members]
        cluster_center = centroid([image.embedding for image in member_images])
        label = ""

        if folder_memory is not None:
            prediction = folder_memory.predict(cluster_center)
            if prediction is not None:
                label = prediction.folder

        if not label:
            label = _name_cluster(member_images, cluster_center, caption_candidates, label_embedder, general_labels)

        for member in members:
            assignments[member] = UNSORTED_FOLDER if member in ambiguous else (label or UNSORTED_FOLDER)

    return assignments


def clustering_vector(image: ProcessedImage, caption_weight: float = DEFAULT_CAPTION_WEIGHT) -> np.ndarray:
    """The image embedding blended with its caption's text embedding, normalized."""
    vector = normalize_rows(np.asarray(image.embedding, dtype=np.float32).reshape(-1))[0]
    if caption_weight <= 0 or image.caption_embedding is None:
        return vector
    text = normalize_rows(np.asarray(image.caption_embedding, dtype=np.float32).reshape(-1))[0]
    if text.shape != vector.shape:
        return vector
    return normalize_rows((1 - caption_weight) * vector + caption_weight * text)[0]


def _ambiguous_members(
    clusters: dict[str, list[str]],
    vectors: dict[str, np.ndarray],
    margin: float,
) -> set[str]:
    """Members of multi-image clusters that are not clearly closer to their own cluster than to another."""
    if len(clusters) < 2:
        return set()
    keys = list(clusters)
    centroids = normalize_rows(np.stack([centroid([vectors[member] for member in clusters[key]]) for key in keys]))
    ambiguous: set[str] = set()
    for own_index, key in enumerate(keys):
        members = clusters[key]
        if len(members) < 2:
            continue
        for member in members:
            scores = centroids @ vectors[member]
            own = scores[own_index]
            scores[own_index] = -np.inf
            if own - float(scores.max()) < margin:
                ambiguous.add(member)
    return ambiguous


def _name_cluster(
    members: list[ProcessedImage],
    cluster_center: np.ndarray,
    caption_candidates: dict[str, list[str]],
    label_embedder: Callable[[Sequence[str]], np.ndarray] | None,
    general_labels: Sequence[str],
) -> str:
    votes: Counter[str] = Counter()
    for member in members:
        for rank, candidate in enumerate(caption_candidates.get(member.id, [])):
            votes[candidate] += 1.0 / (rank + 1)

    if label_embedder is None:
        if not votes:
            return ""
        return max(votes.items(), key=lambda item: (item[1], -len(item[0])))[0]

    candidates = list(dict.fromkeys([*votes, *general_labels]))
    if not candidates:
        return ""
    text_vectors = label_embedder(candidates)
    scores = text_vectors @ cluster_center
    vote_share = np.array([votes.get(candidate, 0.0) / len(members) for candidate in candidates])
    combined = scores + CAPTION_VOTE_WEIGHT * vote_share
    return candidates[int(np.argmax(combined))]
