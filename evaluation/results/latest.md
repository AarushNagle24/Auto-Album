# Auto Album evaluation

Dataset: `eval_data\test`, 400 images in 10 labeled folders.

## Folder sorting

| Method | ARI | NMI | Purity | Unsorted | Folders made |
| --- | --- | --- | --- | --- | --- |
| Keyword sorter (baseline) | 0.513 | 0.707 | 81.0% | 0.0% | 54 (true: 10) |
| Embedding clustering (threshold 0.575) | 0.966 | 0.968 | 98.8% | 0.0% | 13 (true: 10) |
| Embedding clustering (best threshold on this set, 0.600; optimistic) | 0.967 | 0.969 | 98.8% | 0.0% | 14 (true: 10) |

### Threshold sweep

| Threshold | ARI | NMI | Folders |
| --- | --- | --- | --- |
| 0.450 | 0.000 | 0.000 | 1 |
| 0.475 | 0.044 | 0.230 | 2 |
| 0.500 | 0.398 | 0.695 | 5 |
| 0.525 | 0.648 | 0.860 | 8 |
| 0.550 | 0.863 | 0.939 | 11 |
| 0.575 | 0.966 | 0.968 | 13 |
| 0.600 | 0.967 | 0.969 | 14 |
| 0.625 | 0.942 | 0.950 | 19 |
| 0.650 | 0.910 | 0.928 | 30 |
| 0.675 | 0.868 | 0.901 | 36 |
| 0.700 | 0.820 | 0.874 | 43 |
| 0.725 | 0.767 | 0.845 | 51 |
| 0.750 | 0.703 | 0.818 | 59 |
| 0.775 | 0.676 | 0.805 | 70 |
| 0.800 | 0.634 | 0.786 | 77 |
| 0.825 | 0.551 | 0.752 | 88 |
| 0.850 | 0.492 | 0.729 | 96 |
| 0.875 | 0.485 | 0.723 | 100 |

Tuning on the same images you score on flatters the result. For a fair number, pick the
threshold on one labeled set and report the score on a different one.

## Learning from corrections

Folder accuracy on the remaining images after correcting k images per folder (exact folder-name match, averaged over seeds).

| Corrections per folder | Folder accuracy | ARI |
| --- | --- | --- |
| 1 | 80.1% | 0.964 |
| 3 | 97.6% | 0.964 |
| 5 | 97.5% | 0.961 |

## Search

Each folder name typed as a search: mean average precision **0.978**, precision@5 **100.0%**.

| Query | Average precision |
| --- | --- |
| Cassette Player | 0.942 |
| Chainsaw | 0.935 |
| Church | 1.000 |
| French Horn | 0.980 |
| Garbage Truck | 0.997 |
| Gas Pump | 0.996 |
| Golf Ball | 1.000 |
| Parachute | 0.928 |
| Springer Spaniel Dog | 1.000 |
| Tench Fish | 1.000 |

## Accuracy breakdown

Each change added one at a time (default folder threshold 0.575).

| Configuration | ARI | NMI | Purity | Unsorted |
| --- | --- | --- | --- | --- |
| Keyword sorter (original baseline) | 0.513 | 0.707 | 81.0% | 0.0% |
| Embedding clustering, one phrase per name | 0.926 | 0.939 | 98.2% | 0.0% |
| + several phrases per name | 0.926 | 0.939 | 98.2% | 0.0% |
| + caption blending (0.35) = app default | 0.966 | 0.968 | 98.8% | 0.0% |
| Default + mirror averaging (off in app) | 0.853 | 0.930 | 88.5% | 0.0% |
| Default + ambiguous to unsorted 0.02 (off in app) | 0.966 | 0.969 | 99.5% | 1.5% |

## Speed

Seconds per image on 60 images, models already loaded, no cache.

| Pipeline | Seconds per image | Speedup |
| --- | --- | --- |
| Original (one image at a time) | 0.769 | 1.0x |
| Batched + fast decoding | 0.476 | 1.6x |
| + near-duplicate caption reuse (0 reused) | 0.478 | 1.6x |
| + Fast mode (8-bit BLIP) | 0.417 | 1.8x |

Fast mode captions identical to normal: 16.7%; average CLIP similarity between the two captions: 0.907.
