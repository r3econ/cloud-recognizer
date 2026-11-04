# Evaluation report

Held-out test photos: 692

- Top-1 accuracy: 61.8%
- Top-3 accuracy: 85.0%

## Per class

| Label | Photos | Top-1 |
|---|---:|---:|
| altocumulus | 48 | 39.6% |
| altostratus | 44 | 29.5% |
| cirrocumulus | 54 | 48.1% |
| cirrostratus | 58 | 36.2% |
| cirrus | 37 | 67.6% |
| clear_sky | 18 | 100.0% |
| contrail | 29 | 93.1% |
| cumulonimbus | 52 | 53.8% |
| cumulus | 43 | 58.1% |
| nimbostratus | 55 | 60.0% |
| not_sky | 142 | 98.6% |
| stratocumulus | 66 | 56.1% |
| stratus | 46 | 34.8% |

## Confidence threshold

`sky coverage` = share of sky photos that get an answer; `answered accuracy` = share of those answers that are right; `not-sky rejected` = share of non-sky photos answered "Point at the sky".

| Threshold | Sky coverage | Answered accuracy | Not-sky rejected |
|---:|---:|---:|---:|
| 0.20 | 97.5% | 53.2% | 98.6% |
| 0.25 | 92.9% | 54.8% | 98.6% |
| 0.30 **(chosen)** | 82.5% | 58.1% | 98.6% |
| 0.35 | 74.0% | 59.5% | 98.6% |
| 0.40 | 66.4% | 61.4% | 99.3% |
| 0.45 | 56.4% | 64.8% | 100.0% |
| 0.50 | 48.4% | 68.0% | 100.0% |
| 0.55 | 42.5% | 70.9% | 100.0% |
| 0.60 | 36.7% | 74.3% | 100.0% |
| 0.65 | 31.6% | 74.7% | 100.0% |
| 0.70 | 26.5% | 78.1% | 100.0% |

![Confusion matrix](confusion_matrix.png)

## Phone photos (GLOBE)

495 NASA GLOBE citizen phone photos (5 could not be downloaded or read). GLOBE's labels merge some types, so an answer counts as right when it falls in any group the volunteers picked. Nimbostratus has no GLOBE group and can't be scored.

- Hit rate: 29.3%
- Answered "Point at the sky": 164

| GLOBE group | Photos | Hit rate |
|---|---:|---:|
| altostratus/stratus | 165 | 13.9% |
| cirrocumulus/altocumulus | 16 | 62.5% |
| cirrus/cirrostratus | 63 | 58.7% |
| clearsky | 135 | 38.5% |
| cumulonimbus | 16 | 12.5% |
| cumulus | 68 | 33.8% |
| stratocumulus | 35 | 0.0% |

| Direction | Photos | Hit rate |
|---|---:|---:|
| East | 93 | 23.7% |
| North | 89 | 29.2% |
| South | 108 | 27.8% |
| Up | 82 | 35.4% |
| West | 123 | 30.9% |
