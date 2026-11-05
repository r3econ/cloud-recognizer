# Evaluation report

Held-out test photos: 692

- Top-1 accuracy: 60.4%
- Top-3 accuracy: 85.0%

## Per class

| Label | Photos | Top-1 |
|---|---:|---:|
| altocumulus | 49 | 24.5% |
| altostratus | 44 | 34.1% |
| cirrocumulus | 55 | 58.2% |
| cirrostratus | 58 | 34.5% |
| cirrus | 37 | 70.3% |
| clear_sky | 17 | 100.0% |
| contrail | 29 | 89.7% |
| cumulonimbus | 51 | 51.0% |
| cumulus | 43 | 65.1% |
| nimbostratus | 54 | 38.9% |
| not_sky | 143 | 97.9% |
| stratocumulus | 66 | 57.6% |
| stratus | 46 | 37.0% |

## Confidence threshold

`sky coverage` = share of sky photos that get an answer; `answered accuracy` = share of those answers that are right; `not-sky rejected` = share of non-sky photos answered "Point at the sky".

| Threshold | Sky coverage | Answered accuracy | Not-sky rejected |
|---:|---:|---:|---:|
| 0.20 | 98.4% | 50.9% | 97.9% |
| 0.25 | 95.3% | 52.4% | 98.6% |
| 0.30 | 89.4% | 54.2% | 98.6% |
| 0.35 **(chosen)** | 80.1% | 56.8% | 98.6% |
| 0.40 | 71.6% | 59.8% | 98.6% |
| 0.45 | 63.0% | 63.6% | 99.3% |
| 0.50 | 57.0% | 66.1% | 99.3% |
| 0.55 | 48.3% | 69.1% | 99.3% |
| 0.60 | 42.6% | 70.1% | 99.3% |
| 0.65 | 35.3% | 74.7% | 99.3% |
| 0.70 | 30.4% | 77.2% | 100.0% |

![Confusion matrix](confusion_matrix.png)

## Phone photos (GLOBE)

495 NASA GLOBE citizen phone photos (5 could not be downloaded or read). GLOBE's labels merge some types, so an answer counts as right when it falls in any group the volunteers picked. Nimbostratus has no GLOBE group and can't be scored.

- Hit rate: 27.7%
- Answered "Point at the sky": 200

| GLOBE group | Photos | Hit rate |
|---|---:|---:|
| altostratus/stratus | 165 | 19.4% |
| cirrocumulus/altocumulus | 16 | 68.8% |
| cirrus/cirrostratus | 63 | 33.3% |
| clearsky | 135 | 35.6% |
| cumulonimbus | 16 | 12.5% |
| cumulus | 68 | 35.3% |
| stratocumulus | 35 | 0.0% |

| Direction | Photos | Hit rate |
|---|---:|---:|
| East | 93 | 22.6% |
| North | 89 | 24.7% |
| South | 108 | 21.3% |
| Up | 82 | 45.1% |
| West | 123 | 27.6% |
