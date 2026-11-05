import numpy as np
import pytest

from cloudrec.config import RecognizerConfig
from cloudrec.evaluate import EvalResult, metrics, pick_threshold, threshold_table, write_report
from cloudrec.labels import ALL_LABELS


def _sample_result() -> EvalResult:
    """20 rows over the 13 labels: mostly confident-correct, some confused, some unsure."""
    rng = np.random.default_rng(3)
    true_idx = rng.integers(0, len(ALL_LABELS), 20)
    probabilities = rng.dirichlet(np.full(len(ALL_LABELS), 0.3), 20).astype(np.float32)
    for row, t in enumerate(true_idx[:12]):  # make the first 12 rows lean toward the truth
        probabilities[row] = 0.5 * probabilities[row]
        probabilities[row, t] += 0.5
    return EvalResult(probabilities, np.full(20, 120.0), true_idx, list(ALL_LABELS))


sample_result = _sample_result()


def test_metrics_on_known_probabilities():
    labels = ["a", "b", "c", "d"]
    r = EvalResult(np.array([[.7, .2, .1, 0], [.1, .6, .3, 0], [.5, .2, .3, 0]]), np.full(3, 120.0),
                   np.array([0, 2, 2]), labels)
    m = metrics(r)
    assert m["top1"] == pytest.approx(1 / 3) and m["top3"] == 1.0
    assert m["confusion"][2] == [1, 1, 0, 0]
    assert m["per_class"]["c"] == {"count": 2, "top1": 0.0}


def test_threshold_table_coverage_never_increases():
    table = threshold_table(sample_result, RecognizerConfig())
    assert [round(row["threshold"], 2) for row in table] == [round(0.2 + 0.05 * i, 2) for i in range(11)]
    coverage = [row["sky_coverage"] for row in table]
    assert coverage == sorted(coverage, reverse=True)


def test_pick_threshold_respects_coverage_floor():
    table = [{"threshold": .3, "sky_coverage": .95, "answered_accuracy": .70, "not_sky_rejected": .8},
             {"threshold": .5, "sky_coverage": .85, "answered_accuracy": .78, "not_sky_rejected": .9},
             {"threshold": .6, "sky_coverage": .70, "answered_accuracy": .85, "not_sky_rejected": .95}]
    assert pick_threshold(table) == .5


def test_report_files_written(tmp_path):
    write_report(metrics(sample_result), threshold_table(sample_result, RecognizerConfig()), tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"report.md", "metrics.json", "confusion_matrix.png"}


def test_threshold_table_counts_uncertain_as_unanswered():
    labels = list(ALL_LABELS)
    p = np.zeros((2, len(labels)), np.float32)
    p[0, labels.index("cumulus")] = .3   # below every threshold in the table → uncertain
    p[1, labels.index("cumulus")] = .9
    r = EvalResult(p, np.full(2, 120.0), np.array([labels.index("cumulus")] * 2), labels)
    row = threshold_table(r, RecognizerConfig(), thresholds=(0.5,))[0]
    assert row["sky_coverage"] == 0.5 and row["answered_accuracy"] == 1.0
