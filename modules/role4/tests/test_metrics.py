import numpy as np
import pytest
from sklearn.metrics import f1_score
from metrics import classification_metrics, confusion_matrix

Y = [0, 0, 0, 1, 1, 2, 2, 3]
P = [0, 0, 1, 1, 1, 2, 0, 0]


def test_hand_computed():
    m = classification_metrics(Y, P)
    assert m["confusion_matrix"] == [[2, 1, 0, 0], [0, 2, 0, 0], [1, 0, 1, 0], [1, 0, 0, 0]]
    assert m["accuracy"] == pytest.approx(5 / 8)
    assert m["precision"] == pytest.approx([1 / 2, 2 / 3, 1, 0])
    assert m["recall"] == pytest.approx([2 / 3, 1, 1 / 2, 0])
    assert m["f1"] == pytest.approx([4 / 7, 4 / 5, 2 / 3, 0])
    assert m["macro_precision"] == pytest.approx(13 / 24)
    assert m["macro_recall"] == pytest.approx(13 / 24)
    assert m["macro_f1_paper"] == pytest.approx(13 / 24)
    assert m["macro_f1_per_class"] == pytest.approx((4 / 7 + 4 / 5 + 2 / 3) / 4)
    assert m["support"] == [3, 2, 2, 1]


def test_matches_sklearn():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    assert classification_metrics(y, p)["macro_f1_per_class"] == pytest.approx(
        f1_score(y, p, average="macro"))


def test_two_class_scope():
    assert classification_metrics([0, 3, 3], [0, 3, 0], labels=(0, 3))["confusion_matrix"] == [[1, 0], [1, 1]]


@pytest.mark.parametrize("y,p", [([], []), ([0], [0, 1]), ([0], [9])])
def test_bad_input(y, p):
    with pytest.raises(ValueError):
        confusion_matrix(y, p)


def test_reproduces_authors_full_model_result():
    # confusion matrix and scores from ablation_details.json, Zenodo 23688692
    cm = [[215, 0, 1, 4], [3, 207, 2, 8], [0, 0, 207, 13], [0, 0, 0, 220]]
    y = [i for i, r in enumerate(cm) for _ in range(sum(r))]
    p = [j for r in cm for j, n in enumerate(r) for _ in range(n)]
    m = classification_metrics(y, p)
    assert m["accuracy"] == pytest.approx(0.96477272727272723)
    assert m["macro_f1_per_class"] == pytest.approx(0.96507936294009022)
