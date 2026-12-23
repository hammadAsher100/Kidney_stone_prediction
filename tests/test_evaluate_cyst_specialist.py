import numpy as np

from evaluation.evaluate_cyst_specialist import mask_metrics, paired_group_bootstrap


def test_empty_reference_dice_distinguishes_empty_prediction_from_false_positive():
    empty = np.zeros((8, 8), dtype=bool)
    one_pixel = empty.copy()
    one_pixel[3, 4] = True

    assert mask_metrics(empty, empty)["dice"] == 1.0
    assert mask_metrics(one_pixel, empty)["dice"] == 0.0
    assert mask_metrics(one_pixel, empty)["fp"] == 1


def test_paired_group_bootstrap_is_reproducible_and_paired():
    baseline = [
        {"image": "a.png", "group_id": "g1", "dice": 0.2},
        {"image": "b.png", "group_id": "g2", "dice": 0.6},
    ]
    candidate = [
        {"image": "a.png", "group_id": "g1", "dice": 0.4},
        {"image": "b.png", "group_id": "g2", "dice": 0.8},
    ]

    first = paired_group_bootstrap(baseline, candidate, seed=15, iterations=100)
    second = paired_group_bootstrap(baseline, candidate, seed=15, iterations=100)

    assert first == second
    assert np.isclose(first["mean_dice_delta_candidate_minus_baseline"], 0.2)
    assert first["groups"] == 2


def test_paired_group_bootstrap_rejects_different_image_sets():
    baseline = [{"image": "a.png", "group_id": "g1", "dice": 0.2}]
    candidate = [{"image": "b.png", "group_id": "g1", "dice": 0.3}]

    try:
        paired_group_bootstrap(baseline, candidate, seed=1, iterations=10)
    except ValueError as error:
        assert "same images" in str(error)
    else:
        raise AssertionError("Mismatched paired predictions should be rejected")
