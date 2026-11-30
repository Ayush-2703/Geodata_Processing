"""Tests for data splitting and class balancing in Module 3."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from module_runner import load


def test_oversampling_is_reproducible():
    module = load("03_bias_harmonization")
    X = np.arange(60, dtype=np.float32).reshape(30, 2)
    y = np.array([0] * 24 + [1] * 6)

    X_first, y_first = module._oversample_minority(X, y, random_state=7)
    X_second, y_second = module._oversample_minority(X, y, random_state=7)

    np.testing.assert_array_equal(X_first, X_second)
    np.testing.assert_array_equal(y_first, y_second)
    assert np.unique(y_first, return_counts=True)[1].tolist() == [24, 24]


def test_balancing_only_changes_training_partition():
    module = load("03_bias_harmonization")
    X = np.arange(200, dtype=np.float32).reshape(100, 2)
    y = np.array([0] * 80 + [1] * 20)

    X_train, X_test, y_train, y_test, _ = module._split_scale(
        X, y, test_size=0.2, rs=42, balance_train=True
    )

    assert len(X_test) == 20
    assert np.unique(y_test, return_counts=True)[1].tolist() == [16, 4]
    assert len(X_train) == 128
    assert np.unique(y_train, return_counts=True)[1].tolist() == [64, 64]
