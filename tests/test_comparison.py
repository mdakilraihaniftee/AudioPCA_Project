import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from run_comparison import PCA, comparison_bases, cosine_basis, descriptor_basis, haar_basis, lda_projection


@pytest.mark.parametrize('make_basis', [cosine_basis, haar_basis])
@pytest.mark.parametrize('size', [24, 25, 400])
def test_ordered_basis_preserves_constant_and_round_trips(make_basis, size):
    basis = make_basis(size)
    np.testing.assert_allclose(basis.T @ basis, np.eye(size), atol=1e-12)
    np.testing.assert_allclose(basis[:, 0], np.ones(size) / np.sqrt(size), atol=1e-12)


def test_separable_basis_matches_band_major_descriptor():
    inputs = np.arange(24 * 16, dtype=float).reshape(24, 16)
    basis = descriptor_basis(cosine_basis)
    expected = cosine_basis(24).T @ inputs @ cosine_basis(16)
    # First directions are the joint DC, then time and frequency mode 1.
    np.testing.assert_allclose(basis[:, :3].T @ inputs.ravel(), expected[[0, 0, 1], [0, 1, 0]], atol=1e-12)


def test_random_projection_is_seeded_and_orthonormal():
    pca = PCA.fit(np.random.default_rng(24).normal(size=(12, 30)))
    basis = comparison_bases(pca, 42)['Random projection']
    np.testing.assert_allclose(basis, comparison_bases(pca, 42)['Random projection'])
    assert not np.allclose(basis, comparison_bases(pca, 43)['Random projection'])
    np.testing.assert_allclose(basis.T @ basis, np.eye(12), atol=1e-12)


def test_lda_directions_separate_classes_with_singular_within_class_covariance():
    labels = np.repeat([0, 1, 2], 2)
    train = np.array([[0, 0, 3, 3, 0, 0], [0, 0, 0, 0, 2, 2], [-10, 10, -10, 10, -10, 10]])
    directions = lda_projection(train, labels)
    assert directions.shape == (3, 2)
    assert np.isfinite(directions).all()
    projected = directions.T @ train
    np.testing.assert_allclose(projected[:, ::2], projected[:, 1::2], atol=1e-10)
    assert np.linalg.matrix_rank(projected[:, 2::2] - projected[:, :1]) == 2
