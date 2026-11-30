"""Tests for the exact kNN helpers (common/knn.py)."""
import numpy as np

from common.knn import knn_graph, knn_indices


def test_self_excluded_with_exact_duplicates():
    """With duplicated rows the point itself need not come first among its neighbors; it must still be dropped,
    and its duplicate kept."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 3))
    X[10] = X[3]  # an exact duplicate pair
    X[20] = X[3]  # and a triple
    idx = knn_indices(X, 4)
    assert idx.shape == (30, 4)
    assert not (idx == np.arange(30)[:, None]).any()
    for i, others in ((3, {10, 20}), (10, {3, 20}), (20, {3, 10})):
        assert others <= set(idx[i])


def test_knn_graph_is_symmetric_and_binary():
    X = np.random.default_rng(1).standard_normal((50, 4))
    G = knn_graph(X, k=5)
    assert (G != G.T).nnz == 0 and set(np.unique(G.data)) == {1.0} and G.diagonal().sum() == 0
