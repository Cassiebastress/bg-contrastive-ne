"""End-to-end tests of the final method (method/bcne.py) and the residual graph at small dimension."""
import numpy as np
import pytest

from common.embed import fit_neg, pca_init
from common.repro import setup_determinism
from method.bcne import bc_ne
from method.bg_term import BackgroundTerm
from method.residual_graph import local_background, residual_graph

rng = np.random.default_rng(0)


def test_residual_graph_small_dimension():
    """Fewer features than the stored directions (D = 5 < 10): directions are capped at D, r is validated."""
    X_T, X_B = rng.standard_normal((60, 5)), rng.standard_normal((80, 5))
    assert local_background(X_T, X_B, 30).V.shape == (60, 5, 5)
    G, R = residual_graph(X_T, X_B, 30, 2)
    assert G.shape == (60, 60) and R.shape == (60, 5)
    with pytest.raises(ValueError):
        residual_graph(X_T, X_B, 30, 6)


def test_direction_count_unchanged_for_wide_data():
    X_T, X_B = rng.standard_normal((40, 20)), rng.standard_normal((50, 20))
    assert local_background(X_T, X_B, 30).V.shape == (40, 20, 10)


def test_bc_ne_is_deterministic_and_matches_the_experiments_call():
    X_T = rng.standard_normal((200, 10)).astype(np.float32)
    X_B = rng.standard_normal((200, 10)).astype(np.float32)
    runs = []
    for _ in range(2):
        setup_determinism(0)
        runs.append(bc_ne(X_T, X_B, 0, n_epochs=20))
    assert runs[0].shape == (200, 2) and np.array_equal(runs[0], runs[1])
    setup_determinism(0)  # the call in scripts/single_stage_run.fit("single"), with fewer epochs
    G, _ = residual_graph(X_T, X_B, 30, 2, k=15)
    direct = fit_neg(pca_init(X_T), G, 0, batch_hook=BackgroundTerm("none"), n_epochs=20)["embd"]
    assert np.array_equal(runs[0], direct)


def test_stage2_rejects_early_exaggeration():
    """The retired stage 2 always runs without early exaggeration; passing it is an error, not a duplicate keyword."""
    from common.embed import stage2
    X = rng.standard_normal((50, 2)).astype(np.float32)
    with pytest.raises(ValueError, match="early exaggeration"):
        stage2(X, None, 0, early_exaggeration=True)
