"""BC-NE, the final method: the residual kNN graph of the targets (method/residual_graph.py), embedded by one
750-epoch Neg-t-SNE run from a PCA initialization of the raw targets, with the package defaults and no background
negatives.

This is exactly the fit the later experiments ran (scripts/single_stage_run.fit("single")); the experiment scripts
keep their own copy of the call so that recorded runs stay reproducible as committed.
"""
from common.embed import fit_neg, pca_init
from method.bg_term import BackgroundTerm
from method.residual_graph import residual_graph

K_LOC, R, K, N_EPOCHS = 30, 2, 15, 750


def bc_ne(X_T, X_B, seed, k_loc=K_LOC, r=R, k=K, n_epochs=N_EPOCHS):
    """The (n_T, 2) BC-NE embedding of the target X_T against the background X_B (same features, same preprocessing).

    Call common.repro.setup_determinism(seed) first for bit-reproducible results.
    """
    G, _ = residual_graph(X_T, X_B, k_loc, r, k=k)
    return fit_neg(pca_init(X_T), G, seed, batch_hook=BackgroundTerm("none"), n_epochs=n_epochs)["embd"]
