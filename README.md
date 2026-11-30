# bg-contrastive-ne

**Background-contrastive neighbor embedding.** This is a t-SNE/UMAP-style 2-D visualization of one dataset (the *target*). It hides the variation that the target shares with a second, reference dataset (the *background*), so the structure specific to the target becomes visible.

This is a research codebase (a McGill COMP 400 project). It holds:
- the method;
- every experiment run so far, with pre-registered predictions, generated results and a report per experiment;
- a summary report for the supervisor.

- [The problem](#the-problem)
- [The method in brief](#the-method-in-brief)
- [What we have found so far](#what-we-have-found-so-far)
- [Where to read more](#where-to-read-more)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Using the method on your own data](#using-the-method-on-your-own-data)
- [Reproducing the experiments](#reproducing-the-experiments)
- [How the experiments are run](#how-the-experiments-are-run)
- [Glossary](#glossary)
- [Third-party code and references](#third-party-code-and-references)

---

## The problem

You often have two datasets in the same feature space:
- **target:** the data you care about. It contains the structure you want to see (the *signal*) mixed with nuisance variation.
- **background:** a dataset that contains only the nuisance variation.

Three examples:
- treated cells (target) vs untreated cells (background);
- tumor samples vs healthy tissue;
- the running example in this repo, MNIST digits pasted onto photos of grass (target) vs photos of grass alone (background).

A standard t-SNE or UMAP plot of the target is often dominated by the nuisance. In the MNIST-on-grass example, images group by how bright the grass is, not by which digit they show.

**Contrastive PCA (cPCA)** ([Abid et al., 2018](https://doi.org/10.1038/s41467-018-04608-8)) is the linear answer. It finds directions with high target variance and low background variance: the top eigenvectors of `C_target − α·C_background`. This project asks the neighbor-embedding version of the question: can we get a t-SNE-like picture of the target in which the background's structure is suppressed?

## The method in brief

Neighbor embeddings such as t-SNE and UMAP work in two steps. They build a k-nearest-neighbor (kNN) graph of the data, then lay out a 2-D embedding. Points joined by graph edges attract each other; other pairs repel. The method, called **BC-NE** in the reports, changes the graph and keeps a standard embedding step.

1. **Background-suppressed (residual) kNN graph: the core.** For each target point:
   - find its `k_loc = 30` nearest background points;
   - subtract their mean and their top `r = 2` principal directions;
   - build the kNN graph on what remains.

   Neighbors in this graph are similar *after* removing the local background variation. This needs no clustering and no global projection. Code: `method/residual_graph.py`.
2. **Neg-t-SNE.** The graph is embedded with Neg-t-SNE ([Damrich et al., ICLR 2023](https://arxiv.org/abs/2206.01816)), a negative-sampling neighbor embedding that sits between t-SNE and UMAP, in one standard 750-epoch run with the package defaults, from a PCA initialization. We use the authors' `contrastive-ne` package, vendored in `third_party/`. Code: `method/bcne.py` (the whole method in one call) and `common/embed.py`.

**Retired: background negatives** (kept to reproduce the earlier phases). The project's *original* method added extra repulsion between target points whose *background* neighborhoods overlap (Jaccard overlap of their nearest background points), in the second stage of a two-stage schedule (a 250-epoch warm-up, then 500 epochs). Negative sampling, unlike NCE, does not put the noise distribution into its classifier, so these negatives change what the embedding learns, roughly "target similarity divided by background similarity" (supervisor report, §3 and §5.2). Once the residual graph existed they added little, so the final method drops them, and the single 750-epoch run replaced the two-stage schedule (`REPORT_single_stage.md`). Reports up to the single-stage phase used the two-stage schedule, also for BC-NE without background negatives; they call the variants BC-NE+BN (residual graph + background negatives) and raw graph + BN. Code: `method/xi_b.py`, `method/bg_term.py`, `common/embed.two_stage`.

## What we have found so far

These are the headline results. Each phase report has the details and caveats. Most real-data results come from MNIST-on-grass, where target = 0.25 × digit + grass (fainter digits in the opacity phase): the background is *added* to the signal. The single-cell phase is the first real dataset whose background is structured (many cell types) rather than added.

| finding | evidence |
|---|---|
| **The residual graph is what makes the method work.** With digits 0/1, BC-NE with background negatives reaches 0.973 digit kNN accuracy, against 0.931 for the original method (background negatives on the raw kNN graph). With digits 0–9 the gap is wider: 0.530 vs 0.226. It wins on every confirmation seed of both. | pre-registered, `REPORT_bsgraph.md`, `REPORT_mnist_grass_0to9.md` |
| **Background negatives add little once the graph is background-suppressed.** With 0/1, results with and without them differ by ≤ 0.002 per seed. With 0–9 they add a small, consistent gain (mean +0.016). | pre-registered, `REPORT_bsgraph.md`, `REPORT_mnist_grass_0to9.md` |
| **BC-NE needs no warm-up.** One standard 750-epoch run matches the two-stage schedule closely on 0/1 and 0–9, so it is now BC-NE's form. | descriptive, with a criterion committed in advance, `REPORT_single_stage.md` |
| **Tuned cPCA → t-SNE beats BC-NE on MNIST-on-grass 0–9.** Its α and number of components were chosen with labels by the same rule that chose BC-NE+BN's m_B. It then wins on every confirmation seed: 0.689, against 0.530 for BC-NE+BN and 0.512 for BC-NE (single run; 0.514 with the two-stage schedule). At the cPCA package's label-free α, the comparison goes the other way (0.433), and with 0/1 it was a tie (0.973 vs 0.955). All of these clearly beat t-SNE and PCA → t-SNE. | pre-registered, `REPORT_mnist_grass_0to9_t3grid.md`, `REPORT_mnist_grass_0to9.md`, `REPORT_bsgraph.md` |
| **BC-NE keeps faint digits separated after t-SNE loses them.** With 0/1 at lower digit opacity, at w = 0.10 BC-NE reaches 0.827–0.842 against 0.596–0.614 for t-SNE, ahead on every seed; the pre-registered t-SNE ≤ 0.60 check fails narrowly. By the project owner's visual judgment, BC-NE separates the digits and t-SNE does not at w = 0.08–0.15. Label-free cPCA matches BC-NE at higher opacity and falls behind at w ≤ 0.10. | pre-registered, `REPORT_mnist_grass_opacity.md` |
| **On real single-cell data, BC-NE is as accurate as the best label-free baselines and gives the clearest two-group layout.** Leukemia patient 027 before vs after transplant, against a healthy donor (the cPCA paper's Figure 3 data): BC-NE's label kNN accuracy is 0.944, ahead of every baseline on all 10 seeds except t-SNE (0.943, not consistent), by +0.004 to +0.020 (cPCA-2D +0.100). Its ARI is 0.758, against at most 0.525. cPCA → t-SNE with α chosen using labels reaches 0.955. Pre and post are separate sequencing runs, so part of the separation may be technical. | pre-registered, `REPORT_scrna.md` |
| **Global cPCA wins whenever the background is simply added to the signal, if α is chosen well.** If target = signal + independent background, the target-minus-background covariance is exactly the signal covariance, so cPCA is exact in the population. Every additive benchmark we ran, synthetic or real, behaves accordingly. On 0–9 the package's label-free α misses the good range (α ≈ 1.3–2.2). | derivation; `REPORT_phase5prep.md`, `REPORT_mnist_grass.md`, `REPORT_mnist_grass_0to9_t3grid.md` |
| **On synthetic benchmarks built so that no single global projection works,** the original method beats every global linear pipeline, including ones chosen with labels. A cluster-then-cPCA pipeline ("local cPCA") does better still. | pre-registered, `REPORT_phase5b.md` |

**Main open question.** The residual graph's intended advantage is suppressing a background that no global projection can remove. On additive real data, a well-tuned global projection is enough, and it wins. On the one structured real background tested so far (single-cell, one patient), BC-NE matches the label-free baselines on accuracy and clearly beats them on the two-group layout, while label-tuned cPCA is slightly more accurate. Whether this holds on more datasets, and with batch effects separated from biology, is open.

## Where to read more

**Start with the supervisor report:** [`docs/supervisor_report/main.pdf`](docs/supervisor_report/main.pdf) (LaTeX source in the same folder, and `docs/supervisor_report.zip` for Overleaf). It is self-contained: the problem, the theory, the final method (BC-NE), how it developed from the earlier background-negative form, and the additive synthetic, MNIST-on-grass and single-cell experiments (Phases 5a/5b, the non-additive synthetic designs, are only in their phase reports). The phase reports below give each experiment's design and full tables; the section "The supervisor report and the repository" maps one to the other.

**For a specific experiment**, the work ran in phases. Each phase has a report at the repository root and a results folder under `results/`. In chronological order:

| phase | question | report | answer in one line |
|---|---|---|---|
| 0 | How does `contrastive-ne` work internally? | `NOTES.md` §1–10 | Package internals, determinism rules, and the two-stage schedule. |
| 1–3 | Build the synthetic data, the background-negative distribution and the trainer hook. | `NOTES.md` (Phases 1–3) | Generators, diagnostics and tests. |
| 4 | Do background negatives reveal hidden signal on synthetic data? | `REPORT.md` | Yes within each background cluster, far beyond controls. But the global layout stays organized by the background. |
| 5 prep | How does cPCA do on the same data? | `REPORT_phase5prep.md` | It nearly solves it, because those benchmarks are additive. |
| 5a | Can we break cPCA with non-additive signals? | `REPORT_phase5a.md` | Mostly not. Background negatives beat a same-cluster oracle control. |
| 5b | Benchmarks where no global projection works ("Design L"). | `REPORT_phase5b.md` | Background negatives beat every global linear pipeline; local cPCA beats them. |
| MNIST-on-grass | Does it work on real images? | `REPORT_mnist_grass.md` | Beats t-SNE controls; cPCA → t-SNE is better. |
| bsgraph | Build the kNN graph on local background residuals. | `REPORT_bsgraph.md` | Big gain; ties cPCA → t-SNE at its label-free α; background negatives now redundant. |
| MNIST 0–9 | Repeat MNIST-on-grass with all ten digits. | `REPORT_mnist_grass_0to9.md` | The residual graph beats cPCA → t-SNE at its label-free α, and the t-SNE controls; background negatives add a small, consistent gain. The cPCA result reverses once cPCA is tuned (tuned T3). |
| single stage | Does BC-NE need the two-stage schedule? | `REPORT_single_stage.md` | No: one 750-epoch run matches it closely on 0/1 and 0–9, so it becomes BC-NE's form. |
| tuned T3 | Was cPCA → t-SNE under-tuned in the 0–9 phase? | `REPORT_mnist_grass_0to9_t3grid.md` | Yes: with α and the number of components tuned like m_B, it beats BC-NE and BC-NE+BN on every seed (0.689 vs 0.512 and 0.530). |
| digit opacity | At what digit opacity does BC-NE separate 0/1 while t-SNE doesn't? | `REPORT_mnist_grass_opacity.md` | Narrowly: at w = 0.10, BC-NE ≥ 0.80 and +0.23 over t-SNE on every seed, but t-SNE is just above 0.60 on two seeds. Visually, w = 0.08–0.15. |
| single-cell | Real data with a structured background: AML patient 027 pre vs post transplant against a healthy donor | `REPORT_scrna.md` | BC-NE most accurate by small margins (consistent against all baselines except t-SNE) and clearly best on ARI (0.758 vs ≤ 0.525); label-tuned cPCA → t-SNE slightly more accurate. |

Other documents:
- `NOTES.md`: working notes, package internals with file/line references, and a short summary of each phase.
- `Initial_Project_Plan.md` and `Phase_5_Plan.md`: the original plans.
- `cluster/README.md`: how to run on the McGill Math Slurm cluster.
- `data/README_mnist_grass.md` and `data/MANIFEST.md`: the MNIST-on-grass recipe and its checksums; `reference/README.md`: where the cPCA authors' recipe and grass images are.
- `data/MANIFEST_scrna.md`: the single-cell data's sources and checksums.
- `docs/plans/`: plans for two later phases, kept for the record.

## Repository layout

| path | contents |
|---|---|
| `method/` | the method: `bcne.py` (BC-NE in one call), `residual_graph.py` (residual kNN graph). Retired, kept for the earlier phases: `xi_b.py` (background-negative distribution), `bg_term.py` (the extra loss term, hooked into the trainer) |
| `common/` | shared infrastructure: `embed.py` (PCA init, Neg-t-SNE fits, the retired two-stage schedule), `knn.py` (exact kNN graphs), `repro.py` (determinism, environment logging), `experiment.py` (run labels, the paired-seed verdict rule, flags), `benchmark*.py` (benchmark runners) |
| `baselines/` | cPCA (`cpca.py`, which reproduces the reference `contrastive` package), cPCA → embedding (`cpca_embed.py`), local cPCA (`local_cpca.py`) |
| `eval/` | metrics: kNN accuracy and recall, global layout metrics, benchmark metrics, background-negative diagnostics |
| `data/` | dataset generators: `synthetic.py` (additive benchmarks), `synthetic_j.py`, `synthetic_k.py`, `synthetic_l.py` (later benchmark designs), `mnist_grass.py` (MNIST-on-grass), `scrna.py` (single-cell RNA-seq: download, checksums, preprocessing) |
| `scripts/` | one script per phase step (`phase4_run.py`, `bsgraph_run.py`, …), plus `*_report.py` and `*_assemble.py`, which generate each report's tables and figures from `results/`, and `supervisor_*.py`, which generate the supervisor report's tables and figures |
| `results/` | every result, one folder per phase: JSON/CSV with the full environment recorded, generated Markdown tables, figures, pre-registration files. Large arrays (`.npy`, `.npz`) are gitignored. |
| `tests/` | pytest suite (run before every experiment) |
| `cluster/` | Slurm job scripts and a parallel launcher for the McGill Math cluster |
| `third_party/contrastive-ne/` | vendored `contrastive-ne` v0.4.0, plus an 11-line hook so the trainer can add a loss term (see `UPSTREAM.md`) |
| `reference/` | links to the cPCA authors' MNIST-on-grass notebook and grass images, which `data/mnist_grass.py` reimplements |
| `docs/supervisor_report/` | the supervisor report (LaTeX, PDF, claims register); `docs/supervisor_report.zip` is the same sources for Overleaf |
| `env/` | pinned environments: `environment.yml` and `pip-freeze.txt` (Mac), `requirements-linux.txt` (cluster) |
| `REPORT*.md` | one report per phase, assembled from `scripts/REPORT*.template.md` and the generated tables |

## Setup

Everything runs on CPU. Python 3.12 and PyTorch 2.14.1 (CPU wheels).

**Linux (and the cluster).** `cluster/setup_env.sh` builds the environment and runs the tests. Read it for the exact steps:
- a conda env with Python 3.12;
- the CPU PyTorch wheels;
- `pip install -r env/requirements-linux.txt`;
- the `contrastive` package `--no-deps` from its checksummed source;
- the vendored `contrastive-ne` in editable mode.

**macOS.** The environment the synthetic experiments ran in is recorded in `env/environment.yml` and `env/pip-freeze.txt`. Install the vendored package last, so the hooked version is the one imported:

```sh
conda env create -f env/environment.yml
conda activate cne-bg
pip install --no-deps contrastive==1.2.0            # the cPCA reference package, without its old pins
pip install --no-deps -e third_party/contrastive-ne  # the vendored, hooked package
```

**Check the install:**

```sh
python -m pytest            # from the repo root; pytest.ini puts the repo on the path
```

> If you use pyenv alongside conda, `conda run` can pick up the wrong interpreter. Call the env's Python by its full path (e.g. `~/miniconda3/envs/cne-bg/bin/python`).

## Using the method on your own data

Run from the repository root (there is no installable package; `pytest.ini` and the scripts put the root on the path).

```python
from common.repro import setup_determinism
from method.bcne import bc_ne

# X_T: (n_T, D) target, X_B: (n_B, D) background, same features and preprocessing
seed = 0
setup_determinism(seed)                 # deterministic algorithms and fixed threads: bit-reproducible runs
Y = bc_ne(X_T, X_B, seed)               # (n_T, 2); defaults k_loc=30, r=2, k=15, n_epochs=750
```

`bc_ne` is the residual graph (`method.residual_graph.residual_graph`) followed by one `common.embed.fit_neg` run from `common.embed.pca_init(X_T)`.

**Reproducing the earlier forms** (retired): background negatives on top of a graph use `method.xi_b.build_xi_b` and `common.embed.two_stage(..., bg_mode="xi_b", m_B=..., xi=...)`; see `scripts/bsgraph_run.py` for the exact calls.

**Runtime.** At n = 5000 and D = 784, one BC-NE run takes about 1–1.5 minutes on one CPU thread (cluster). The residual step does one small SVD per target point.

**Preprocessing.** Preprocess `X_T` and `X_B` identically (for real data, fit any scaling on both together).

## Reproducing the experiments

Each phase report ends with a **Reproducibility** section giving the exact commands, which differ between phases. The common shape: a `scripts/<phase>_run.py` that runs one seed and setting (newer ones also take `--make-jobs` to write a cluster job list and `--merge` to combine the outputs), then `scripts/<phase>_report.py` for the tables and figures, and `scripts/<phase>_assemble.py` for the report.

**Where things ran.** The synthetic experiments (Phases 0–5b) ran on a laptop. MNIST-on-grass, the residual-graph and the single-cell experiments ran on the McGill Math Slurm cluster, 24 single-threaded runs in parallel (see `cluster/README.md`).

**MNIST-on-grass data.** The raw files are not committed:
- the 1274 ImageNet grass photos (synset n12102133), from the cPCA authors' folder (links in `reference/README.md`);
- `mnist.npz`, from the Keras URL.

Their SHA-256 checksums are in `data/MANIFEST.md`. Put them in `data/raw/`, then run `scripts/mnist_grass_manifest.py`, `scripts/mnist_grass_build.py` (digits 0/1) and `scripts/mnist_grass_0to9_build.py` (all ten digits). Every run checks the dataset hash before using it.

**Single-cell data.** `python data/scrna.py` downloads the four 10x Genomics matrices (Zheng et al., 2017), checks them against the pinned SHA-256, preprocesses them and writes `data/processed/scrna_aml027.npz`; `data/MANIFEST_scrna.md` records the checksums.

**Rebuilding the supervisor report.** The tables and figures in `docs/supervisor_report/` come from `scripts/supervisor_*.py` (one per section: `supervisor_mnist01.py`, `supervisor_0to9.py`, `supervisor_cpca2d.py`, `supervisor_opacity.py`, `supervisor_scrna.py`). The figure scripts need the saved embeddings and `data/processed/`, which are only on the cluster (gitignored). Then compile `main.tex` (e.g. `latexmk -pdf main.tex`), and rebuild the Overleaf zip with `scripts/build_overleaf_zip.sh`.

## The supervisor report and the repository

The report (`docs/supervisor_report/`) uses plain names. This table maps them to the phases, internal run labels, detailed reports and results folders here.

| name in the report | internal label | detailed report | results |
|---|---|---|---|
| additive benchmarks (orthogonal / overlapping / nonlinear), uniform control, spectrum reference | easy / medium / hard; runs (b), (d) | `REPORT.md` (Phase 4) | `results/phase4/` |
| cPCA → Neg-t-SNE, cPCA-2D on the additive benchmarks | (e2), (e1) | `REPORT_phase5prep.md` | `results/phase5prep/` |
| background negatives, ξ_B | (c); ξ_B | `REPORT.md` | `results/phase2/`, `results/phase4/` |
| MNIST-on-grass, raw graph; t-SNE / PCA → t-SNE / cPCA → t-SNE | (c), (a); T1 / T2 / T3 | `REPORT_mnist_grass.md` | `results/mnist_grass/` |
| BC-NE / BC-NE+BN; residual-graph grid | (r_a) / (r_c); Phase 1 | `REPORT_bsgraph.md` | `results/bsgraph/` |
| MNIST-on-grass with ten digits | (r_c), (r_a), (c), (a); T1–T3 | `REPORT_mnist_grass_0to9.md` | `results/mnist_grass_0to9/` |
| one run instead of two stages | r_a-single | `REPORT_single_stage.md` | `results/single_stage/` |
| cPCA → t-SNE with α chosen using labels | T3\* | `REPORT_mnist_grass_0to9_t3grid.md` | `results/mnist_grass_0to9_t3grid/` |
| cPCA-2D on MNIST-on-grass (scored afterwards) | — | — | `results/cpca2d_posthoc/` |
| fainter digits | — | `REPORT_mnist_grass_opacity.md` | `results/mnist_grass_opacity/` |
| single-cell RNA-seq | U2 (PCA-50 → UMAP) | `REPORT_scrna.md` | `results/scrna/` |

**Pre-registration commits.** Each was made before the results it governs.

| experiment | commit |
|---|---|
| additive benchmarks: protocol and decision rules | `dad1c09` |
| global metrics and thresholds, before any cPCA result | `23459ff` |
| MNIST-on-grass (raw graph): pre-registration; selection | `8f916ee`; `3dd613a` |
| residual graph: graph-quality gate; embeddings | `3f0fc27`; `42bd31c` |
| MNIST-on-grass, ten digits: pre-registration; selection | `a9329a6`; `9a3ec00` |
| one run vs two stages: tolerances | `d6f7be0` |
| tuned cPCA → t-SNE: pre-registration; selection | `2ddd9ca`; `dbd9de7` |
| fainter digits: pre-registration; selection | `91fdb42`; `0e957e2` |
| single-cell RNA-seq | `82ca18e` |

**Environment.**
- Python 3.12, PyTorch 2.14.1 (CPU), numpy 2.5.2, scipy 1.18.1 and scikit-learn 1.9.1.
- `contrastive-ne` v0.4.0 (upstream commit `d5f0b53`), vendored with an 11-line hook.
- openTSNE 1.0.4 for the t-SNE baselines, and umap-learn for the UMAP baseline.

**Compute.**
- **Synthetic experiments:** an Apple M3 laptop, 4 threads.
- **MNIST-on-grass and single-cell:** the McGill Mathematics Slurm cluster (AMD EPYC 9474F, CPU only), 1 thread per run, 24 runs in parallel.
- **Cross-platform check:** no comparison mixes the two platforms. Before use, the cluster was validated: two runs were bit-identical, and a synthetic benchmark rerun differed from the laptop by at most 0.027 in kNN accuracy (`results/mnist_grass/tables.md`).

## How the experiments are run

The project follows a few strict conventions. They make the results trustworthy, and they explain some of the repo's structure.

- **Pre-registration.** Each phase's runs, settings grid, comparisons and predictions are written to `results/<phase>/preregistration*.md` or `predictions.md`, and committed *before* the results they govern. Commit hashes are cited in each report.
- **Selection vs confirmation seeds.** Each seed generates a fresh dataset. Settings (e.g. how many background negatives) are chosen on seeds 0–2; verdicts use fresh seeds 3–5.
- **The verdict rule.** Runs are paired by seed. "X beats Y, consistent across 3 paired seeds" means the mean difference is positive **and** every per-seed difference is positive. Anything else is "not consistent". No p-values.
- **Generated tables only.** No results table is typed by hand. `scripts/*_report.py` writes them to `results/`, and `scripts/*_assemble.py` pastes them into the report.
- **Determinism.** Every run uses:
  - deterministic PyTorch algorithms;
  - a fixed thread count;
  - seeded generators;
  - exact kNN graphs (the package's approximate graph is unseeded, so it is never used).

  Reruns are checked to be bit-identical. Every results JSON records the software environment and git commit.
- **No mixed platforms.** Laptop and cluster results are each bit-reproducible, but they are not identical to each other. No comparison mixes them.
- **Stop and report.** If a check fails (a hash mismatch, a non-reproducible rerun, an invalid dataset), the run stops and the failure is reported. It is not tuned around.

## Glossary

| term | meaning |
|---|---|
| target / background | the dataset you want to visualize / the reference dataset that contains only nuisance variation |
| signal | target-specific structure (e.g. which digit); used only for evaluation, never by the method |
| Neg-t-SNE | negative-sampling neighbor embedding with a Cauchy kernel (Damrich et al., 2023) |
| background negatives, ξ_B | extra repulsion between target points whose nearest background points overlap |
| residual graph | the kNN graph built after removing each target point's local background mean and directions |
| BC-NE, BC-NE+BN | the method without and with background negatives (the reports' internal labels: `(r_a)`, `(r_c)`) |
| cPCA, α | contrastive PCA and its contrast parameter; the label-free α rule reproduces the `contrastive` package |
| local cPCA | k-means on the background, then cPCA inside each cluster |
| WC | within-cluster signal accuracy: kNN accuracy of the signal label, computed inside each background cluster |
| run labels in reports | `(a)` plain Neg-t-SNE · `(b)` uniform extra negatives (control) · `(c)` background negatives on the raw graph · `(d)` t-SNE-end spectrum reference · `(o)` same-cluster oracle negatives (control) · `(e2)`, `(e3)` cPCA → Neg-t-SNE / UMAP · `T1`–`T3` t-SNE, PCA → t-SNE, cPCA → t-SNE |
| easy / medium / hard | additive synthetic benchmarks: signal and background orthogonal / overlapping / background nonlinear |
| Designs J, K, L | later synthetic benchmarks: an interacting signal, cluster-specific signals, and signals placed where no global projection works (L-cyclic, L-between) |

## Third-party code and references

- `third_party/contrastive-ne/` is a vendored copy of [berenslab/contrastive-ne](https://github.com/berenslab/contrastive-ne) at v0.4.0 (`d5f0b53`), MIT-licensed (Damrich, Böhm, Hamprecht, Kobak, *From t-SNE to UMAP with contrastive learning*, ICLR 2023). It has one local change, an 11-line hook, documented in `third_party/contrastive-ne/UPSTREAM.md`.
- The `contrastive` package (cPCA reference, v1.2.0) is installed, not vendored, because it declares no license.
- Key papers:
  - Abid et al. 2018 (cPCA);
  - Damrich et al. 2023 (Neg-t-SNE and contrastive neighbor embeddings);
  - Böhm, Berens & Kobak 2022 (the attraction–repulsion spectrum).

  The full bibliography is in `docs/supervisor_report/refs.bib`.
