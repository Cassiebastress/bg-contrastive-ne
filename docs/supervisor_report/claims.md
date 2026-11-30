# Claims register for `main.tex`

This file lists every claim in the report with its type and source.

**Final restructure (2026-11-29).** The report now presents the final method first (residual graph + one Neg-t-SNE run) and the earlier background-negative form as its development. The claim-type labels were removed from the report itself; the types below are kept as the provenance record. Removed from the report but kept in the repository: the controls table, the pre-registered MNIST comparison table (its verdicts are one sentence in §6.1), Tables 8–10 (in `REPORT_bsgraph.md`, `REPORT.md`), the controls figure (merged into the combined MNIST figure, `scripts/supervisor_mnist01.py`), and the repository-map and reproducibility appendices (now in the README). Section numbers below refer to the earlier layout.

## Conventions

- **Types:**
  - `pub`: published (cited);
  - `der`: our derivation;
  - `pre`: pre-registered verdict;
  - `desc`: measured, no verdict;
  - `interp`: our explanation, not tested.
- **Sources:**
  - Generated result files (`results/...`) are primary.
  - Report sections (`REPORT*.md`) are given where a number exists only in report prose, or where the report states the verdict.
- **Scope:** the report is self-contained. The README section "The supervisor report and the repository" maps its names to the repository's phases, detailed reports and results directories (this was Appendix A).
- **Unresolved `\todo{}`:** none.

**Cut in the shortening pass** (still documented in their phase reports, but no longer in this report):
- the subspace-conflict benchmarks (cyclic, between-cluster), local cPCA, and finding vs cleaning;
- the interaction and cluster-specific-signal benchmarks, and the same-cluster oracle;
- the weak-signal stress sets;
- the global/local variance discussion;
- the additive-benchmark figure, background-accuracy clause and embedding-spread comparison;
- the α-selection check;
- the UMAP effective-loss citation (Damrich & Hamprecht 2021, removed from `refs.bib`).

## §1 Summary

| # | claim | type | source |
|---|---|---|---|
| S1 | BC-NE+BN beats raw-graph BN on MNIST-on-grass, 0.973 vs 0.931 | pre | `results/bsgraph/tables_phase2.md`, `comparisons.json` |
| S2 | the residual graph raises plain Neg-t-SNE by 0.10–0.13 | desc | `results/bsgraph/tables_phase2.md` (descriptive comparison: +0.133, +0.103, +0.104) |
| S3 | BC-NE+BN vs BC-NE differ by ≤ 0.002 per seed, with one exact tie; not consistent | pre | `results/bsgraph/comparisons.json` (+0.0014, 0.0000, +0.0020) |
| S4 | BC-NE+BN vs cPCA→t-SNE not consistent; ranges 0.972–0.974 vs 0.941–0.979 | pre / desc | `results/bsgraph/tables_phase2.md` |
| S5 | additive ⇒ C_T − C_B = C_S | der | §5.6 proof |
| S6 | cPCA followed by a neighbor embedding beats raw-graph BN on every additive benchmark run: synthetic (desc), MNIST (pre) | desc / pre | `results/phase5prep/cpca_summary.md`; `results/mnist_grass/tables.md` |
| S7 | ten digits: BC-NE+BN vs raw-graph BN 0.530 vs 0.226 | pre | `results/mnist_grass_0to9/tables.md`, `comparisons.json` |
| S8 | ten digits: BC-NE+BN vs BC-NE +0.016 on average, not treated as a real gain | pre (rule met) / interp | `results/mnist_grass_0to9/comparisons.json` (+0.004, +0.031, +0.014) |
| S9 | ten digits: label-free cPCA→t-SNE 0.433 < 0.530 (pre); label-tuned 0.689 (desc); label tuning not realistic (interp) | pre / desc / interp | `results/mnist_grass_0to9/tables.md`; `results/mnist_grass_0to9_t3grid/tables.md` |

## §2 Problem, data and evaluation

| # | claim | type | source |
|---|---|---|---|
| P1 | synthetic template (n, D, noise 0.1, simplex 30 / 6, ρ rule, validity thresholds 0.50 / 0.90 / 0.95) | (definition) | `data/synthetic.py`; REPORT.md "Data" and "Checks with thresholds" |
| P2 | additive constructions; ρ = 0.2, 0.2, 0.3 | (definition) | `data/synthetic.py`; `results/phase1/validity.csv` |
| P3 | MNIST recipe: 0/1 at 25%, 28×28, 1274 photos, disjoint pools, 5000 + 5000, 5 deviations | (definition) | `data/README_mnist_grass.md`; `results/mnist_grass/build.json` |
| P4 | protocol: pre-registration, selection seeds 0–2, confirmation seeds, verdict rule, bit-identical reruns, no flags | (method) / desc | `common/experiment.py`; flag columns in every `runs_*.csv` |
| P5 | spectrum reference Z̄ = 100n, c = 500/n | (fact) | NOTES.md §6 |

## §3 Background

| # | claim | type | source |
|---|---|---|---|
| B1 | t-SNE and UMAP as attraction plus repulsion; the spectrum | pub | Damrich et al. 2023; Böhm et al. 2022; van der Maaten & Hinton 2008; McInnes et al. 2018 |
| B2 | NCE optimum q = p for any full-support ξ | pub | Gutmann & Hyvärinen 2010; Damrich et al. 2023 Thm 1 (checked in arXiv v2) |
| B3 | negative sampling with uniform ξ learns (\|X\|/m) p | pub | Damrich et al. 2023 Cor. 2 and the text after it (checked); Mikolov et al. 2013; Levy & Goldberg 2014 |
| B4 | the package classifier is q/(q+c), default c = 1; c moves along the spectrum | pub | Damrich et al. 2023; NOTES.md §4, §6 |
| B5 | general-ξ optimum, eq. (2); with background negatives, eq. (3); recovers Cor. 2 | der | §3 derivation |
| B6 | assumptions, including the clamp [1e-4, 1] | der | NOTES.md §3–4 |
| B7 | UMAP = NEG with the 1/d² model; its repulsion diverges, Neg-t-SNE's is bounded | pub | Damrich et al. 2023 Lemma 3 and the text after it (checked) |

## §4 Method

| # | claim | type | source |
|---|---|---|---|
| M1 | residual definition; defaults k_loc = 30, r = 2 | (definition) | `method/residual_graph.py`; `results/bsgraph/preregistration_phase2.md` |
| M2 | invariant to sign flips | der | `tests/test_residual_graph.py` |
| M3 | package defaults | (fact) | NOTES.md defaults table |
| M4 | PCA init with PC1 at std 1 | pub | Kobak & Linderman 2021; Damrich et al. 2023 |
| M5 | Stage 1 250 / Stage 2 500 epochs, fresh annealing | (fact) | `common/embed.py` |
| M6 | built-in early exaggeration does nothing at NEG defaults | desc | NOTES.md §5, §10 |
| M7 | warm-up rationale (interp); unnecessary without BN (see D22); not compared with BN | interp / desc | Initial_Project_Plan.md §0/§4; `results/single_stage/results.json` |
| M8 | ξ_B construction | (definition) | `method/xi_b.py` |
| M9 | unit test: equal loss and gradient for one background and one uniform negative | desc | `tests/test_bg_term.py` |
| M10 | the BN term lowers the similarity of background-overlapping pairs | der | eq. (3) |
| M11 | "target similarity divided by background similarity" | interp | REPORT.md "Why the islands split" |
| M12 | 11-line hook; exact graphs; own sampler generator; bit-identical when off | desc | NOTES.md §1, §8, Phase 3 |
| M13 | cost: searches O(n(n+n_B)D) exact; residual SVDs O(n k_loc² D); epochs O(nk(m+m_B)); ξ_B overlaps linear without hubs; same class as Neg-t-SNE / UMAP / t-SNE | der | `method/residual_graph.py`, `method/xi_b.py`, `common/knn.py` |
| M14 | times per run: BC-NE 62–79 s, plain Neg-t-SNE 68–75 s, BC-NE+BN 139–151 s, t-SNE 34–41 s | desc | `generated/tab_mnist09.tex` (from `results/mnist_grass_0to9/runs_confirmation.csv`, job 6087) |

## §5 Design decisions

| # | claim | type | source |
|---|---|---|---|
| D1 | NEG leaves ξ out of the classifier; NCE optimum p for any ξ; t-SNE has no noise distribution | der / pub | eq. (2); B2 |
| D2 | UMAP's repulsion diverges at short range | pub | B7 |
| D3 | background negatives act on pairs that start close | interp | — |
| D4 | Neg-t-SNE below t-SNE on MNIST without the term: 0.858 vs 0.884 / 0.891 | desc | `results/mnist_grass/tables.md` |
| D5 | under NCE the noise cancels at the optimum | pub | B2 |
| D6 | beats the best uniform control: +0.51 / +0.18 / +0.44; beats the spectrum reference | pre | `results/phase4/tables.md` |
| D7 | about 5 in 6 uniform negatives land in another cluster | desc | 6 equal clusters (construction) |
| D8 | ξ_B: same cluster 100%; same-signal excess ≤ +0.064 | desc | `results/phase2/xi_b_diagnostics.csv`; `results/phase4/summary_*_confirmation.json` |
| D9 | MNIST: same-digit excess +0.055 to +0.074; grass distance 3.8–4.0 vs 7.9–8.1 | desc | `results/mnist_grass/prechecks.md` |
| D10 | 0 of about 925,000 kNN edges join background clusters | desc | `results/phase4/data_geometry.md` |
| D11 | MNIST raw graph: 44% grass neighbors | desc | `results/bsgraph/phase1.md` (0.439) |
| D12 | counterexample: 0.931 > the raw graph's 0.901 | desc | `results/mnist_grass/tables.md`; `results/bsgraph/phase1.md` |
| D13 | the residual graph beats raw-graph BN | pre | `results/bsgraph/comparisons.json` |
| D14 | population identity, proof, any map, α > 1 | der | §5.6; REPORT_phase5prep.md |
| D15 | cPCA-10 graph vs residual graph (selection and confirmation numbers) | desc | `results/bsgraph/phase1.md` |
| D16 | the local graph's case rests on non-additive backgrounds | interp | — |
| D17 | gate +0.025 to +0.029 | pre | `results/bsgraph/phase1.md` |
| D18 | 15 variants 0.954–0.964 (per seed 0.951–0.965), above raw 0.904 and PCA-50 0.935; even r = 0 | desc | `results/bsgraph/phase1.md` |
| D19 | label-free default supported | interp | — |
| D20 | BN redundant with the residual graph; m_B = 1; 0.973 → 0.968 | pre / desc | `results/bsgraph/tables_phase2.md` |
| D21 | same information, two uses | interp | REPORT_bsgraph.md Interpretation |
| D22 | one 750-epoch run within tolerance on every seed of 0/1 and 0–9; mean Δ −0.0001 / −0.0016; tolerances 0.005 / 0.0092; some layouts rearranged | desc | `results/single_stage/criterion.md` (committed `d6f7be0`), `results.json`, `tables.md` |
| D23 | ten digits: BC-NE+BN ahead of BC-NE by +0.004 to +0.031 (mean +0.016), not treated as a real gain | pre (rule met) / interp | `results/mnist_grass_0to9/comparisons.json` |
| D24 | controls table: cPCA-2D (the 2-D cPCA projection used directly as the embedding) | (definition) | `baselines/cpca.py` (`project(f, alpha, 2)`) |

## §6 Results

| # | claim | type | source |
|---|---|---|---|
| R1 | Table 2 values; BN beats every control | pre | `results/phase4/headline.md`, `tables.md` |
| R2 | cPCA→Neg-t-SNE 0.980–0.989; +0.10 / +0.40 / +0.11; neighbor fraction 0.805–0.820 vs 0.000–0.001 | desc | `results/phase5prep/cpca_summary.md` |
| R3 | MNIST pre-checks 0.90 / 0.93 / 1.00; grass recall 0.44 | desc | `results/mnist_grass/prechecks.md`; `results/bsgraph/phase1.md` |
| R4 | Tables 3–4 values and verdicts | pre / desc | `results/bsgraph/tables_phase2.md`; `results/mnist_grass/tables.md` |
| R5 | grass recall 0.022 → 0.003 | desc | `results/bsgraph/tables_phase2.md` |
| R7 | ten-digit setup: 500 per digit, m_B = 5 / 20, pre-registered | (definition) | `results/mnist_grass_0to9/preregistration.md` (`a9329a6`), `selection.json` |
| R8 | BC-NE+BN beats t-SNE, PCA-50→t-SNE and raw-graph BN on every seed; both raw-graph runs below t-SNE | pre / desc | `results/mnist_grass_0to9/comparisons.json`, `tables.md` |
| R9 | BC-NE+BN and BC-NE beat label-free cPCA→t-SNE (0.530, 0.514 vs 0.433); label-tuned 0.689 | pre / desc | `results/mnist_grass_0to9/comparisons.json`; `results/mnist_grass_0to9_t3grid/tables.md` |
| R10 | grass recall 0.003–0.004 vs 0.14 | desc | `results/mnist_grass_0to9/tables.md` |
| R11 | ARI 0.244 / 0.225 / 0.117 / 0.074 (cPCA-2D) / ≤ 0.031; 0/1 post hoc 0.87 / 0.80 / 0.79 (cPCA-2D) | desc | `results/mnist_grass_0to9/tables.md` ("Beside the 0/1 runs"), `ari_01_posthoc.csv`; `results/cpca2d_posthoc/tables.md` |
| R12 | clean-digit classifier 0.91 | desc | REPORT_mnist_grass_0to9.md Summary 6 |
| R13 | Table 5 and Fig. 2 | desc | `scripts/supervisor_0to9.py` → `generated/tab_mnist09.tex`, `figures/mnist09_seed3.png` |
| R14 | ten digits: reruns bit-identical, checksums matched, no flags | desc | `results/mnist_grass_0to9/recheck_*.json`, `runs_confirmation.csv` |
| R15 | synthetic: cPCA-2D 0.81–0.87; above raw-graph BN on overlapping, level on nonlinear, below on orthogonal; Table 2 now generated | desc | `results/phase5prep/cpca_summary.md` ((e1)); `scripts/supervisor_cpca2d.py` → `generated/tab_additive.tex` (reproduces the 15 earlier typed cells exactly) |
| R16 | 0/1: cPCA-2D 0.949 [0.939, 0.967] vs cPCA→t-SNE 0.955, grass recall 0.003; Table 3 row; combined Fig. 1 (`figures/mnist01_seed3.png`) | desc (post hoc) | `results/cpca2d_posthoc/tables.md` (job 6281; every α and projection recomputed bit for bit); `scripts/supervisor_cpca2d.py` → `generated/row_mnist_cpca2d.tex`, `figures/mnist_residual_seed3.png` |
| R17 | ten digits: cPCA-2D 0.269, above t-SNE 0.253, below cPCA→t-SNE 0.433 and BC-NE 0.514; Table 5 row; Fig. 2 panel | desc (post hoc) | `results/cpca2d_posthoc/tables.md`; `scripts/supervisor_0to9.py` → `generated/tab_mnist09.tex`, `figures/mnist09_seed3.png` |
| R18 | fainter digits, w = 0.10: BC-NE 0.835 vs t-SNE 0.598, ahead on every seed by 0.22–0.26; ARI 0.442 (0.40–0.47) vs 0.001 | desc | `results/mnist_grass_opacity/tables.md`, `runs_{selection,confirmation}.csv` |
| R19 | by eye (author, seed 3): BC-NE separates down to w = 0.08, t-SNE down to 0.20; neither at 0.06; all near chance at w ≤ 0.05 | desc | `results/mnist_grass_opacity/visual_judgment.md` (`14594f4`), `tables.md` |
| R20 | t-SNE ARI near 0 at every w, even 0.25 | desc | `results/mnist_grass_opacity/tables.md` (ARI table) |
| R21 | cPCA→t-SNE matches BC-NE at w ≥ 0.15, 0.748 / ARI 0.269 at w = 0.10 (below BC-NE's ARI on every seed); cPCA-2D close at every w (0.751 at 0.10) | desc | `results/mnist_grass_opacity/tables.md`, `runs_*.csv` |
| R22 | grass recall ≤ 0.012 (BC-NE) vs 0.13–0.19 (t-SNE); Table 6 and Fig. 3 | desc | `results/mnist_grass_opacity/runs_*.csv`; `scripts/supervisor_opacity.py` → `generated/tab_opacity.tex`, `figures/opacity_seed3.png` |
| R23 | single-cell setup: AML027 pre 3933 / post 3965 vs healthy donor 1985; signal groups = the two samples; 500 genes; ten seeds | (definition) | `results/scrna/preregistration.md` (`82ca18e`), `prechecks.md`, `data/MANIFEST_scrna.md` |
| R24 | BC-NE beats every baseline on every seed except t-SNE (not consistent); gaps ≤ 0.02 apart from cPCA-2D; high-D accuracy 0.951 | pre / desc | `results/scrna/tables.md` (pre-registered comparisons), `prechecks.md` |
| R25 | BC-NE alone lays the samples out in two halves (highest ARI); plain Neg-t-SNE does not | desc | `results/scrna/tables.md`, `embeddings_seed0_label.png` |
| R26 | label-free α = 307 on every seed; label-chosen α gives cPCA→t-SNE 0.955 vs BC-NE 0.944 | desc | `results/scrna/prechecks.md`, `tables.md` (α chosen using labels) |
| R27 | caveats: separate sequencing runs at different depths; one patient, one donor; Fig. 4 | interp / desc | `results/scrna/prechecks.md` (median log10 counts); `scripts/supervisor_scrna.py` → `figures/scrna_seed0.png` |

## §7–8 Gaps and next steps

All items are `desc` (not yet run) or `interp`.

## Appendices

| claim | type | source |
|---|---|---|
| pre-registration commits | — | `git log --diff-filter=A` on each pre-registration file; `3dd613a` from REPORT_mnist_grass.md |
| Mac vs cluster ≤ 0.027, no mixed comparisons | desc | `results/mnist_grass/tables.md` (cluster validation table) |
| environment versions | — | REPORT.md Reproducibility; results JSON `environment` blocks |
| Tables 8–10 | — | `results/bsgraph/phase1.md`; `results/bsgraph/tables_phase2.md` and `results/mnist_grass/tables.md` (appendices); `results/phase4/tables.md` |

## Citations

Each entry was checked against an authoritative record.

| key | checked against |
|---|---|
| abid2018cpca | Crossref, DOI 10.1038/s41467-018-04608-8 |
| vandermaaten2008tsne | jmlr.org/papers/v9/vandermaaten08a |
| mcinnes2018umap | arXiv API, 1802.03426 |
| damrich2023tsne | arXiv API, 2206.01816 (journal_ref ICLR 2023); theorem numbering from the v2 PDF |
| bohm2022spectrum | arXiv API, 2007.08902 (journal_ref JMLR 23(95):1–32) |
| kobak2021init | Crossref, DOI 10.1038/s41587-020-00809-z |
| gutmann2010nce | proceedings.mlr.press/v9/gutmann10a |
| mikolov2013word2vec | arXiv API, 1310.4546; NeurIPS 26, pp. 3111–3119 |
| levy2014neural | NeurIPS metadata JSON, pp. 2177–2185 |
| policar2024opentsne | Crossref, DOI 10.18637/jss.v109.i03 |
| weinberger2023contrastivevi | Crossref, DOI 10.1038/s41592-023-01955-3 |
| deng2009imagenet | Crossref, DOI 10.1109/CVPR.2009.5206848 |
| lecun1998mnist | Crossref, DOI 10.1109/5.726791 |
| zheng2017massively | Crossref, DOI 10.1038/ncomms14049 (33 authors; first four listed) |
