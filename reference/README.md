# Reference: the cPCA authors' MNIST-on-grass recipe

`data/mnist_grass.py` reimplements, deterministically, the MNIST-on-grass example of the contrastive PCA paper (Abid et al., 2018). The deviations from the authors' recipe are listed in `data/README_mnist_grass.md`.

The authors' code is not redistributed here. It is available from them:

- **Colab notebook** (the version this repository followed): https://colab.research.google.com/drive/1w3Y9jMhPXVQDIPSIu9OGAKqaxMAK32ZP
- **GitHub notebook**, `experiments/MNIST Corrupted by Natural Background (Figures 1, 5).ipynb` in [abidlabs/contrastive](https://github.com/abidlabs/contrastive/tree/f0d3c330009cfdc76675f95859e70dc96adc3689/experiments) (commit `f0d3c33`)

**Grass images.** The notebooks use ImageNet photos of the synset "grass" (n12102133). The authors' GitHub notebook links its copy as a [OneDrive folder](https://1drv.ms/f/s!AgLi37o1j88ahrJTLeycjuEoHpVhQw); the copy used here was a Google Drive export of the authors' folder (1274 images). `data/MANIFEST.md` lists the SHA-256 of every image, so any copy can be checked before use.

An exported copy of the Colab notebook was kept in this folder until 2026-11-29 and is still in the repository's history.
