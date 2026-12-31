# Trusted GSD of generative super-resolution

**How fine is a generated image, really?** A diffusion model turns a 1.2 m image into a sharp 0.3 m image. This repository measures down to which ground sampling distance (GSD) its content can be trusted, **without any high-resolution image**.

![Principle](docs/fig1_concept.png)

## Idea

1. Super-resolve the same LR image twice with two seeds: *seed twins*.
2. Correlate the twins ring by ring in the frequency domain: `R(f)`.
3. **Theorem.** For any generator, the correlation with the unknown truth cannot exceed `sqrt(R)`. Detail that changes with the seed carries no information on the scene.
4. **Empirical law.** The correlation with the truth follows `R^kappa`. One exponent per generator; 1 means calibrated, above 1 overconfident. Calibrate it once on images with HR and reuse it, or fit it at reduced resolution on LR images only.
5. **Trusted GSD** = the GSD at which `R^kappa` drops below 0.5, per image or per pixel.

Proofs: [docs/theory.md](docs/theory.md).

## Results

x4, 105 scenes of UCMerced and of RSSCN7, 60 of AID. Seeds 1 and 2 are the twins; the truth is measured on seed 3. `rho` is the Spearman correlation with the GSD measured on HR images, `error` the mean absolute percentage error.

| | ResShift-B, UCMerced | ResShift-B, RSSCN7 | ResShift-R, UCMerced | StableSR, AID | StableSR, UCMerced |
|---|---:|---:|---:|---:|---:|
| kappa, fitted with HR | 2.18 [2.06, 2.30] | 2.30 [2.19, 2.41] | 1.73 [1.67, 1.81] | 3.07 [2.83, 3.34] | 2.94 [2.71, 3.20] |
| kappa, fitted on LR only | 2.55 | 2.60 | 2.08 | 3.37 | 5.24 |
| **Trusted GSD, kappa from the other data set: rho / error** | **0.96 / 8.0 %** | **0.92 / 6.0 %** | - | **0.83 / 6.2 %** | **0.64 / 7.5 %** |
| Trusted GSD, kappa from LR only: rho / error | 0.96 / 11.7 % | 0.92 / 9.1 % | 0.92 / 8.7 % | 0.83 / 7.8 % | 0.59 / 12.5 % |
| Median GSD of the other data set: error | 25.4 % | 12.9 % | - | 6.8 % | 12.6 % |
| Unreliable blocks, AUC of twins / of seed std. deviation | 0.96 / 0.54 | 0.96 / 0.52 | 0.94 / 0.58 | 0.95 / 0.52 | 0.95 / 0.51 |

StableSR-Turbo at three scale factors (`kappa` from the other data set; "median" gives every image the median measured GSD of its own set, and needs HR):

| | kappa, fitted with HR | rho | error | error of the median |
|---|---:|---:|---:|---:|
| x2, AID | 2.52 [2.32, 2.76] | 0.81 | 7.4 % | 4.4 % |
| x2, UCMerced | 2.82 [2.62, 3.04] | 0.72 | 8.2 % | 10.2 % |
| x3, AID | 2.97 [2.72, 3.27] | 0.84 | 5.0 % | 4.9 % |
| x3, UCMerced | 2.51 [2.36, 2.67] | 0.84 | 8.1 % | 11.9 % |
| x4, AID | 3.07 [2.83, 3.34] | 0.83 | 6.2 % | 6.3 % |
| x4, UCMerced | 2.94 [2.71, 3.20] | 0.64 | 7.5 % | 11.1 % |

`kappa` is not a strict constant of the generator (the two intervals at x3 are disjoint), but it varies little enough to be reused. The x2 and x3 runs are in `results/notebooks_stablesr/`.

`python -m experiments.paper_figures --results results --out paper` rebuilds figures 2 and 4 and Table I from `results/`.

![Maps](docs/fig3_maps.png)

Last row: the product looks sharp, but the pattern of the field is invented. The trusted GSD shows it; the seed standard deviation does not.

Next to a strong regression network (SwinIR), generated detail adds only 0.03 dB of PSNR, as the theory predicts. This repository measures trust; it does not claim a PSNR record.

## Use it on your own products

```bash
pip install -r requirements.txt
python -m twingsd.cli --product sr_seed1.tif --twin sr_seed2.tif --lr lr.tif --scale 4 --gsd 0.3 --kappa 2.5 --map trusted_gsd.tif
```

The map is a float32 GeoTIFF in metres and keeps the georeference when `rasterio` is installed. `kappa` belongs to the generator: fit it with the reduced-resolution protocol before using another model or sensor.

```python
from twingsd import Degradation, frc, fit_kappa, product_gsd
from twingsd.twin import luma

H = Degradation(4)                                   # bicubic; Degradation(4, mtf=0.3) for a Gaussian PSF
g1, g2 = H.project(sr1, y), H.project(sr2, y)        # float arrays (3, H, W) in [0, 255]
print(product_gsd(luma(g1), luma(g2), pixel_size=0.3, kappa=2.5))
```

## Google Colab notebooks

Each notebook runs on its own: it contains the code it needs, downloads images and weights, and stores its results in `MyDrive/Seed-Twin-GSD`. Nothing to clone. Open it with *File > Upload notebook*. Text in French.

| Notebook | Content | GPU |
|---|---|---|
| `1_Generation_ResShift_SwinIR` | four seeds per image, full and reduced resolution, plus SwinIR | yes |
| `2_Evaluation_GSD_de_confiance` | bound, kappa, trusted GSD, local AUC, fusion | no |
| `3_Figures_et_tableaux` | the four figures and two LaTeX tables of the paper | no |
| `4_Demo_vos_images` | trusted GSD and map of your own images; works at once with a built-in example | no |
| `5_StableSR_Turbo_AID_UCMerced` | StableSR-Turbo on AID and UCMerced: mosaic calibration and transfer of kappa  | yes, 12 GB |

Run 1, 2, 3 in this order. Notebooks 2 to 5 are stored with their outputs. In notebook 1, `N = 4` is a trial and `N = 105` reproduces the paper.

The notebooks are generated from the Python files by `python experiments/make_notebooks.py`. Change a script, run this command, and every notebook is up to date.

## Layout

```text
notebooks/      the five Colab notebooks
twingsd/        operators, twin statistics, kappa, local maps, fusion, command line
experiments/    generators, evaluation, statistics, tables, figures, run_all.sh, make_notebooks.py
data/           lists of the 105 + 105 test images, demo images
results/        per-image statistics (.npz), summary.json, fusion tables
tests/          theory on synthetic fields and an end-to-end run
docs/           theory, reproducibility
```

## Reproduce without Colab

```bash
pip install -r requirements.txt -r requirements-generators.txt
export UCM=/data/UCMerced_LandUse/Images RSS=/data/RSSCN7 EXT=/data/external W=/data/weights
bash experiments/run_all.sh
python -m unittest discover -s tests
```

`EXT` holds clones of [ResShift](https://github.com/zsyOAOA/ResShift) and [SwinIR](https://github.com/JingyunLiang/SwinIR), `W` their released weights. Details and checksums: [docs/reproducibility.md](docs/reproducibility.md).

## Limits

- `H` must be known; an error in `H` breaks the projection, not the bound.
- The power law is empirical. It was observed on ResShift (x4) and StableSR-Turbo (x2, x3, x4), on RGB images; check it before using it elsewhere.
- Twins cannot see what the generator invents identically for every seed. That part is only covered by `kappa`.
- `kappa` fitted on LR only is a fallback. StableSR enlarges every input to at least 512 pixels: with reduced images fed one by one, kappa was 16.9 instead of 3.07 on AID. `experiments/mosaic.py` brings it to 3.37 on AID, but it stays too large on UCMerced (5.24), whose reduced images have 16x16 pixels.
- Scenes are ranked less well for StableSR (0.64 to 0.83) than for ResShift (0.92 to 0.96), and on AID the error is not significantly below that of a constant.
- `kappa` fitted at reduced resolution is slightly too large here, so the trusted GSD errs on the cautious side.

## Licence and citation

No licence has been chosen yet: the authors must add one before others can reuse the code. ResShift, SwinIR, UCMerced and RSSCN7 keep their own terms. See [CITATION.cff](CITATION.cff).
