# Reproducibility

**What was run.** ResShift x4, released checkpoints `resshift_bicsrx4_s4.pth` (B) and `resshift_realsrx4_s4_v3.pth` (R), four steps,
no fine-tuning, K = 4 seeds, bfloat16 autocast on CPU; SwinIR classical x4 (`001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth`).
SHA-256 of the files used:

| File | SHA-256 |
|---|---|
| resshift_bicsrx4_s4.pth | b160efec2440b6ee858230cae5587eb1987e1dc17181e7caf6d2067fc8f656bd |
| resshift_realsrx4_s4_v3.pth | 878da888bbbe10b8b0d4ff179c2de3059fd8a4cf2c705942a77a7f3b23ea1efd |
| autoencoder_vq_f4.pth | e967eaa2c380152811c53e312990d6967a8a957c4f7590f19490ec72110b2889 |
| 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth | 4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215 |

**Images.** `data/ucmerced_x4.txt` and `data/rsscn7_x4.txt` list the 105 + 105 images, drawn at random (seed 0) with equal numbers per
class. UCMerced images that are not exactly 256x256 were not eligible. RSSCN7 images (400x400 JPEG) are centre-cropped to 256x256.
The images are not redistributed here. UCMerced was read from a public GitHub mirror (2,100 images, 21 classes of 100), because the original
server was not reachable from the machine used; RSSCN7 comes from its official repository.

**Protocol.** Seeds 1 and 2 are the twins, seed 3 measures the correlation with HR, all four seeds enter the fusion. Rings above the
LR Nyquist frequency are used for the fits. `kappa_wald` uses the LR images only: the LR image plays the truth and `Q(H LR)` the input;
four 16x16 inputs, mirrored by 8 pixels, share one 64x64 canvas. At that scale, all pairs and all seeds are averaged.

**Rerun.** `experiments/run_all.sh` goes from the images to `results/`. One image (four seeds) takes about 17 s on two CPU cores with AMX.
Another device or precision changes the random draws, hence the last digits.

**StableSR-Turbo.** Run by the authors on a Colab T4 (AID x4, 60 images, three seeds), with the first version of the reduced-resolution
protocol. `experiments/mosaic.py` replaces it: four reduced images, mirrored at their borders, share a canvas of the size of a real LR
image (one image per canvas at x2), so that StableSR applies the same magnification in calibration and in use.

**Runs.** The numbers of the paper come from the run of the authors on a Colab T4. A first ResShift run on CPU (bfloat16) gave kappa within
0.07 and an error with transferred kappa within 1.1 points.

**Not done here.** ResShift at x2 and x3, real sensor pairs and LPIPS.
