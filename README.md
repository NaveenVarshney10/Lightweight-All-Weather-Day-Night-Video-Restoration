# Lightweight All-Weather Day-Night Video Restoration

Official implementation of **"All-Weather Day–Night Video Restoration: A New Dataset and a Unified Framework."**

Real-world adverse weather — rain, haze, and snow — degrades video quality significantly, and existing restoration methods focus almost entirely on day-time scenes. This repo introduces a unified restoration model along with **AleanV**, the first all-weather night-time video dataset.

## Model

We propose a **Unified All-Weather Day-Night Video Restoration** model capable of restoring videos degraded by rain, haze, and snow, in both day and night conditions.

- **Significant Bit Masking (SBM)** — a parameter-free mechanism that gates attention output to suppress low-luminance, noise-dominated responses while preserving structural detail.
- **Temporal Transformer Block (TTB)** — a lightweight channel-attention mechanism applied to tensor-rearranged temporal tokens, avoiding the cost of optical flow, deformable alignment, or full spatio-temporal attention.

Our model achieves state-of-the-art restoration quality on both day and night conditions using only **1.14M parameters** and **158 GFLOPs** — 2.26x fewer parameters and 1.92x fewer GFLOPs than the best-performing alternative temporal module — making it suitable for real-time and edge deployment.

## Dataset

**AleanV** is the first all-weather night-time video dataset (90 videos, 8.6K frames) with synthetic rain, haze, and snow degradations under realistic night-time illumination.

The `DATASET/` folder contains sample test clips for evaluation, including our proposed night-time subsets (Night Rain, Night Haze, Night Snow) alongside existing benchmarks (REVIDE, RainMotion, KITTI-Snow, RVSD, VRDS).

> **Note:** Only sample clips from the proposed night-time dataset (AleanV) are included here for demonstration and quick testing. The complete dataset will be made publicly available upon paper acceptance.

| Scenes | Train Videos | Train Frames | Test Videos | Test Frames | Total Videos | Total Frames |
|---|---|---|---|---|---|---|
| Night Haze | 20 | 1931 | 10 | 946 | 30 | 2877 |
| Night Rain | 20 | 1801 | 10 | 985 | 30 | 2786 |
| Night Snow | 20 | 1991 | 10 | 954 | 30 | 2945 |
| **Total** | **60** | **5723** | **30** | **2885** | **90** | **8608** |

## Sample Visualizations

The GIFs below demonstrate the temporal consistency of the synthetically rendered degradations in the proposed dataset — degradation patterns (rain streaks, snow particles, haze density) remain coherent across frames rather than flickering independently frame-to-frame.

| Rain | Haze | Snow |
|:---:|:---:|:---:|
| ![Rain degraded](assets/rain.gif) | ![Haze degraded](assets/haze_1.gif) | ![Snow degraded](assets/snow.gif) |
| ![Rain background](assets/no_rain.gif) | ![Haze background](assets/no_haze_1.gif) | ![Snow background](assets/no_snow.gif) |

*Top row: degraded frames. Bottom row: corresponding clean background sequences.*

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Build the package:
   ```
   python setup.py develop --no_cuda_ext
   ```

## Testing

Run inference using the pretrained checkpoint (included in `Checkpoint/`):
```
python basicsr/test.py -opt All_Weather/Options/All_Weather_Test_Video_Restormer.yml --launcher none
```

Sample visual results for **rain, haze, and snow**, across both **day** and **night** conditions, will be saved to:
```
results/Test_Restormer_Clips/visualization
```

## Checkpoint

The pretrained model checkpoint is provided in `Checkpoint/`.

## Results

### Quantitative comparison (PSNR / SSIM, higher is better)

| Method | Type | Venue | RainMotion | REVIDE | KITTI-Snow | Night Rain | Night Haze | Night Snow | Average |
|---|---|---|---|---|---|---|---|---|---|
| Histoformer | Image | ECCV'24 | 23.80 / 0.8655 | 24.29 / 0.8988 | 28.37 / 0.9281 | 27.84 / 0.9435 | 27.97 / 0.9570 | 27.78 / 0.9174 | 26.67 / 0.9183 |
| T3 DiffWeather | Image | ECCV'24 | 24.24 / 0.8642 | 24.54 / 0.8912 | 27.72 / 0.9245 | 27.46 / 0.9332 | 29.42 / 0.9652 | 26.95 / 0.9149 | 26.72 / 0.9155 |
| MPMF-Net | Image | AAAI'25 | 24.50 / 0.8829 | 24.97 / 0.9043 | 28.70 / 0.9212 | 28.36 / 0.9441 | 30.05 / 0.9697 | 29.62 / 0.9484 | 27.70 / 0.9284 |
| AWRaCLe | Image | AAAI'25 | 25.13 / 0.8877 | 23.17 / 0.8551 | 28.92 / 0.9257 | 27.88 / 0.8939 | 28.29 / 0.9271 | 28.69 / 0.9129 | 27.01 / 0.9004 |
| MODEM | Image | NIPS'25 | 26.43 / 0.8784 | 23.69 / 0.8556 | 28.99 / 0.9254 | 29.59 / 0.9601 | 26.77 / 0.9543 | 28.07 / 0.9479 | 27.26 / 0.9203 |
| ClearNight | Image | AAAI'25 | 25.40 / 0.8879 | 23.08 / 0.8764 | 28.30 / 0.9317 | 28.35 / 0.9161 | 30.13 / 0.9548 | 28.99 / 0.9201 | 27.37 / 0.9145 |
| HOGformer | Image | AAAI'26 | 22.90 / 0.8692 | 24.79 / 0.9059 | 28.20 / 0.9293 | 30.76 / 0.9603 | 28.05 / 0.9628 | 29.15 / 0.9374 | 27.30 / 0.9274 |
| VIWS-Net | Video | ICCV'23 | 25.87 / 0.8700 | 24.31 / 0.8567 | 28.54 / 0.8961 | 26.36 / 0.9059 | 26.27 / 0.8634 | 27.42 / 0.8784 | 26.46 / 0.8784 |
| Shift-Net | Video | CVPR'23 | 26.61 / 0.9171 | 21.57 / 0.8347 | 29.22 / 0.9317 | 28.12 / 0.9016 | 23.50 / 0.8616 | 28.97 / 0.9480 | 26.33 / 0.8991 |
| AverNet | Video | NIPS'24 | 26.27 / 0.8516 | 22.13 / 0.8390 | 27.01 / 0.8885 | 28.16 / 0.8985 | 26.54 / 0.9243 | 26.86 / 0.8877 | 26.16 / 0.8816 |
| **Ours** | **Video** | **–** | **27.01 / 0.8899** | 23.96 / 0.8602 | **29.99 / 0.9346** | **31.59 / 0.9689** | 28.69 / 0.9652 | **30.12 / 0.9606** | **28.56 / 0.9299** |

### Generalization to unseen weather datasets

| Method | VRDS (PSNR / SSIM) | RVSD (PSNR / SSIM) |
|---|---|---|
| Histoformer | 20.01 / 0.6399 | 22.08 / 0.8203 |
| MPMF-Net | 21.54 / 0.6500 | 22.17 / 0.7949 |
| ViWS-Net | 21.60 / 0.6975 | 22.32 / 0.8142 |
| Shift-Net | 21.54 / 0.7077 | 22.28 / 0.8026 |
| **Ours** | **22.27 / 0.7189** | **22.73 / 0.8226** |

### Computational efficiency

| Method | Params (M) down | GFLOPs down |
|---|---|---|
| Histoformer | 16.61 | 915.90 |
| MPMF-Net | 3.23 | 334.90 |
| ViWS-Net | 57.82 | 165.20 |
| AverNet | 41.34 | 736.70 |
| **Ours** | **1.14** | **158.00** |

## Citation

If you find this work useful, please consider citing our paper (BibTeX to be updated upon acceptance).

## Note

This work is under review. The dataset and pretrained checkpoint provided here are shared to support reproducibility.
