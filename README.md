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
| ![Rain background](assets/norain.gif) | ![Haze background](assets/no_haze_1.gif) | ![Snow background](assets/no_snow.gif) |

*Top row: degraded frames. Bottom row: corresponding clean background sequences.*

## Setup

1. Create and activate the conda environment:
   ```
   conda env create -f environment.yml
   conda activate video_restoration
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


## Note

This work is under review. The dataset and pretrained checkpoint provided here are shared to support reproducibility.
