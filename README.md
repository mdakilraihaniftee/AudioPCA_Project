# Audio dimensionality reduction, reconstruction and classification

A Python Quantitative Foundations project inspired by Project 4 (eigenfaces), with audio replacing images. The core algorithms follow C1–C4: change of basis, SVD, mean-centered PCA, least-squares regression on indicator responses, and Gaussian LDA with shared covariance. No deep learning or GPU is required.

The results below use 360 synthetic spoken-digit recordings from eSpeak. See the [Free Spoken Digit Dataset instructions](#real-dataset-free-spoken-digit-dataset) to run the experiments on human recordings.

## Results at a glance

- **Reconstruction:** At 200 retained dimensions, STFT PCA reduced held-out waveform error to **16.8%**, compared with **35.0%** for waveform PCA.
- **Waveform baselines:** Waveform PCA had the lowest test error at every shared dimension. DCT came within **one percentage point** at 200 dimensions.
- **Digit recognition:** With nine features and the same 1-NN classifier, LDA and DCT each classified **60 of 60** test clips correctly. PCA classified **59 of 60** correctly.

[PDF report](Audio_PCA_Final_Report.pdf) · [Word report](Audio_PCA_Report_Word.docx) · [HTML listening report](results/demo/report.html) · [Run the project](#quick-start)

## Experimental results

### Dataset and evaluation

The demo has six eSpeak voice configurations, each with six recordings per digit (0–9). The speaker-disjoint split uses seed 42. We fit the learned transforms with training data, use the validation voice to choose operating points, and report performance on the held-out test voice.

| Split | Voice configurations | Clips |
| --- | --- | ---: |
| Training | `synth0`, `synth1`, `synth4`, `synth5` | 240 |
| Validation | `synth3` | 60 |
| Test | `synth2` | 60 |

The test accuracies describe one synthetic voice with 60 clips. Reconstruction error and SNR measure waveform fidelity. [Split manifest](results/demo/split_manifest.csv) · [Experiment metrics](results/demo/metrics.json)

### PCA variance and reconstruction

Waveform PCA uses 400 time samples per frame. STFT PCA uses 402 real and imaginary values per frame. Here `k` is the number of retained dimensions.

| Representation | Training frames | Input dimensions | Variance in first 10 PCs | `k` for 90% variance | `k` for 95% variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Waveform | 4,784 | 400 | 20.3% | 164 | 235 |
| Complex STFT | 5,264 | 402 | 34.0% | 106 | 152 |

| Waveform PCA variance | STFT PCA variance |
| --- | --- |
| ![Waveform PCA scree plot and cumulative explained variance](results/demo/waveform_variance.png) | ![STFT PCA scree plot and cumulative explained variance](results/demo/stft_variance.png) |

The table shows selected held-out reconstruction points. Relative L2 error and RMSE are lower-is-better. The storage ratio compares original sample count with coefficients plus one shared basis and mean. Values above 1× indicate fewer stored scalars under this model. [Storage assumptions](#storage-accounting)

| Representation | `k` | Training variance | Test L2 error ↓ | Test RMSE ↓ | Test SNR ↑ | Storage ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Waveform | 20 | 34.0% | 85.7% | 0.0932 | 1.34 dB | 7.22× |
| Waveform | 100 | 81.9% | 52.2% | 0.0567 | 5.65 dB | 1.46× |
| Waveform | 164 | 90.1% | 40.0% | 0.0435 | 7.95 dB | 0.89× |
| Waveform | 200 | 92.9% | 35.0% | 0.0381 | 9.11 dB | 0.73× |
| Waveform | 400 | 100.0% | <0.01% | <0.0001 | 153.81 dB | 0.37× |
| STFT | 20 | 52.0% | 77.1% | 0.0838 | 2.26 dB | 6.64× |
| STFT | 100 | 89.1% | 40.9% | 0.0445 | 7.76 dB | 1.34× |
| STFT | 106 | 90.0% | 39.4% | 0.0429 | 8.08 dB | 1.27× |
| STFT | 200 | 98.0% | 16.8% | 0.0183 | 15.47 dB | 0.67× |
| STFT | 250 | 99.5% | 5.4% | 0.0059 | 25.29 dB | 0.54× |

Both representations still have about 40% test waveform error at their 90%-variance points. The smallest tested `k` meeting the 10% validation-error target was **250 for STFT PCA** (6.1% validation error, 5.4% test error) and **400 for waveform PCA** (numerically exact at full dimension). The full-dimension SNR is limited by the numerical floor. [Waveform metrics](results/demo/waveform_reconstruction.csv) · [STFT metrics](results/demo/stft_reconstruction.csv)

| Waveform PCA quality | STFT PCA quality |
| --- | --- |
| ![Waveform PCA validation and test error and SNR by dimension](results/demo/waveform_quality.png) | ![STFT PCA validation and test error and SNR by dimension](results/demo/stft_quality.png) |

<details>
<summary>View PCA components and reconstructed examples</summary>

| Waveform PCA components | STFT PCA components |
| --- | --- |
| ![Waveform mean and first five principal components](results/demo/waveform_components.png) | ![STFT mean and first five principal components](results/demo/stft_components.png) |

| Waveform reconstruction examples | STFT reconstruction examples |
| --- | --- |
| ![Original and reconstructed digit waveforms and spectrograms for waveform PCA](results/demo/waveform_examples.png) | ![Original and reconstructed digit waveforms and spectrograms for STFT PCA](results/demo/stft_examples.png) |

Open the HTML report in a browser from a local copy of the project to hear original and reconstructed digits 0, 3, and 7. [HTML listening report](results/demo/report.html) · [Demo WAV files](results/demo/audio/)

</details>

### Waveform reconstruction vs. alternative transforms

All four methods use the same waveform frames and retain the same number of features. The table shows held-out relative L2 error. DCT closes much of the gap to PCA as the dimension increases, reaching 35.7% error at `k = 200` versus 35.0% for PCA. [Full reconstruction comparison](results/comparison/reconstruction_comparison.csv)

| `k` | PCA ↓ | DCT ↓ | Haar wavelets ↓ | Random projection ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 98.1% | 99.9% | 99.9% | 99.6% |
| 5 | 95.7% | 99.8% | 99.4% | 99.0% |
| 10 | 91.8% | 99.3% | 98.4% | 98.1% |
| 20 | 85.7% | 97.3% | 93.8% | 96.4% |
| 50 | 69.7% | 75.4% | 80.9% | 90.6% |
| 100 | 52.2% | 52.9% | 61.6% | 81.3% |
| 200 | 35.0% | 35.7% | 41.2% | 61.3% |

![Held-out waveform error and SNR across PCA, DCT, Haar wavelets, and random projection](results/comparison/reconstruction_comparison.png)

### Digit classifiers on PCA features

This experiment varies the classifier. The first three rows use PCA on 384-dimensional time–frequency descriptors and select `k` by validation accuracy. The last row uses all 384 original features with 1-NN. PCA with 1-NN matched the raw baseline on the test voice with 30 features and improved validation accuracy from 95% to 100%. [Classifier summary](results/demo/classification_summary.csv) · [Per-clip predictions](results/demo/classification_predictions.csv)

| Classifier | Features | Validation accuracy | Test accuracy | Test correct |
| --- | ---: | ---: | ---: | ---: |
| PCA + indicator regression | 10 | 98.3% | 96.7% | 58/60 |
| PCA + Gaussian LDA classifier | 10 | 100.0% | 100.0% | 60/60 |
| PCA + 1-NN | 30 | 100.0% | 100.0% | 60/60 |
| Raw descriptors + 1-NN | 384 | 95.0% | 100.0% | 60/60 |

![Validation accuracy versus retained dimensions and held-out accuracy for the original classifier experiment](results/demo/classification_accuracy.png)

<details>
<summary>View confusion matrices and the test-set PCA embedding</summary>

![Four digit confusion matrices on the held-out test voice](results/demo/classification_confusion.png)

![First two PCA coordinates of the held-out digit descriptors](results/demo/classification_embedding.png)

</details>

### Digit classification vs. alternative transforms

This experiment fixes the classifier to 1-NN and varies the projection. LDA learns the projection from training labels and supports up to nine dimensions for ten classes. The table shows test accuracy at the four budgets shared by every method. [Full classification comparison](results/comparison/classification_comparison.csv)

| `k` | PCA ↑ | DCT ↑ | Haar wavelets ↑ | Random projection ↑ | LDA ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 61.7% | 35.0% | 35.0% | 28.3% | 46.7% |
| 2 | 88.3% | 50.0% | 41.7% | 43.3% | 68.3% |
| 5 | 100.0% | 98.3% | 56.7% | 71.7% | 96.7% |
| 9 | 98.3% | 100.0% | 90.0% | 80.0% | 100.0% |

Selecting each method's best `k` on validation accuracy, with smaller values breaking ties, gives the results below. All five got 60/60 on the test voice at those settings. The validation scores and retained dimensions show differences that test accuracy alone misses. [Validation-selected results](results/comparison/classification_selected.csv) · [Comparison settings](results/comparison/comparison_metadata.json)

| Projection + 1-NN | Selected `k` | Validation accuracy | Test accuracy |
| --- | ---: | ---: | ---: |
| PCA | 50 | 98.3% | 100.0% |
| DCT | 20 | 100.0% | 100.0% |
| Haar wavelets | 100 | 100.0% | 100.0% |
| Random projection | 200 | 96.7% | 100.0% |
| LDA | 9 | 88.3% | 100.0% |

![Validation and test digit accuracy versus retained dimensions for all five projections](results/comparison/classification_comparison.png)

## Quick start

Python 3.10+ recommended. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests
python code/audio_pca.py
```

The last command runs the included demo, regenerating all outputs under `results/demo/`. Open `results/demo/report.html` in a web browser to listen to original/reconstructed audio and view plots. `results/demo/report.pdf` is the printable report. On systems with many CPU cores, setting `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` may make small SVDs faster (Linux/macOS: prefix the command with those assignments). Demo WAV files are already included; eSpeak is not required unless regenerating them.

## Run one task at a time

Run these commands from the project directory with the Python environment from Quick start. Each analysis script can start from the bundled demo recordings. It fits the models it needs and writes to its own output folder by default.

| Task | Command | Output |
| --- | --- | --- |
| Inspect PCA components | `python code/run_pca.py` | `results/pca/` with waveform and STFT bases, variance plots, and `pca_summary.json` |
| Reconstruct waveforms | `python code/run_waveform.py` | `results/waveform/` with quality metrics, plots, and WAV examples |
| Reconstruct from STFT | `python code/run_stft.py` | `results/stft/` with quality metrics, plots, and WAV examples |
| Classify spoken digits | `python code/run_classification.py` | `results/classification/` with accuracy, predictions, and confusion matrices |
| Compare dimensionality reduction methods | `python code/run_comparison.py` | `results/comparison/` with reconstruction and classification comparisons |
| Generate HTML and PDF reports | `python code/make_report.py results/waveform` | Reports in the supplied waveform, STFT, classification, or full-run directory |
| Run the full demo | `python code/audio_pca.py` | `results/demo/` with both reconstructions, classification, and reports |
| Regenerate synthetic recordings | `python code/prepare_data.py demo` | WAVs in `data/demo/` (requires eSpeak) |
| Download human recordings | `python code/prepare_data.py fsdd` | WAVs in `data/fsdd/` |
| Run the tests | `python -m pytest -q tests` | Test summary in the terminal |

Pass `--help` to an analysis script to see its options. Use `--method waveform` or `--method stft` with `run_pca.py` to inspect one basis. Use `--data` to select your recordings and `--out` to give each experiment its own directory.

## Compare dimensionality reduction methods

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/run_comparison.py
```

Within each task, the methods share the same speaker split and training-set centering. Waveform reconstruction compares PCA with DCT, Haar wavelets, and random projection at `k = 2, 5, 10, 20, 50, 100, 200`. Classification compares those methods and adds linear discriminant analysis (LDA) at matched dimensions. The classification grid also includes `k = 1` and `k = 9`. Each method runs only at dimensions supported by the training data and its projection.

| Method | How it reduces dimensions |
| --- | --- |
| PCA | Learns directions that preserve the most training variance. |
| Discrete cosine transform (DCT) | Keeps the lowest-frequency cosine coefficients first. |
| Haar wavelets | Keeps the global average and progressively finer local differences. |
| Random projection | Keeps the first `k` directions of an orthonormal basis generated from seeded Gaussian noise. |
| LDA | Uses training digit labels to learn directions with high between-class separation relative to within-class variation. |

LDA is used for classification because its objective is class separation. It uses a ridge equal to `0.001` times the average within-class variance and supports up to nine directions for ten classes. All five methods use the same 1-NN classifier after projection. The full demo also evaluates LDA as a standalone classifier on PCA features. [LDA dimensionality reduction](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html)

`reconstruction_comparison.csv` reports validation and test MSE, RMSE, relative L2 error, and SNR after reconstructing the same waveform frames. `classification_comparison.csv` reports validation and test accuracy for the same 1-NN classifier on reduced time–frequency descriptors. DCT and Haar use separable bases across both descriptor axes. `classification_selected.csv` gives the held-out test accuracy at each method's best validation `k`, favoring smaller `k` on ties. The two PNGs plot the metrics against `k`, and `comparison_metadata.json` records the dataset and split settings.

## Real dataset: Free Spoken Digit Dataset

FSDD source: https://github.com/Jakobovski/free-spoken-digit-dataset (upstream describes 3,000 recordings, 6 speakers, digits 0–9, 8 kHz). The downloader retrieves the upstream master archive, so counts may change. It retains available upstream license/README and records provenance. Alternatively, manually download and extract its `recordings/` directory from GitHub.

```bash
python code/prepare_data.py fsdd
python code/audio_pca.py --data data/fsdd --out results/fsdd --dataset-label 'Free Spoken Digit Dataset (FSDD)'
```

For manually downloaded data, change `--data` to the directory of WAVs. Names must match `digit_speaker_index.wav`; the loader searches recursively and checks that all digits appear in each split. At least three speakers are required. Do not mix synthetic and real WAVs in the same directory. Use a different `--out` directory for each experiment. The default split seed is 42. With six speakers, four are assigned to training, one to validation, and one to test (no speaker overlap). This differs intentionally from FSDD's usual recording-index split: it tests generalization to unseen speakers. For alternative splits use `--seed`, but report seeds and avoid selecting them based on test performance.

### Options

```bash
python code/audio_pca.py --help
python code/audio_pca.py --waveform-only --skip-classification --out results/waveform_only
python code/audio_pca.py --data data/fsdd --out results/fsdd_seed7 --dataset-label 'FSDD' --seed 7 --max-frames 20000
python code/prepare_data.py demo  # Optional: regenerate eSpeak data; requires espeak or espeak-ng on PATH
python code/make_report.py results/demo
```

For the frame PCA only, the number of training frames used is capped at 20,000 (uniform random sample without replacement, seed-controlled). Classification uses all training utterances. The full data pipeline is CPU-only; runtime and memory depend on hardware and number of frames.

## Project tasks and mathematics

1. **PCA extraction:** samples are columns. For X in R^(d x n), subtract the training mean mu, then compute Xc = U S V^T with NumPy SVD. The eigenvectors of Xc Xc^T are the columns of U; component variance is s_i^2/(n-1). A covariance-eigen implementation is also provided and tested against SVD. Plot the mean frame, first five components, scree plot and cumulative variance; report k90/k95. Note that centered data can have rank at most n-1.
2. **Waveform reconstruction:** 8 kHz mono audio is divided into overlapping 400-sample frames (50 ms) with 200-sample hop (25 ms), padding the last frame. Keep k columns of U. Encode Z = U_k^T(X - mu); decode Xhat = U_k Z + mu. Overlap-average and trim to original length. The original duration remains unchanged. k=0 is mean-only, full rank is a reconstruction sanity check.
3. **Alternative reconstruction:** compute a complex Hann-window short-time Fourier transform, stack real and imaginary values into 402-dimensional frame vectors, perform the same PCA, then use inverse STFT. Keeping complex values avoids phase estimation. This is an additional application of linear algebra beyond the lecture's original face example.
4. **Evaluation:** measure pooled waveform MSE, RMSE, relative L2 error and SNR on validation and test, with per-clip metrics for test. Training variance is a separate quantity. Test k values are pre-defined plus training-derived k90/k95/k99. The smallest *tested* k with <=10% validation relative error is reported, along with its test error. This threshold is an illustrative quantitative choice, not a perceptual criterion. Three test digits (0, 3, 7; first sorted clip for each) are exported for listening. Compare original and reconstructed WAVs at multiple k. SNR uses an energy floor of 1e-12 for numerical safety. WAV exports are PCM16 using one common gain per clip across all versions; metrics are on unscaled floating-point signals.
5. **Classification:** a separate 384-dimensional descriptor is built from log power in 24 frequency bands and 16 time bins, with per-utterance gain normalization and near-silence trimming. Fit PCA on training descriptors, then train one-hot indicator regression with a bias (stable least squares), LDA with empirical priors and pooled covariance plus a fixed small ridge (0.001 times average variance), and Euclidean 1-NN. Choose k on validation accuracy only (smaller k wins ties). Evaluate on test and compare against raw-descriptor 1-NN (no PCA). The classifier operates on original utterance descriptors, not reconstructed waveforms. It predicts spoken digit, not speaker identity. It is an optional complement to the main reconstruction project.

### Storage accounting

Feature reduction = 1 - k/d. If there are T frames and N original scalar samples, coefficient-only ratio = N/(kT). Ratio with one shared basis and mean = N/(kT + d(k+1)). The ratios assume equal scalar storage and exclude file headers, padding metadata and quantization; they are **not actual compressed file sizes**. Overlapping frames increase T. The exported WAV files are for listening, not compressed bitstreams. A ratio <1 indicates expansion. For k=0 the coefficient-only ratio is undefined, but the mean can still be counted.

## File layout

```
AudioPCA_Project/
  README.md
  requirements.txt
  AudioPCA_Demo.ipynb          # runnable educational notebook (optional Jupyter)
  code/
    audio_pca.py               # complete experiments, PCA/LDA/regression implementations
    run_pca.py                 # fit and inspect frame PCA bases
    run_waveform.py            # run waveform PCA reconstruction
    run_stft.py                # run STFT PCA reconstruction
    run_classification.py      # evaluate spoken-digit classifiers
    run_comparison.py          # compare PCA, DCT, Haar, random projection, and LDA
    prepare_data.py            # FSDD download and offline demo generator
    make_report.py             # regenerate HTML listening report and PDF
  data/demo/                   # synthetic WAVs and provenance JSON
  tests/test_audio_pca.py       # mathematical and pipeline-component tests
  results/demo/
    metrics.json               # all measured results, split metadata, and demo files
    split_manifest.csv         # exact per-clip split membership
    *_reconstruction.csv       # aggregate train-variance/validation/test metrics
    *_per_clip.csv              # held-out per-clip reconstruction metrics
    *_pca.npz                  # means, bases and component variances
    classification_*.csv       # validation grid, test summary and predictions
    *.png                      # 11 plots
    audio/                     # original and reconstructed WAV files
    report.html                # browser-based audio listening and analysis
    report.pdf                 # printable report generated from metrics
  results/comparison/          # baseline metrics, plots, and validation-selected results
  report/README.md             # report locations and submission notes
```

## Reproducibility and limitations

The included demo was executed locally and the tests passed. Real FSDD execution was blocked by network access; its results are not supplied. Single-speaker test accuracy is not a population-level benchmark. PCA can preserve variance without preserving perceptually important information, and waveform phases and timing can make raw-waveform PCA inefficient. SNR and RMSE alone are not perceptual intelligibility metrics. No claim of real speech compression superiority is made. For a stronger study, use real FSDD, repeat across speaker splits and report mean/std; optionally compare different frame lengths or overlaps, or measure classification on reconstructed clips separately.

## Sources and academic integrity

- Linwei Wang, Quantitative Foundations, Project 4 lecture C1–C4 and original Project 4 face assignment (provided by the user). This project is a new Python implementation, not a copied external notebook.
- Free Spoken Digit Dataset, Jakobovski et al.: https://github.com/Jakobovski/free-spoken-digit-dataset
- eSpeak speech synthesizer: https://espeak.sourceforge.net/ (synthetic demo only).

Before submission, follow your course policy on AI assistance, replace the synthetic report with the real-data report if required, and add your own discussion, name/group and observations from listening to reconstructions.
