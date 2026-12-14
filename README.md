# Audio dimensionality reduction, reconstruction and classification

A Python Quantitative Foundations project inspired by Project 4 (eigenfaces), with audio replacing images. The core algorithms follow C1–C4: change of basis, SVD, mean-centered PCA, least-squares regression on indicator responses, and Gaussian LDA with shared covariance. No deep learning or GPU is required.

**Important:** Included results use 360 explicitly synthetic eSpeak spoken-digit WAVs (six voice configurations, 10 digits, six clips each), NOT human recordings from the Free Spoken Digit Dataset (FSDD). The execution environment could not access GitHub to download FSDD. Use the instructions below to run the real dataset before drawing scientific conclusions or submitting results as real-speech results. Synthetic voices are all from the same speech engine.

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
| Generate HTML and PDF reports | `python code/make_report.py results/waveform` | Reports in the supplied waveform, STFT, classification, or full-run directory |
| Run the full demo | `python code/audio_pca.py` | `results/demo/` with both reconstructions, classification, and reports |
| Regenerate synthetic recordings | `python code/prepare_data.py demo` | WAVs in `data/demo/` (requires eSpeak) |
| Download human recordings | `python code/prepare_data.py fsdd` | WAVs in `data/fsdd/` |
| Run the tests | `python -m pytest -q tests` | Test summary in the terminal |

Pass `--help` to an analysis script to see its options. Use `--method waveform` or `--method stft` with `run_pca.py` to inspect one basis. Use `--data` to select your recordings and `--out` to give each experiment its own directory.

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
  report/README.md             # report locations and submission notes
```

## Reproducibility and limitations

The included demo was executed locally and the tests passed. Real FSDD execution was blocked by network access; its results are not supplied. Single-speaker test accuracy is not a population-level benchmark. PCA can preserve variance without preserving perceptually important information, and waveform phases and timing can make raw-waveform PCA inefficient. SNR and RMSE alone are not perceptual intelligibility metrics. No claim of real speech compression superiority is made. For a stronger study, use real FSDD, repeat across speaker splits and report mean/std; optionally compare different frame lengths, overlaps or DCT, or measure classification on reconstructed clips separately.

## Sources and academic integrity

- Linwei Wang, Quantitative Foundations, Project 4 lecture C1–C4 and original Project 4 face assignment (provided by the user). This project is a new Python implementation, not a copied external notebook.
- Free Spoken Digit Dataset, Jakobovski et al.: https://github.com/Jakobovski/free-spoken-digit-dataset
- eSpeak speech synthesizer: https://espeak.sourceforge.net/ (synthetic demo only).

Before submission, follow your course policy on AI assistance, replace the synthetic report with the real-data report if required, and add your own discussion, name/group and observations from listening to reconstructions.
