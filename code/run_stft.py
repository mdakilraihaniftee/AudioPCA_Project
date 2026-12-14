"""Run STFT PCA reconstruction and export metrics, plots and WAV examples."""

from audio_pca import experiment_parser, run_experiments


if __name__ == '__main__':
    parser = experiment_parser(__doc__, 'stft')
    run_experiments(parser.parse_args(), ('stft',))
