"""Evaluate spoken-digit classifiers and export predictions and accuracy plots."""

from audio_pca import experiment_parser, run_experiments


if __name__ == '__main__':
    parser = experiment_parser(__doc__, 'classification', frame_pca=False)
    run_experiments(parser.parse_args(), classification=True)
