"""Fit frame PCA and save its basis and variance plots."""

import json

from audio_pca import RECONSTRUCTION_METHODS, experiment_parser, fit_frame_pca, prepare_experiment


def main():
    parser = experiment_parser(__doc__, 'pca')
    parser.add_argument('--method', choices=('both', *RECONSTRUCTION_METHODS), default='both')
    args = parser.parse_args()
    methods = RECONSTRUCTION_METHODS if args.method == 'both' else (args.method,)
    split, summary = prepare_experiment(args)
    summary['pca'] = {}
    for method in methods:
        _, result = fit_frame_pca(method, split['train'], args.out, args.seed, args.max_frames)
        summary['pca'][method] = result
    (args.out / 'pca_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f'Finished. PCA results: {args.out}', flush=True)


if __name__ == '__main__':
    main()
