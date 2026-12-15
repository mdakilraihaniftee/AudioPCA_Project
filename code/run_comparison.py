"""Compare PCA, DCT, Haar wavelets, random projection and supervised LDA."""

import json

import numpy as np
from scipy.fft import dct
from scipy.linalg import eigh

from audio_pca import (
    DESCRIPTOR_SHAPE,
    EPS,
    LDA_RIDGE,
    PCA,
    aggregate,
    classification_data,
    experiment_parser,
    fit_predict,
    frame_audio,
    plt,
    prepare_experiment,
    sample_training_frames,
    save_plot,
    scores,
    unframe,
    write_csv,
)

COMPONENT_COUNTS = (2, 5, 10, 20, 50, 100, 200)
CLASSIFICATION_COUNTS = (1, 2, 5, 9, 10, 20, 50, 100, 200)


def cosine_basis(size):
    return dct(np.eye(size), axis=0, norm='ortho').T


def haar_basis(size):
    """Return the global average and Haar details from coarsest to finest."""
    averages = np.eye(size)
    widths = np.ones(size)
    details = []
    while len(widths) > 1:
        paired = 2 * (len(widths) // 2)
        left, right = averages[:paired:2], averages[1:paired:2]
        left_width, right_width = widths[:paired:2], widths[1:paired:2]
        combined_width = left_width + right_width
        # Weight by support size when an unpaired average carries to the next level.
        left_weight = np.sqrt(left_width / combined_width)[:, None]
        right_weight = np.sqrt(right_width / combined_width)[:, None]
        details.append(right_weight * left - left_weight * right)
        averages = np.vstack((left_weight * left + right_weight * right, averages[paired:]))
        widths = np.concatenate((combined_width, widths[paired:]))
    return np.vstack((averages, *reversed(details))).T


def descriptor_basis(make_basis):
    bands, times = DESCRIPTOR_SHAPE
    # The descriptor is flattened in band-major order. Traverse both bases diagonally.
    order = (np.arange(bands)[:, None] + np.arange(times)).ravel().argsort(kind='stable')
    return np.kron(make_basis(bands), make_basis(times))[:, order]


def comparison_bases(pca, seed, *, descriptors=False):
    dimension = pca.basis.shape[0]
    random_matrix = np.random.default_rng(seed).standard_normal((dimension, dimension))
    orthogonal, _ = np.linalg.qr(random_matrix)
    bases = {'PCA': pca.basis}
    for name, make_basis in (('DCT', cosine_basis), ('Haar wavelets', haar_basis)):
        bases[name] = descriptor_basis(make_basis) if descriptors else make_basis(dimension)
    bases['Random projection'] = orthogonal
    return bases


def lda_projection(train, labels):
    """Fit Fisher discriminant directions to column samples and training labels."""
    classes, indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
    dimension, samples = train.shape
    max_components = min(dimension, len(classes) - 1)
    if max_components == 0:
        raise ValueError('LDA requires at least two training classes')

    means = np.column_stack([train[:, indices == i].mean(axis=1) for i in range(len(classes))])
    residuals = train - means[:, indices]
    within = residuals @ residuals.T / max(1, samples - len(classes))
    scale = max(np.trace(within) / dimension, EPS)
    regularized_within = within + LDA_RIDGE * scale * np.eye(dimension)

    centered_means = means - train.mean(axis=1, keepdims=True)
    weighted_means = centered_means * np.sqrt(counts / samples)
    between = weighted_means @ weighted_means.T
    _, directions = eigh(between, regularized_within,
                         subset_by_index=(dimension - max_components, dimension - 1))
    return directions[:, ::-1]


def compare_reconstruction(split, seed, max_frames):
    train, total_frames = sample_training_frames(frame_audio, split['train'], seed, max_frames)
    used_frames = train.shape[1]
    pca = PCA.fit(train)
    del train
    bases = comparison_bases(pca, seed)
    counts = [k for k in COMPONENT_COUNTS if k <= pca.basis.shape[1]]
    rows = []
    for subset in ('validation', 'test'):
        totals = {name: {k: [] for k in counts} for name in bases}
        for clip in split[subset]:
            centered = frame_audio(clip.audio) - pca.mean
            for name, basis in bases.items():
                encoded = basis[:, :counts[-1]].T @ centered
                for k in counts:
                    frames = basis[:, :k] @ encoded[:k] + pca.mean
                    reconstructed = unframe(frames, len(clip.audio))
                    totals[name][k].append(scores(clip.audio, reconstructed))
        for name, by_count in totals.items():
            for k, errors in by_count.items():
                rows.append({'method': name, 'split': subset, 'k': k, **aggregate(errors)})
    return rows, {'training_frames_total': total_frames, 'training_frames_used': used_frames,
                  'input_dimension': pca.basis.shape[0], 'component_counts': counts}


def compare_classification(split, seed):
    features, labels = classification_data(split)
    pca = PCA.fit(features['train'])
    bases = comparison_bases(pca, seed, descriptors=True)
    centered = {subset: values - pca.mean for subset, values in features.items()}
    bases['LDA'] = lda_projection(centered['train'], labels['train'])
    counts_by_method = {
        name: [k for k in CLASSIFICATION_COUNTS if k <= min(pca.basis.shape[1], basis.shape[1])]
        for name, basis in bases.items()
    }
    rows, selected = [], []
    for name, basis in bases.items():
        counts = counts_by_method[name]
        projected = {subset: basis[:, :counts[-1]].T @ values for subset, values in centered.items()}
        method_rows = []
        for k in counts:
            row = {'method': name, 'k': k}
            for subset in ('validation', 'test'):
                predicted = fit_predict('1-NN', projected['train'][:k], labels['train'], projected[subset][:k])
                row[f'{subset}_accuracy'] = float(np.mean(predicted == labels[subset]))
            method_rows.append(row)
        rows.extend(method_rows)
        # Counts are ascending, so max keeps the smaller k when validation accuracy ties.
        selected.append(max(method_rows, key=lambda row: row['validation_accuracy']))
    return rows, selected, {'classifier': '1-NN', 'input_dimension': pca.basis.shape[0],
                            'component_counts': counts_by_method['PCA'],
                            'lda_component_counts': counts_by_method['LDA'], 'lda_ridge': LDA_RIDGE}


def plot_comparison(rows, measures, path):
    _, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True)
    ticks = sorted({row['k'] for row in rows})
    # Stagger 9 below 10, which sit next to each other on the logarithmic axis.
    tick_labels = ['\n9' if tick == 9 and 10 in ticks else str(tick) for tick in ticks]
    for axis, (key, label, scale) in zip(axes, measures):
        for name in dict.fromkeys(row['method'] for row in rows):
            entries = [row for row in rows if row['method'] == name]
            counts = [row['k'] for row in entries]
            axis.plot(counts, [scale * row[key] for row in entries], marker='o', label=name)
        axis.set_xscale('log')
        axis.set_xticks(ticks, labels=tick_labels)
        axis.set(xlabel='Retained dimensions (k)', ylabel=label)
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    save_plot(path)


def main():
    args = experiment_parser(__doc__, 'comparison').parse_args()
    split, metadata = prepare_experiment(args)
    reconstruction, metadata['waveform'] = compare_reconstruction(split, args.seed, args.max_frames)
    classification, selected, metadata['classification'] = compare_classification(split, args.seed)
    write_csv(args.out / 'reconstruction_comparison.csv', reconstruction)
    write_csv(args.out / 'classification_comparison.csv', classification)
    write_csv(args.out / 'classification_selected.csv', selected)
    (args.out / 'comparison_metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))

    plot_comparison([row for row in reconstruction if row['split'] == 'test'],
                    [('relative_error', 'Test relative L2 error (%)', 100), ('snr_db', 'Test SNR (dB)', 1)],
                    args.out / 'reconstruction_comparison.png')
    plot_comparison(classification,
                    [('validation_accuracy', 'Validation accuracy (%)', 100), ('test_accuracy', 'Test accuracy (%)', 100)],
                    args.out / 'classification_comparison.png')
    print(f'Finished. Comparison results: {args.out}', flush=True)


if __name__ == '__main__':
    main()
