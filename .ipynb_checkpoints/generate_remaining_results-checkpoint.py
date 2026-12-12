#!/usr/bin/env python3
"""Generate the remaining GS encryption/reconstruction analysis figures.

Uses the already-generated outputs/gs_dataset NPZ files. It DOES NOT rerun GS
or modify the dataset/models. Requires numpy, pandas, matplotlib, tensorflow.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf


def norm01(a):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    if not np.isfinite(lo + hi) or hi - lo < 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    return (a - lo) / (hi - lo)


def corr(a, b):
    a = np.asarray(a).ravel(); b = np.asarray(b).ravel()
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def mse_psnr_ssim(reference, estimate):
    a = norm01(reference); b = norm01(estimate)
    mse = float(np.mean((a - b) ** 2))
    psnr = float('inf') if mse == 0 else float(10 * np.log10(1.0 / mse))
    aa = tf.convert_to_tensor(a[None, ..., None], dtype=tf.float32)
    bb = tf.convert_to_tensor(b[None, ..., None], dtype=tf.float32)
    ssim = float(tf.image.ssim(aa, bb, max_val=1.0).numpy()[0])
    return mse, psnr, ssim


def entropy_u8(x):
    hist = np.bincount(np.asarray(x, dtype=np.uint8).ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / hist.sum()
    return float(-np.sum(p * np.log2(p)))


def adjacent_corr(x):
    # Pearson correlation of neighbouring uint8 phase codes; interpret cautiously
    # because phase is circular and the 0/255 boundary is adjacent in phase space.
    x = np.asarray(x, dtype=np.float32)
    return corr(x[:, :-1], x[:, 1:]), corr(x[:-1, :], x[1:, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('outputs/gs_dataset'))
    ap.add_argument('--out', type=Path, default=Path('results_remaining'))
    ap.add_argument('--split', choices=['test', 'val'], default='test')
    ap.add_argument('--max-images', type=int, default=0, help='0 = all originals in selected split')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(args.data / 'index.csv')
    rows = index[(index['split'] == args.split) & (index['view'] == 'original')].copy()
    if args.max_images:
        rows = rows.head(args.max_images)
    if rows.empty:
        raise RuntimeError(f'No original rows found for split={args.split!r}')

    cc_histories, rmse_histories = [], []
    metrics = []
    first = None
    split_counts = index[index['view'] == 'original'].groupby(['split', 'identity']).size().unstack(fill_value=0)

    for _, row in rows.iterrows():
        path = args.data / row['npz_path']
        with np.load(path, allow_pickle=False) as z:
            plain = z['plaintext'].astype(np.float32)
            correct = z['correct'].astype(np.float32)
            phase_u8 = z['ciphertext_phase_u8'].astype(np.uint8)
            cc_h = z['gs_cc'].astype(np.float32)
            rmse_h = z['gs_relative_rmse'].astype(np.float32)
            wrong = z['wrong_test'].astype(np.float32)
            wrong_names = [str(v) for v in z['wrong_test_names'].tolist()] if 'wrong_test_names' in z else []
            label = int(z['label'])
            identity = str(z['identity'])

        correct_mag = np.sqrt(correct[..., 0]**2 + correct[..., 1]**2)
        plain_n = norm01(plain)
        correct_n = norm01(correct_mag)
        c_mse, c_psnr, c_ssim = mse_psnr_ssim(plain_n, correct_n)
        c_corr = corr(plain_n, correct_n)

        row_metrics = {
            'sample_id': str(row['sample_id']), 'identity': identity, 'label': label,
            'gs_final_cc': float(cc_h[-1]), 'gs_final_relative_rmse': float(rmse_h[-1]),
            'plaintext_magnitude_correlation': c_corr,
            'correct_key_mse': c_mse, 'correct_key_psnr_db': c_psnr,
            'correct_key_ssim': c_ssim,
            'ciphertext_phase_entropy_bits': entropy_u8(phase_u8),
        }
        h_corr, v_corr = adjacent_corr(phase_u8)
        row_metrics['ciphertext_horizontal_adjacent_corr'] = h_corr
        row_metrics['ciphertext_vertical_adjacent_corr'] = v_corr

        # Evaluate each held-out wrong key saved during original dataset generation.
        for k in range(wrong.shape[0]):
            wrong_mag = np.sqrt(wrong[k, ..., 0]**2 + wrong[k, ..., 1]**2)
            wrong_n = norm01(wrong_mag)
            w_mse, w_psnr, w_ssim = mse_psnr_ssim(plain_n, wrong_n)
            w_corr = corr(plain_n, wrong_n)
            kname = wrong_names[k] if k < len(wrong_names) else f'wrong_key_{k+1}'
            row_metrics[f'{kname}_magnitude_corr'] = w_corr
            row_metrics[f'{kname}_mse'] = w_mse
            row_metrics[f'{kname}_psnr_db'] = w_psnr
            row_metrics[f'{kname}_ssim'] = w_ssim

        metrics.append(row_metrics)
        cc_histories.append(cc_h)
        rmse_histories.append(rmse_h)
        if first is None:
            first = (plain_n, phase_u8, correct_n, wrong, wrong_names, identity)

    # Save per-image metrics and a concise aggregate.
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(args.out / f'{args.split}_gs_image_metrics.csv', index=False)
    cc_arr = np.stack(cc_histories)
    rmse_arr = np.stack(rmse_histories)
    iterations = np.arange(1, cc_arr.shape[1] + 1)

    # 1) Mean GS correlation convergence, with +/- one standard deviation.
    plt.figure(figsize=(9, 5))
    cc_mean, cc_std = cc_arr.mean(axis=0), cc_arr.std(axis=0)
    plt.plot(iterations, cc_mean, label='Mean correlation coefficient')
    plt.fill_between(iterations, cc_mean-cc_std, cc_mean+cc_std, alpha=.2, label='±1 standard deviation')
    plt.xlabel('GS iteration'); plt.ylabel('Correlation coefficient (CC)')
    plt.title(f'GS Convergence: Mean CC ({args.split} originals, n={len(rows)})')
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(args.out / 'gs_convergence_cc.png', dpi=300); plt.close()

    # 2) Mean relative RMSE convergence.
    plt.figure(figsize=(9, 5))
    rm_mean, rm_std = rmse_arr.mean(axis=0), rmse_arr.std(axis=0)
    plt.plot(iterations, rm_mean, label='Mean relative RMSE')
    plt.fill_between(iterations, np.maximum(0, rm_mean-rm_std), rm_mean+rm_std, alpha=.2, label='±1 standard deviation')
    plt.xlabel('GS iteration'); plt.ylabel('Relative RMSE')
    plt.title(f'GS Reconstruction Error Convergence ({args.split} originals, n={len(rows)})')
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(args.out / 'gs_convergence_relative_rmse.png', dpi=300); plt.close()

    # 3) Example visual chain: plaintext, encrypted phase, correct-key magnitude, wrong-key magnitudes.
    plain_n, phase_u8, correct_n, wrong, wrong_names, identity = first
    n_wrong = wrong.shape[0]
    fig, axes = plt.subplots(1, 3+n_wrong, figsize=(4*(3+n_wrong), 4))
    axes[0].imshow(plain_n, cmap='gray'); axes[0].set_title('Original plaintext')
    axes[1].imshow(phase_u8, cmap='hsv', vmin=0, vmax=255); axes[1].set_title('Transmitted ciphertext phase')
    axes[2].imshow(correct_n, cmap='gray'); axes[2].set_title('Genuine-key recovered magnitude')
    for k in range(n_wrong):
        wm = np.sqrt(wrong[k, ..., 0]**2 + wrong[k, ..., 1]**2)
        title = wrong_names[k] if k < len(wrong_names) else f'Wrong key {k+1}'
        axes[3+k].imshow(norm01(wm), cmap='gray'); axes[3+k].set_title(f'Wrong-key magnitude\n{title}')
    for ax in axes: ax.axis('off')
    fig.suptitle(f'GS Encryption and Key-Dependent Recovery — {identity}', fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out / 'gs_key_recovery_visual_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 4) Correct key vs wrong key reconstruction metric comparison.
    metric_cols = ['correct_key_mse', 'correct_key_psnr_db', 'correct_key_ssim']
    wrong_corr_cols = [c for c in metrics_df.columns if c.endswith('_magnitude_corr')]
    aggregate = {
        'split': args.split, 'number_of_original_images': int(len(rows)),
        'mean_gs_final_cc': float(metrics_df['gs_final_cc'].mean()),
        'std_gs_final_cc': float(metrics_df['gs_final_cc'].std()),
        'mean_gs_final_relative_rmse': float(metrics_df['gs_final_relative_rmse'].mean()),
        'mean_plaintext_magnitude_correlation': float(metrics_df['plaintext_magnitude_correlation'].mean()),
        'mean_correct_key_mse': float(metrics_df['correct_key_mse'].mean()),
        'mean_correct_key_psnr_db': float(metrics_df['correct_key_psnr_db'].replace(np.inf, np.nan).mean()),
        'mean_correct_key_ssim': float(metrics_df['correct_key_ssim'].mean()),
        'mean_ciphertext_phase_entropy_bits': float(metrics_df['ciphertext_phase_entropy_bits'].mean()),
        'note': 'Wrong-key metrics compare normalized decrypted Fourier magnitudes against normalized plaintext. They are not a formal cryptographic security proof.'
    }
    for col in wrong_corr_cols:
        aggregate[f'mean_{col}'] = float(metrics_df[col].mean())
    (args.out / f'{args.split}_gs_summary.json').write_text(json.dumps(aggregate, indent=2))

    # 5) Dataset distribution by split and identity.
    ax = split_counts.T.plot(kind='bar', figsize=(15, 6), width=.85)
    ax.set_title('Dataset Distribution by Identity and Split')
    ax.set_xlabel('Identity'); ax.set_ylabel('Number of images')
    ax.tick_params(axis='x', rotation=75); ax.grid(axis='y', alpha=.25)
    plt.tight_layout(); plt.savefig(args.out / 'dataset_split_distribution.png', dpi=300); plt.close()

    # 6) Ciphertext phase entropy distribution.
    plt.figure(figsize=(8, 5))
    plt.hist(metrics_df['ciphertext_phase_entropy_bits'], bins=20, edgecolor='black')
    plt.xlabel('8-bit phase entropy (bits)'); plt.ylabel('Number of images')
    plt.title('Ciphertext Phase Entropy Distribution'); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(args.out / 'ciphertext_phase_entropy.png', dpi=300); plt.close()

    # 7) Correct-key vs wrong-key metric bar plot for CC/MSE/SSIM.
    labels = ['Correct key'] + [c.replace('_magnitude_corr', '') for c in wrong_corr_cols]
    corr_values = [metrics_df['plaintext_magnitude_correlation'].mean()] + [metrics_df[c].mean() for c in wrong_corr_cols]
    plt.figure(figsize=(10, 5))
    plt.bar(labels, corr_values)
    plt.ylabel('Correlation with normalized plaintext'); plt.title('Correct-Key vs Wrong-Key Magnitude Correlation')
    plt.xticks(rotation=25, ha='right'); plt.grid(axis='y', alpha=.25); plt.tight_layout()
    plt.savefig(args.out / 'correct_vs_wrong_key_correlation.png', dpi=300); plt.close()

    # 8) Optional existing CNN learning curves if logs exist in common locations.
    log_candidates = {
        'authorized': [Path('models/authorized_training_log.csv'), Path('models/transfer_experiment/head_log.csv'), Path('models/transfer_experiment/finetune_log.csv')],
        'attacker': [Path('models/attacker_training_log.csv')]
    }
    for branch, paths in log_candidates.items():
        existing = [p for p in paths if p.exists()]
        if not existing: continue
        for p in existing:
            df = pd.read_csv(p)
            if {'accuracy', 'val_accuracy'}.issubset(df.columns):
                plt.figure(figsize=(8, 5))
                plt.plot(df['accuracy'], label='Training accuracy')
                plt.plot(df['val_accuracy'], label='Validation accuracy')
                plt.xlabel('Epoch'); plt.ylabel('Accuracy')
                plt.title(f'{branch.title()} CNN Learning Curve — {p.stem}')
                plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
                plt.savefig(args.out / f'{p.stem}_accuracy.png', dpi=300); plt.close()
            if {'loss', 'val_loss'}.issubset(df.columns):
                plt.figure(figsize=(8, 5))
                plt.plot(df['loss'], label='Training loss')
                plt.plot(df['val_loss'], label='Validation loss')
                plt.xlabel('Epoch'); plt.ylabel('Loss')
                plt.title(f'{branch.title()} CNN Loss Curve — {p.stem}')
                plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
                plt.savefig(args.out / f'{p.stem}_loss.png', dpi=300); plt.close()

    print('\nRESULT GENERATION COMPLETE')
    print('Output folder:', args.out.resolve())
    print(json.dumps(aggregate, indent=2))
    print('\nGenerated PNGs:')
    for p in sorted(args.out.glob('*.png')): print(' -', p.name)
    print('\nGenerated tables:')
    for p in sorted(args.out.glob('*.csv')): print(' -', p.name)

if __name__ == '__main__':
    main()
