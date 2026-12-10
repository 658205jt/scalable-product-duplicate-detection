import os
import csv
import numpy as np
import matplotlib.pyplot as plt

def load_csv_asc(path: str, max_r: int = None) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, 'r', newline='') as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if max_r is not None and rows and 'r' in rows[0]:
        rows = [r for r in rows if r['r'] <= max_r]
    return sorted(rows, key=lambda x: x['frac_comp'])

def plot_from_csv(out_dir: str = 'results', simhash_max_r: int = 18, msmp_max_r: int = 9):
    rows_asc = load_csv_asc(os.path.join(out_dir, 'metrics.csv'), max_r=simhash_max_r)
    msmp_asc = load_csv_asc(os.path.join(out_dir, 'msmp_plus_metrics.csv'), max_r=msmp_max_r)

    fc = [r['frac_comp'] for r in rows_asc]
    msmp_fc = [r['frac_comp'] for r in msmp_asc]

    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), dpi=300)

    # Top-left: Pair Completeness vs FracComp
    ax = axes[0, 0]
    ax.plot(fc, [r['PC'] for r in rows_asc], '-', label='SimHash (Ours)', color='#1f77b4', linewidth=2.0)
    if msmp_asc:
        ax.plot(msmp_fc, [r['PC'] for r in msmp_asc], '--', label='MSMP+ (Benchmark)', color='#444444', linewidth=1.8)
    ax.set_xlabel('Fraction of Comparisons')
    ax.set_ylabel('Pair Completeness ($PC$)')
    ax.set_xlim(0, max(fc) * 1.03)
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right', fontsize=8)

    # Top-right: Pair Quality vs FracComp
    ax = axes[0, 1]
    ax.plot(fc, [r['PQ'] for r in rows_asc], '-', label='SimHash (Ours)', color='#d62728', linewidth=2.0)
    if msmp_asc:
        ax.plot(msmp_fc, [r['PQ'] for r in msmp_asc], '--', label='MSMP+ (Benchmark)', color='#444444', linewidth=1.8)
    ax.set_xlabel('Fraction of Comparisons')
    ax.set_ylabel('Pair Quality ($PQ$)')
    ax.set_xlim(0, 0.10)
    ax.set_xticks(np.arange(0, 0.101, 0.02))
    ax.set_ylim(0, 0.12)
    ax.legend(loc='upper right', fontsize=8)

    # Bottom-left: F1* vs FracComp
    ax = axes[1, 0]
    ax.plot(fc, [r['F1_star'] for r in rows_asc], '-', label='SimHash (Ours)', color='#ff7f0e', linewidth=2.0)
    if msmp_asc:
        ax.plot(msmp_fc, [r['F1_star'] for r in msmp_asc], '--', label='MSMP+ (Benchmark)', color='#444444', linewidth=1.8)
    ax.set_xlabel('Fraction of Comparisons')
    ax.set_ylabel('$F_1^*$ Score')
    ax.set_xlim(0, 0.10)
    ax.set_xticks(np.arange(0, 0.101, 0.02))
    ax.set_ylim(0, 0.12)
    ax.legend(loc='upper right', fontsize=8)

    # Bottom-right: Final F1 vs FracComp
    ax = axes[1, 1]
    ax.plot(fc, [r['F1'] for r in rows_asc], '-', color='#2ca02c', linewidth=2.0, label='SimHash (Ours)')
    if msmp_asc:
        ax.plot(msmp_fc, [r['F1'] for r in msmp_asc], '--', color='#444444', linewidth=1.8, label='MSMP+ (Benchmark)')
    ax.scatter([0.05], [0.49], marker='*', s=130, color='#9467bd', zorder=5,
               label='MSMP+ Paper (5%, $F_1=0.49$)')
    ax.set_xlabel('Fraction of Comparisons')
    ax.set_ylabel('Final $F_1$ Score')
    ax.set_xlim(0, max(fc) * 1.03)
    all_f1 = [r['F1'] for r in rows_asc] + ([r['F1'] for r in msmp_asc] if msmp_asc else []) + [0.49]
    ax.set_ylim(max(0.0, min(all_f1) - 0.05), min(1.0, max(all_f1) + 0.06))
    ax.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'lsh_curves.pdf'))
    plt.savefig(os.path.join(out_dir, 'lsh_curves.png'))
    plt.close(fig)

if __name__ == '__main__':
    plot_from_csv('results', simhash_max_r=18, msmp_max_r=11)