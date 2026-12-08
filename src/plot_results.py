import os
import csv
import numpy as np
import matplotlib.pyplot as plt


def save_results(
    results: dict,
    band_configs: list,
    num_bits: int,
    out_dir: str = 'results',
    msmp_results: dict = None,
    msmp_thresholds: list = None,
):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for b in sorted(band_configs, reverse=True):
        m = results[b]
        rows.append({
            'b': b, 'r': num_bits // b,
            'frac_comp': np.mean([x['frac_comp'] for x in m]),
            'PQ': np.mean([x['PQ'] for x in m]),
            'PC': np.mean([x['PC'] for x in m]),
            'F1_star': np.mean([x['F1_star'] for x in m]),
            'F1': np.mean([x['F1'] for x in m]),
        })

    # Save SimHash CSV
    csv_path = os.path.join(out_dir, 'metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Save MSMP+ CSV if provided
    msmp_asc = []
    if msmp_results is not None and msmp_thresholds:
        msmp_rows = []
        for t in msmp_thresholds:
            m = msmp_results[t]
            msmp_rows.append({
                't': t,
                'b': int(round(np.mean([x['b'] for x in m]))),
                'r': int(round(np.mean([x['r'] for x in m]))),
                'frac_comp': np.mean([x['frac_comp'] for x in m]),
                'PQ': np.mean([x['PQ'] for x in m]),
                'PC': np.mean([x['PC'] for x in m]),
                'F1_star': np.mean([x['F1_star'] for x in m]),
                'F1': np.mean([x['F1'] for x in m]),
            })
        msmp_csv_path = os.path.join(out_dir, 'msmp_plus_metrics.csv')
        with open(msmp_csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=msmp_rows[0].keys())
            writer.writeheader()
            writer.writerows(msmp_rows)
        msmp_asc = sorted(msmp_rows, key=lambda x: x['frac_comp'])

    # Save LaTeX table
    tex_path = os.path.join(out_dir, 'table.tex')
    with open(tex_path, 'w') as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Average out-of-sample LSH blocking and duplicate detection results across 5 bootstraps ($K=240$ bits).}\n")
        f.write("\\label{tab:results}\n")
        f.write("\\begin{tabular}{rrccccc}\n\\hline\n")
        f.write("$b$ & $r$ & Frac. Comp. & $PQ$ & $PC$ & $F_1^*$ & $F_1$ \\\\\n\\hline\n")
        for r in rows:
            f.write(f"{r['b']} & {r['r']} & {r['frac_comp']:.4f} & {r['PQ']:.4f} & "
                    f"{r['PC']:.4f} & {r['F1_star']:.4f} & {r['F1']:.4f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    # Sort ascending by fraction of comparisons for clean line plots
    rows_asc = sorted(rows, key=lambda x: x['frac_comp'])
    fc = [r['frac_comp'] for r in rows_asc]
    msmp_fc = [r['frac_comp'] for r in msmp_asc]

    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3})
    fig = plt.figure(figsize=(9.5, 7.2), dpi=300)
    gs = fig.add_gridspec(2, 4)
    axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[1, 1:3]),
    ]

    # Panel 1: Pair Completeness vs FracComp
    axes[0].plot(fc, [r['PC'] for r in rows_asc], 'o-', label='SimHash (Ours)', color='#1f77b4', linewidth=2)
    if msmp_asc:
        axes[0].plot(msmp_fc, [r['PC'] for r in msmp_asc], 'D--', label='MSMP+ (Benchmark)', color='#444444', linewidth=1.8)
    axes[0].set_xlabel('Fraction of Comparisons')
    axes[0].set_ylabel('Pair Completeness ($PC$)')
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc='lower right', fontsize=8)

    # Panel 2: Pair Quality & F1* vs FracComp
    axes[1].plot(fc, [r['PQ'] for r in rows_asc], 'o-', label='SimHash $PQ$', color='#d62728')
    axes[1].plot(fc, [r['F1_star'] for r in rows_asc], 's-', label='SimHash $F_1^*$', color='#ff7f0e')
    if msmp_asc:
        axes[1].plot(msmp_fc, [r['PQ'] for r in msmp_asc], 'o--', label='MSMP+ $PQ$', color='#fb6a4a')
        axes[1].plot(msmp_fc, [r['F1_star'] for r in msmp_asc], 's--', label='MSMP+ $F_1^*$', color='#fdae6b')
    axes[1].set_xlabel('Fraction of Comparisons')
    axes[1].set_ylabel('Score')
    axes[1].legend(loc='upper right', fontsize=8)

    # Panel 3: Effectiveness-efficiency frontier
    axes[2].plot(fc, [r['F1'] for r in rows_asc], 's-', color='#2ca02c', linewidth=2, label='SimHash (Ours)')
    for r in rows_asc:
        axes[2].annotate(f"b={r['b']}", (r['frac_comp'], r['F1']),
                         textcoords="offset points", xytext=(0, 6), ha='center', fontsize=8)
    if msmp_asc:
        axes[2].plot(msmp_fc, [r['F1'] for r in msmp_asc], 'D--', color='#444444', linewidth=1.8, label='MSMP+ (Benchmark)')
    axes[2].scatter([0.05], [0.49], marker='*', s=120, color='#9467bd', zorder=5,
                    label='MSMP+ Paper (5%, $F_1=0.49$)')
    axes[2].set_xlabel('Fraction of Comparisons')
    axes[2].set_ylabel('Final $F_1$ Score')
    all_f1 = [r['F1'] for r in rows_asc] + ([r['F1'] for r in msmp_asc] if msmp_asc else []) + [0.49]
    y_min = max(0.0, min(all_f1) - 0.05) if all_f1 else 0.20
    y_max = min(1.0, max(all_f1) + 0.06) if all_f1 else 0.60
    axes[2].set_ylim(y_min, y_max)
    axes[2].legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'lsh_curves.pdf'))
    plt.savefig(os.path.join(out_dir, 'lsh_curves.png'))
    plt.close(fig)
    print(f"\nSaved metrics.csv, table.tex, and lsh_curves.pdf/.png to '{out_dir}/'")
