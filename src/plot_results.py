import os
import csv
import numpy as np
import matplotlib.pyplot as plt


def save_results(
    results: dict,
    band_row_configs: list,
    num_bits: int,
    out_dir: str = 'results',
    msmp_results: dict = None,
    msmp_thresholds: list = None,
):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for b, r in band_row_configs:
        m = results[(b, r)]
        rows.append({
            'b': b, 'r': r,
            'frac_comp': np.mean([x['frac_comp'] for x in m]),
            'PQ': np.mean([x['PQ'] for x in m]),
            'PC': np.mean([x['PC'] for x in m]),
            'F1_star': np.mean([x['F1_star'] for x in m]),
            'F1': np.mean([x['F1'] for x in m]),
        })

    rows_desc = sorted(rows, key=lambda x: x['frac_comp'], reverse=True)
    rows_asc = sorted(rows, key=lambda x: x['frac_comp'])

    with open(os.path.join(out_dir, 'metrics.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows_desc[0].keys())
        writer.writeheader()
        writer.writerows(rows_desc)

    msmp_asc = []
    if msmp_results is not None and msmp_thresholds:
        msmp_rows, seen_br = [], set()
        for t in msmp_thresholds:
            m = msmp_results[t]
            b_val = int(round(np.mean([x['b'] for x in m])))
            r_val = int(round(np.mean([x['r'] for x in m])))
            if (b_val, r_val) in seen_br:
                continue
            seen_br.add((b_val, r_val))
            msmp_rows.append({
                't': t, 'b': b_val, 'r': r_val,
                'frac_comp': np.mean([x['frac_comp'] for x in m]),
                'PQ': np.mean([x['PQ'] for x in m]),
                'PC': np.mean([x['PC'] for x in m]),
                'F1_star': np.mean([x['F1_star'] for x in m]),
                'F1': np.mean([x['F1'] for x in m]),
            })
        with open(os.path.join(out_dir, 'msmp_plus_metrics.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=msmp_rows[0].keys())
            writer.writeheader()
            writer.writerows(msmp_rows)
        msmp_asc = sorted(msmp_rows, key=lambda x: x['frac_comp'])

    table_idx = np.linspace(0, len(rows_desc) - 1, min(8, len(rows_desc)), dtype=int)
    with open(os.path.join(out_dir, 'table.tex'), 'w') as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write(f"\\caption{{Representative out-of-sample LSH blocking and duplicate detection results across 5 bootstraps ($K={num_bits}$ bits, {len(rows_desc)} evaluated $(b, r)$ pairs).}}\n")
        f.write("\\label{tab:results}\n")
        f.write("\\begin{tabular}{rrccccc}\n\\hline\n")
        f.write("$b$ & $r$ & Frac. Comp. & $PQ$ & $PC$ & $F_1^*$ & $F_1$ \\\\\n\\hline\n")
        for idx in table_idx:
            r = rows_desc[idx]
            f.write(f"{r['b']} & {r['r']} & {r['frac_comp']:.4f} & {r['PQ']:.4f} & "
                    f"{r['PC']:.4f} & {r['F1_star']:.4f} & {r['F1']:.4f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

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

    # Top-right: Pair Quality vs FracComp (0 to 0.2, step 0.02; y: 0 to 0.2)
    ax = axes[0, 1]
    ax.plot(fc, [r['PQ'] for r in rows_asc], '-', label='SimHash (Ours)', color='#d62728', linewidth=2.0)
    if msmp_asc:
        ax.plot(msmp_fc, [r['PQ'] for r in msmp_asc], '--', label='MSMP+ (Benchmark)', color='#444444', linewidth=1.8)
    ax.set_xlabel('Fraction of Comparisons')
    ax.set_ylabel('Pair Quality ($PQ$)')
    ax.set_xlim(0, 0.2)
    ax.set_xticks(np.arange(0, 0.201, 0.02))
    ax.set_ylim(0, 0.2)
    ax.tick_params(axis='x', labelsize=8)
    ax.legend(loc='upper right', fontsize=8)

    # Bottom-left: F1* vs FracComp (0 to 0.2, step 0.02; y: 0 to 0.2)
    ax = axes[1, 0]
    ax.plot(fc, [r['F1_star'] for r in rows_asc], '-', label='SimHash (Ours)', color='#ff7f0e', linewidth=2.0)
    if msmp_asc:
        ax.plot(msmp_fc, [r['F1_star'] for r in msmp_asc], '--', label='MSMP+ (Benchmark)', color='#444444', linewidth=1.8)
    ax.set_xlabel('Fraction of Comparisons')
    ax.set_ylabel('Blocking Harmonic Mean ($F_1^*$)')
    ax.set_xlim(0, 0.2)
    ax.set_xticks(np.arange(0, 0.201, 0.02))
    ax.set_ylim(0, 0.2)
    ax.tick_params(axis='x', labelsize=8)
    ax.legend(loc='upper right', fontsize=8)

    # Bottom-right: Effectiveness-efficiency frontier (Final F1)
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
    print(f"\nSaved metrics.csv, table.tex, and lsh_curves.pdf/.png to '{out_dir}/'")