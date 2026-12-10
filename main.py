import time
import numpy as np
from src.preprocess import load_dataset
from src.evaluate import (
    generate_simhash_configs,
    run_bootstrap_experiment,
    run_msmp_plus_bootstrap_experiment,
)
from src.plot_results import save_results

if __name__ == '__main__':
    t0 = time.perf_counter()
    products = load_dataset('data/TVs-all-merged.json', title_weight=3)
    print(f"Loaded {len(products)} products in {time.perf_counter() - t0:.2f}s.")

    num_bits = 256
    band_row_configs = generate_simhash_configs(num_bits=num_bits, max_r=41)
    results = run_bootstrap_experiment(
        products, n_bootstraps=5, num_bits=num_bits, band_row_configs=band_row_configs
    )

    msmp_thresholds = np.round(np.linspace(0.05, 0.75, 45), 4).tolist()
    msmp_results = run_msmp_plus_bootstrap_experiment(
        products, n_bootstraps=5, target_thresholds=msmp_thresholds
    )

    save_results(
        results,
        band_row_configs,
        num_bits,
        out_dir='results',
        msmp_results=msmp_results,
        msmp_thresholds=msmp_thresholds,
    )