"""
Experiment 07 — Universe Size Sensitivity (N = 20, 30, 47)

Tests robustness of the quantum walk signal to the number of assets in
the universe. Key paper claim: the model scales with only O(log N) qubit
overhead as N increases.

  N=20 → 5 qubits per register (DIM=32) → 1024-dim Hilbert space
  N=30 → 5 qubits per register (DIM=32) → 1024-dim Hilbert space
  N=47 → 6 qubits per register (DIM=64) → 4096-dim Hilbert space (current)

Since our data has 47 actual stocks (Nifty 50 after cleaning), we simulate
smaller universes by slicing the first N columns of the log returns matrix.
This ensures the PMFG is computed on only the first N assets.

Expected output:
  outputs/experiments/ablation_universe_size/summary.csv
"""

import os
import sys
import yaml
import pandas as pd

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.legacy.run_experiment import load_config_yaml, resolve_config, run_single_variant


def run_universe_ablation():
    """Custom runner — slices log_ret to first N columns before each variant."""
    yaml_data = load_config_yaml()
    ablation_cfg = resolve_config(yaml_data, "ablation_universe_size")
    n_assets_list = ablation_cfg["vary"]["n_assets"]

    out_dir = os.path.join(PROJECT_ROOT, "outputs", "experiments", "ablation_universe_size")
    os.makedirs(out_dir, exist_ok=True)

    # Load the full log returns matrix once
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_log_returns.csv")
    log_ret_full = pd.read_csv(data_path, index_col=0, parse_dates=True)

    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()

    all_benchmarks = []

    for n in n_assets_list:
        variant_name = f"ablation_universe_size__n_assets_{n}"
        print(f"\n{'='*60}")
        print(f"  Universe size: N={n} assets")
        n_qubits = max(1, (n - 1).bit_length())   # ceil(log2(n))
        hilbert = (2 ** n_qubits) ** 2
        print(f"  Qubits per register: {n_qubits}  |  Hilbert dim: {hilbert}")
        print(f"{'='*60}")

        # Slice to first N assets
        log_ret_sliced = log_ret_full.iloc[:, :n]
        print(f"  Using columns: {list(log_ret_sliced.columns[:3])} ... ({n} total)")

        # Build variant config (no walk_steps override — uses base default=1)
        v_cfg = dict(ablation_cfg)
        v_cfg.pop("vary", None)
        v_cfg["n_assets"] = n

        # Temporarily monkey-patch the data so run_single_variant uses our slice
        # We do this by writing to a temp CSV and adjusting the path in cfg
        tmp_data_path = os.path.join(out_dir, f"_tmp_log_ret_n{n}.csv")
        log_ret_sliced.to_csv(tmp_data_path)

        # Inject the temp data path override into cfg
        v_cfg["_data_override"] = tmp_data_path

        try:
            results, bench = _run_universe_variant(variant_name, v_cfg, spx)
            res_path = os.path.join(out_dir, f"results_n_assets_{n}.csv")
            results.to_csv(res_path)
            all_benchmarks.append(bench)

            sum_path = os.path.join(out_dir, "summary.csv")
            pd.DataFrame(all_benchmarks).to_csv(sum_path, index=False)
            print(f"\n  ✅ N={n} complete. F1={bench.get('f1', 0):.4f}  AUC={bench.get('auc_roc', 0):.4f}")

        except Exception as e:
            print(f"  ❌ Error for N={n}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if os.path.exists(tmp_data_path):
                os.remove(tmp_data_path)

    print(f"\n✅ Universe size ablation complete.")
    sum_df = pd.DataFrame(all_benchmarks)
    if not sum_df.empty:
        print("\nSummary:")
        print(sum_df[["model", "precision", "recall", "f1", "auc_roc"]].to_string(index=False))


def _run_universe_variant(variant_name, cfg, spx):
    """Run quantum pipeline on a universe-size-sliced log returns matrix."""
    import numpy as np
    import jax
    from src.quantum.quantum_walk import rolling_quantum_analysis, QUANTUM_CFG
    from src.classical.baseline_metrics import compute_benchmarks, identify_crash_periods
    from src.quantum.training_logger import TrainingLogger

    seed = cfg.get("seed", 42)
    np.random.seed(seed)

    q_cfg = dict(QUANTUM_CFG)
    if "learning_rate" in cfg:
        q_cfg["LEARNING_RATE"] = cfg["learning_rate"]
    if "train_steps" in cfg:
        q_cfg["TRAIN_STEPS"] = cfg["train_steps"]
    if "early_stop_eps" in cfg:
        q_cfg["EARLY_STOP_EPS"] = cfg["early_stop_eps"]
    q_cfg["walk_steps"] = int(cfg.get("walk_steps", 1))

    data_path = cfg["_data_override"]
    log_ret = pd.read_csv(data_path, index_col=0, parse_dates=True)
    crash_labels = identify_crash_periods(spx)

    TrainingLogger.clear(variant_name)

    results = rolling_quantum_analysis(
        log_ret=log_ret,
        crash_labels=crash_labels,
        T_window=cfg.get("T_window", 252),
        step=cfg.get("step_days", 21),
        cfg=q_cfg,
        warm_start=cfg.get("warm_start", True),
        config_name=variant_name,
        log_steps=cfg.get("log_steps", False),
    )

    bench = compute_benchmarks(
        results,
        spx,
        mixing_time_col="tau_q",
        model_name=variant_name,
        direction="above",
        threshold_method=cfg.get("threshold_method", "percentile_85"),
    )

    return results, bench


if __name__ == "__main__":
    print("=" * 60)
    print("  Experiment 07 — Universe Size Sensitivity")
    print("  Vary: N in {20, 30, 47}")
    print("  Fix:  train_steps=5, lr=0.005")
    print("  Hypothesis: signal quality scales with N; qubits grow O(log N)")
    print("=" * 60)
    run_universe_ablation()
