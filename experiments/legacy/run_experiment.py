"""
Experiment Runner CLI

Executes ablation experiments defined in configs/experiments.yaml.
Handles looping over hyperparameters, orchestrating the rolling window
quantum walk pipeline, and aggregating benchmark results.

Usage:
  python experiments/legacy/run_experiment.py --ablation train_steps
  python experiments/legacy/run_experiment.py --single --config optimal
"""

import os
import sys
import yaml
import argparse
import pandas as pd
import jax

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.quantum.quantum_walk import rolling_quantum_analysis, QUANTUM_CFG
from src.classical.baseline_metrics import compute_benchmarks
from src.quantum.training_logger import TrainingLogger
from src.classical.threshold import THRESHOLD_METHODS

def load_config_yaml():
    path = os.path.join(PROJECT_ROOT, "configs", "experiments.yaml")
    with open(path, "r") as f:
        return yaml.safe_load(f)

def resolve_config(yaml_data: dict, config_name: str) -> dict:
    """Recursively resolve inherited configs."""
    cfg = yaml_data.get(config_name)
    if not cfg:
        raise ValueError(f"Config '{config_name}' not found in experiments.yaml")
    
    if "inherit" in cfg:
        parent_name = cfg["inherit"]
        resolved = resolve_config(yaml_data, parent_name)
        
        # Merge, allowing child to override parent
        for k, v in cfg.items():
            if k != "inherit":
                resolved[k] = v
        return resolved
    return dict(cfg)

def run_single_variant(variant_name: str, cfg: dict):
    """Run the quantum rolling window pipeline for a single config dict."""
    print(f"\n{'='*60}")
    print(f" RUNNING VARIANT: {variant_name}")
    print(f"{'='*60}")

    # Set up random seeds
    seed = cfg.get("seed", 42)
    import numpy as np
    np.random.seed(seed)
    
    # Map to QUANTUM_CFG format
    q_cfg = dict(QUANTUM_CFG)
    if "learning_rate" in cfg:
        q_cfg["LEARNING_RATE"] = cfg["learning_rate"]
    if "train_steps" in cfg:
        q_cfg["TRAIN_STEPS"] = cfg["train_steps"]
    if "theta_init_scale" in cfg:
        q_cfg["THETA_INIT_SCALE"] = cfg["theta_init_scale"]
    if "early_stop_eps" in cfg:
        q_cfg["EARLY_STOP_EPS"] = cfg["early_stop_eps"]
    q_cfg["walk_steps"] = int(cfg.get("walk_steps", 1))
    
    # Enable/disable logger
    log_steps = cfg.get("log_steps", True)
    
    # Load raw data
    data_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_log_returns.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Run Phase 1 first. {data_path} missing.")
    log_ret = pd.read_csv(data_path, index_col=0, parse_dates=True)
    
    spx_path = os.path.join(PROJECT_ROOT, "data", "processed", "clean_nifty_index.csv")
    spx = pd.read_csv(spx_path, index_col=0, parse_dates=True).squeeze()

    from src.classical.baseline_metrics import identify_crash_periods
    crash_labels = identify_crash_periods(spx)

    # Clear old logs for this variant
    TrainingLogger.clear(variant_name)

    # Run pipeline
    results = rolling_quantum_analysis(
        log_ret=log_ret,
        crash_labels=crash_labels,
        T_window=cfg.get("T_window", 252),
        step=cfg.get("step_days", 21),
        cfg=q_cfg,
        warm_start=cfg.get("warm_start", True),
        config_name=variant_name,
        log_steps=log_steps
    )
    
    # Benchmarks
    bench = compute_benchmarks(
        results,
        spx,
        mixing_time_col="tau_q",
        model_name=variant_name,
        direction="above",
        threshold_method=cfg.get("threshold_method", "percentile_85")
    )
    
    return results, bench

def generate_variants(ablation_cfg: dict) -> list:
    """Generate a list of (variant_name, config_dict) from a vary block."""
    if "vary" not in ablation_cfg:
        return [("default", ablation_cfg)]
        
    vary_block = ablation_cfg["vary"]
    keys = list(vary_block.keys())
    
    if len(keys) > 1:
        raise NotImplementedError("Only 1D ablations currently supported via 'vary'")
        
    key = keys[0]
    values = vary_block[key]
    
    variants = []
    for val in values:
        v_cfg = dict(ablation_cfg)
        v_cfg[key] = val
        del v_cfg["vary"]
        variant_name = f"{key}_{val}"
        variants.append((variant_name, v_cfg))
        
    return variants

def run_ablation(ablation_name: str):
    """Run an entire ablation study (multiple variants)."""
    yaml_data = load_config_yaml()
    ablation_cfg = resolve_config(yaml_data, ablation_name)
    variants = generate_variants(ablation_cfg)
    
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "experiments", ablation_name)
    os.makedirs(out_dir, exist_ok=True)
    
    all_benchmarks = []
    
    for v_name, v_cfg in variants:
        v_full_name = f"{ablation_name}__{v_name}"
        try:
            results, bench = run_single_variant(v_full_name, v_cfg)
            
            # Save raw results
            res_path = os.path.join(out_dir, f"results_{v_name}.csv")
            results.to_csv(res_path)
            
            all_benchmarks.append(bench)
            
            # Save partial summary so we don't lose data if it crashes
            sum_path = os.path.join(out_dir, "summary.csv")
            pd.DataFrame(all_benchmarks).to_csv(sum_path, index=False)
            
        except Exception as e:
            print(f"Error running {v_full_name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n✅ Ablation '{ablation_name}' complete.")
    print(f"Results saved to: {out_dir}/summary.csv")
    
    sum_df = pd.DataFrame(all_benchmarks)
    print("\nSummary:")
    print(sum_df[['model', 'precision', 'recall', 'f1', 'auc_roc']])

def main():
    parser = argparse.ArgumentParser(description="Quantum Walker Experiment Runner")
    parser.add_argument("--ablation", type=str, help="Name of ablation config to run (e.g., ablation_train_steps)")
    parser.add_argument("--single", action="store_true", help="Run a single config instead of an ablation")
    parser.add_argument("--config", type=str, default="optimal", help="Config name if --single is used")
    args = parser.parse_args()

    if args.ablation:
        run_ablation(args.ablation)
    elif args.single:
        yaml_data = load_config_yaml()
        cfg = resolve_config(yaml_data, args.config)
        out_dir = os.path.join(PROJECT_ROOT, "outputs", args.config)
        os.makedirs(out_dir, exist_ok=True)
        
        results, bench = run_single_variant(args.config, cfg)
        results.to_csv(os.path.join(out_dir, "results.csv"))
        pd.DataFrame([bench]).to_csv(os.path.join(out_dir, "benchmark.csv"), index=False)
        print(f"\n✅ Single run '{args.config}' complete.")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
