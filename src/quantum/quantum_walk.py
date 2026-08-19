"""
Phase 2 — Quantum Walk: Training Loop and Rolling Window Orchestration

This module bridges Phase 1 (classical PMFG extraction) with Phase 2
(quantum walk training). It handles:
  1. PMFG mask extraction from Phase 1 outputs
  2. Single-window quantum walker training (warm-started, micro-batched)
  3. Rolling window analysis across the full dataset
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import optax

# Add the project root to sys.path for absolute imports
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Phase 1 imports (data processing)
from src.data_processing.rmt_filter import empirical_correlation, mp_denoise
from src.data_processing.pmfg_graph import build_pmfg

# Phase 2 imports (quantum engine)
from src.quantum.quantum_engine import (
    N_ASSETS, forward_pass, loss_fn, contrastive_margin_loss,
    MARGIN_HIGH, MARGIN_LOW,
)

# Diagnostic logger (optional — zero overhead when disabled)
from src.quantum.training_logger import TrainingLogger


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

QUANTUM_CFG = dict(
    LEARNING_RATE   = 0.01,       # Adam learning rate
    TRAIN_STEPS     = 20,         # Micro-batch steps per window (10-25 range)
    THETA_INIT_SCALE= 0.1,       # Initial weight scale for cold-start
    EARLY_STOP_EPS  = 1e-4,       # Early stopping threshold for loss
    MARGIN_HIGH     = MARGIN_HIGH,
    MARGIN_LOW      = MARGIN_LOW,
    VERBOSE         = True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  1. PMFG MASK EXTRACTION (PHASE 1 → PHASE 2 BRIDGE)
# ══════════════════════════════════════════════════════════════════════════════

def extract_pmfg_mask(log_returns_window: np.ndarray,
                      Q: float) -> jnp.ndarray:
    """
    Extract the binary PMFG adjacency mask from a window of log returns.

    This is the non-differentiable bridge from Phase 1 to Phase 2.
    The PMFG topology is computed once and frozen — only the continuous
    edge weights (Θ) are trained by the quantum engine.

    Pipeline:
      1. Compute empirical correlation matrix
      2. Apply Marchenko-Pastur denoising
      3. Build PMFG via greedy planarity algorithm
      4. Extract binary adjacency matrix

    Parameters
    ----------
    log_returns_window : (T_window, N) array of log returns
    Q                  : ratio T_window / N

    Returns
    -------
    pmfg_mask : (N, N) binary JAX array (1 = edge exists, 0 = no edge)
    """
    # Phase 1 pipeline: correlation → denoise → PMFG
    C_emp = empirical_correlation(log_returns_window)
    C_clean, _ = mp_denoise(C_emp, Q)
    G = build_pmfg(C_clean, verbose=False)

    # Extract binary adjacency matrix from NetworkX graph
    N = log_returns_window.shape[1]
    adj = np.zeros((N, N), dtype=np.float32)
    for i, j in G.edges():
        adj[i, j] = 1.0
        adj[j, i] = 1.0

    return jnp.array(adj)


# ══════════════════════════════════════════════════════════════════════════════
#  2. SINGLE-WINDOW QUANTUM WALKER TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_quantum_walker(
    pmfg_mask: jnp.ndarray,
    label: float,
    theta_init: jnp.ndarray = None,
    rng_key: jax.random.PRNGKey = None,
    cfg: dict = None,
    logger: TrainingLogger = None,
    theta_prev: jnp.ndarray = None,
) -> dict:
    """
    Train the quantum walker on a single rolling window.

    Uses warm-started Θ (from the previous window) and runs 10-25
    micro-batched gradient descent steps with Adam optimizer.

    The model learns to adjust edge weights so that:
      - Healthy windows → low Shannon entropy (walker trapped in sectors)
      - Crash windows   → high Shannon entropy (walker spreads globally)

    Parameters
    ----------
    pmfg_mask   : (N, N) frozen binary PMFG adjacency mask
    label       : float, 0.0 = healthy, 1.0 = crash
    theta_init  : (N, N) warm-started weight matrix (None → cold start)
    rng_key     : JAX random key for initialization
    cfg         : configuration dict (defaults to QUANTUM_CFG)

    Returns
    -------
    result : dict with keys:
        'theta'      : (N, N) trained weight matrix (for warm-start)
        'tau_q'      : scalar, final quantum mixing time proxy
        'loss'       : scalar, final loss value
        'train_steps': int, actual steps taken (may early-stop)
    """
    if cfg is None:
        cfg = QUANTUM_CFG
    if rng_key is None:
        rng_key = jax.random.PRNGKey(42)

    # -- Initialize Theta --------------------------------------------------
    # Derive N from pmfg_mask — data may have fewer than N_ASSETS stocks
    N = pmfg_mask.shape[0]
    if theta_init is None:
        # Cold start: small random normal initialization
        theta = jax.random.normal(rng_key, (N, N)) * cfg["THETA_INIT_SCALE"]
    else:
        # Warm start: use trained weights from previous window
        theta = theta_init

    label_jnp = jnp.array(label, dtype=jnp.float32)

    # -- Set up optimizer --------------------------------------------------
    optimizer = optax.adam(learning_rate=cfg["LEARNING_RATE"])
    opt_state = optimizer.init(theta)

    # Extract walk_steps as a plain Python int (static for JIT tracing)
    walk_steps = int(cfg.get("walk_steps", 1))

    # -- JIT-compiled training step ----------------------------------------
    # value_and_grad computes loss AND gradient in a single pass
    # (avoids redundant forward pass that was doubling compute time)
    val_and_grad_fn = jax.value_and_grad(loss_fn, argnums=0)

    @jax.jit
    def train_step(theta, opt_state, pmfg_mask, label):
        loss_val, grads = val_and_grad_fn(theta, pmfg_mask, label, walk_steps)
        updates, new_opt_state = optimizer.update(grads, opt_state, theta)
        new_theta = optax.apply_updates(theta, updates)
        return new_theta, new_opt_state, loss_val

    # -- Training loop (micro-batched) -------------------------------------
    n_steps   = cfg["TRAIN_STEPS"]
    final_loss = 0.0
    actual_steps = 0
    prev_loss    = float("inf")

    for step in range(n_steps):
        theta, opt_state, current_loss = train_step(
            theta, opt_state, pmfg_mask, label_jnp
        )
        final_loss   = float(current_loss)
        actual_steps = step + 1

        # -- Diagnostic logging -------------------------------------------
        if logger is not None and logger.enabled:
            # Compute grad norm for logging (cheap: one extra pass)
            _, grads = jax.value_and_grad(loss_fn, argnums=0)(
                theta, pmfg_mask, label_jnp, walk_steps
            )
            grad_norm = float(jnp.sqrt(jnp.sum(grads ** 2)))
            tau_q_mid = float(forward_pass(theta, pmfg_mask, walk_steps=walk_steps))
            logger.log_step(
                step=step,
                loss=final_loss,
                grad_norm=grad_norm,
                theta=theta,
                tau_q=tau_q_mid,
            )

        # Early stopping: if loss is negligible, stop
        if final_loss < float(cfg["EARLY_STOP_EPS"]):
            break
        prev_loss = final_loss

    # -- Final forward pass for tau_q --------------------------------------
    tau_q = float(forward_pass(theta, pmfg_mask, walk_steps=walk_steps))

    # -- Finalize logger ---------------------------------------------------
    if logger is not None:
        logger.finalize(theta_final=theta, theta_prev=theta_prev)
        logger.save()

    return dict(
        theta       = theta,
        tau_q       = tau_q,
        loss        = final_loss,
        train_steps = actual_steps,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  3. ROLLING WINDOW QUANTUM ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def rolling_quantum_analysis(
    log_ret: pd.DataFrame,
    crash_labels: pd.Series,
    T_window: int = 252,
    step: int = 21,
    cfg: dict = None,
    warm_start: bool = True,
    config_name: str = "default",
    log_steps: bool = False,
) -> pd.DataFrame:
    """
    Run the quantum walker across all rolling windows with warm-started Θ.

    For each window:
      1. Extract the PMFG binary mask (Phase 1, non-differentiable)
      2. Look up the crash label for that window's end date
      3. Train the quantum walker (10-25 micro-batched steps)
      4. Record τ_q, loss, and training metadata
      5. Pass trained Θ to the next window (warm-start)

    Parameters
    ----------
    log_ret      : (T, N) DataFrame of log returns
    crash_labels : Series with binary crash labels (0/1)
    T_window     : int, rolling window size (default: 252 trading days)
    step         : int, step size between windows (default: 21 days)
    cfg          : dict, quantum configuration

    Returns
    -------
    results : DataFrame with quantum mixing times and metadata
    """
    if cfg is None:
        cfg = QUANTUM_CFG

    T_total, N = log_ret.shape
    Q = T_window / N
    dates = log_ret.index
    ret_arr = log_ret.values.astype(np.float64)

    n_windows = (T_total - T_window) // step + 1

    sep = "─" * 62
    print(f"\n{sep}")
    print(f"  Quantum Walker — Rolling Window Analysis")
    print(f"  N={N}  T_window={T_window}  Q={Q:.4f}")
    print(f"  Total windows: {n_windows} (step={step} days)")
    print(f"  Training: {cfg['TRAIN_STEPS']} steps/window, "
          f"lr={cfg['LEARNING_RATE']}, warm-start={warm_start}")
    print(f"{sep}")

    # ── Initialize warm-start state ──────────────────────────────────────
    theta_current = None  # First window uses cold start
    rng_key = jax.random.PRNGKey(0)

    records = []
    t_all = time.time()

    for i, t_end in enumerate(range(T_window, T_total, step)):
        t_start = t_end - T_window
        R = ret_arr[t_start:t_end]
        date_end = dates[t_end - 1]
        date_start = dates[t_start]

        wt0 = time.time()

        # ── Step 1: Extract PMFG mask (Phase 1 bridge) ──────────────────
        pmfg_mask = extract_pmfg_mask(R, Q)

        # ── Step 2: Look up crash label ─────────────────────────────────
        # Find the closest date in crash_labels
        if date_end in crash_labels.index:
            label = float(crash_labels.loc[date_end])
        else:
            # Find nearest date
            idx_pos = crash_labels.index.get_indexer([date_end], method="nearest")[0]
            label = float(crash_labels.iloc[idx_pos])

        # ── Step 3: Train quantum walker ────────────────────────────────
        rng_key, subkey = jax.random.split(rng_key)
        
        logger = TrainingLogger(
            config_name=config_name,
            window_id=i,
            window_date=date_end.strftime("%Y-%m-%d"),
            label=int(label),
            enabled=log_steps
        )
        
        # Determine initialization based on warm_start flag
        theta_init = theta_current if warm_start else None
        
        result = train_quantum_walker(
            pmfg_mask=pmfg_mask,
            label=label,
            theta_init=theta_init,
            rng_key=subkey,
            cfg=cfg,
            logger=logger,
            theta_prev=theta_current,
        )

        # ── Step 4: Warm-start for next window ─────────────────────────
        theta_current = result["theta"]

        window_time = time.time() - wt0

        records.append(dict(
            date         = date_end,
            window_start = date_start,
            tau_q        = result["tau_q"],
            loss         = result["loss"],
            train_steps  = result["train_steps"],
            label        = int(label),
            window_time_s= window_time,
        ))

        # ── Progress logging ────────────────────────────────────────────
        done = len(records)
        if done == 1 or done % 5 == 0 or done == n_windows:
            elapsed = time.time() - t_all
            eta = elapsed / done * (n_windows - done) if done > 0 else 0
            print(
                f"  [{done:3d}/{n_windows}] {date_end.date()}"
                f"  τ_q={result['tau_q']:.4f}"
                f"  loss={result['loss']:.6f}"
                f"  steps={result['train_steps']}"
                f"  label={int(label)}"
                f"  time={window_time:.1f}s"
                f"  ETA={eta:.0f}s"
            )

    # ── Build results DataFrame ──────────────────────────────────────────
    df = pd.DataFrame(records).set_index("date")

    total = time.time() - t_all
    print(f"\n  Complete — {len(df)} windows in {total:.1f}s "
          f"({total/60:.1f} min)")
    print(f"  Mean τ_q: {df['tau_q'].mean():.4f} ± {df['tau_q'].std():.4f}")
    print(f"  Mean window time: {df['window_time_s'].mean():.1f}s\n")

    return df
