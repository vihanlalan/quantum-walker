"""
Training Logger — Per-Step Diagnostic Recording

Records gradient norms, theta drift, loss curves, and tau_q evolution
during quantum walker training. Essential for:
  - Fig 7: Gradient norm trajectory (barren plateau check)
  - Fig 8: Theta stability heatmap (warm-start analysis)
  - Training budget ablation (convergence curves per K)

Usage:
    logger = TrainingLogger(config_name="train_steps_75", window_id=42)
    logger.log_step(step=0, loss=2.71, grad_norm=0.0044, theta=theta, tau_q=3.88)
    logger.log_step(...)
    logger.finalize(theta_prev=theta_from_last_window)
    logger.save()

    # After all windows:
    df = TrainingLogger.load_all("train_steps_75")
"""

import os
import time
import numpy as np
import pandas as pd

# Project root
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
LOG_DIR      = os.path.join(PROJECT_ROOT, "outputs", "logs")


class TrainingLogger:
    """
    Lightweight per-window, per-step training diagnostic recorder.

    Each instance handles one rolling window. After all windows are
    processed, use TrainingLogger.load_all() to aggregate across windows.
    """

    def __init__(self,
                 config_name: str,
                 window_id: int,
                 window_date: str = "",
                 label: int = 0,
                 enabled: bool = True):
        """
        Parameters
        ----------
        config_name : str
            Experiment identifier (e.g. "train_steps_075", "walk_depth_2")
        window_id   : int
            Rolling window index (0-based)
        window_date : str
            End date of the window for labeling (e.g. "2020-03-20")
        label       : int
            Crash label for this window (0 or 1)
        enabled     : bool
            If False, all logging is a no-op (zero overhead in production)
        """
        self.config_name = config_name
        self.window_id   = window_id
        self.window_date = window_date
        self.label       = label
        self.enabled     = enabled

        self._step_records  = []   # per-step rows
        self._window_record = {}   # one row per window (finalized)
        self._theta_prev    = None # theta from previous window (warm-start)
        self._t0            = time.time()

    # -----------------------------------------------------------------------
    #  Per-step logging
    # -----------------------------------------------------------------------

    def log_step(self,
                 step: int,
                 loss: float,
                 grad_norm: float,
                 theta,
                 tau_q: float):
        """
        Record diagnostics for a single optimizer step.

        Parameters
        ----------
        step      : int, current training step (0-indexed)
        loss      : float, scalar contrastive margin loss
        grad_norm : float, ||∇L||_2 (L2 norm of gradient matrix)
        theta     : JAX or numpy array (N, N) weight matrix
        tau_q     : float, current quantum mixing time proxy
        """
        if not self.enabled:
            return

        theta_np  = np.array(theta)
        theta_norm = float(np.sqrt(np.sum(theta_np ** 2)))

        self._step_records.append({
            "config"      : self.config_name,
            "window_id"   : self.window_id,
            "window_date" : self.window_date,
            "label"       : self.label,
            "step"        : step,
            "loss"        : float(loss),
            "grad_norm"   : float(grad_norm),
            "theta_norm"  : theta_norm,
            "tau_q"       : float(tau_q),
        })

    # -----------------------------------------------------------------------
    #  Per-window finalization
    # -----------------------------------------------------------------------

    def finalize(self, theta_final, theta_prev=None):
        """
        Compute window-level summary statistics after training is complete.

        Parameters
        ----------
        theta_final : JAX or numpy array (N, N) — final trained weights
        theta_prev  : JAX or numpy array (N, N) — weights from PREVIOUS window
                      (for warm-start drift measurement). None for first window.
        """
        if not self.enabled:
            return

        theta_np = np.array(theta_final)

        # Theta drift: how much did Theta change from last window's starting point?
        if theta_prev is not None:
            prev_np   = np.array(theta_prev)
            theta_drift = float(np.sqrt(np.sum((theta_np - prev_np) ** 2)))
        else:
            theta_drift = float("nan")

        # Aggregate step-level stats
        if self._step_records:
            steps_df    = pd.DataFrame(self._step_records)
            initial_loss= float(steps_df["loss"].iloc[0])
            final_loss  = float(steps_df["loss"].iloc[-1])
            max_grad    = float(steps_df["grad_norm"].max())
            mean_grad   = float(steps_df["grad_norm"].mean())
            n_steps     = len(steps_df)
            converged   = bool(final_loss < 1e-4)
        else:
            initial_loss = final_loss = max_grad = mean_grad = float("nan")
            n_steps = 0
            converged = False

        self._window_record = {
            "config"        : self.config_name,
            "window_id"     : self.window_id,
            "window_date"   : self.window_date,
            "label"         : self.label,
            "n_steps"       : n_steps,
            "initial_loss"  : initial_loss,
            "final_loss"    : final_loss,
            "loss_reduction": initial_loss - final_loss,
            "max_grad_norm" : max_grad,
            "mean_grad_norm": mean_grad,
            "theta_drift"   : theta_drift,
            "theta_norm"    : float(np.sqrt(np.sum(theta_np ** 2))),
            "converged"     : converged,
            "wall_time_s"   : time.time() - self._t0,
        }

    # -----------------------------------------------------------------------
    #  Saving
    # -----------------------------------------------------------------------

    def save(self):
        """Write step records and window record to CSV files."""
        if not self.enabled:
            return

        config_dir = os.path.join(LOG_DIR, self.config_name)
        os.makedirs(config_dir, exist_ok=True)

        # Per-step CSV (append mode so multiple windows accumulate)
        steps_path = os.path.join(config_dir, "steps.csv")
        if self._step_records:
            steps_df = pd.DataFrame(self._step_records)
            write_header = not os.path.exists(steps_path)
            steps_df.to_csv(steps_path, mode="a", header=write_header,
                            index=False)

        # Per-window CSV (append mode)
        windows_path = os.path.join(config_dir, "windows.csv")
        if self._window_record:
            win_df = pd.DataFrame([self._window_record])
            write_header = not os.path.exists(windows_path)
            win_df.to_csv(windows_path, mode="a", header=write_header,
                          index=False)

    # -----------------------------------------------------------------------
    #  Loading & aggregation
    # -----------------------------------------------------------------------

    @staticmethod
    def load_steps(config_name: str) -> pd.DataFrame:
        """Load all per-step records for a given config."""
        path = os.path.join(LOG_DIR, config_name, "steps.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No step log found at {path}")
        return pd.read_csv(path)

    @staticmethod
    def load_windows(config_name: str) -> pd.DataFrame:
        """Load all per-window summary records for a given config."""
        path = os.path.join(LOG_DIR, config_name, "windows.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No window log found at {path}")
        return pd.read_csv(path)

    @staticmethod
    def load_all_configs(base_dir: str = None) -> pd.DataFrame:
        """
        Load window-level summaries from all configs in the log directory.
        Returns a combined DataFrame with a 'config' column for groupby analysis.
        """
        base_dir = base_dir or LOG_DIR
        frames = []
        if not os.path.isdir(base_dir):
            return pd.DataFrame()

        for config_name in os.listdir(base_dir):
            path = os.path.join(base_dir, config_name, "windows.csv")
            if os.path.exists(path):
                df = pd.read_csv(path)
                frames.append(df)

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # -----------------------------------------------------------------------
    #  Convenience: clear logs for a config (before re-running)
    # -----------------------------------------------------------------------

    @staticmethod
    def clear(config_name: str):
        """Delete existing logs for a config (call before re-running a config)."""
        config_dir = os.path.join(LOG_DIR, config_name)
        for fname in ["steps.csv", "windows.csv"]:
            path = os.path.join(config_dir, fname)
            if os.path.exists(path):
                os.remove(path)
                print(f"  [Logger] Cleared {path}")

    def __repr__(self):
        return (f"TrainingLogger(config={self.config_name!r}, "
                f"window={self.window_id}, date={self.window_date!r})")
