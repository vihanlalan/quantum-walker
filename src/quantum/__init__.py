"""
quantum — Phase 2 Quantum Szegedy Walker

Architecture:
    Theta (NxN trainable weights)
        -> theta_to_transition_matrix  (softmax + PMFG mask)
        -> prepare_state_vector        (embed NxN into 64x64, sqrt, L2-norm)
        -> quantum_walk_step           (SWAP registers + R_global reflection)
        -> measure_register_a          (partial trace -> 64-dim probs)
        -> compute_tau_q               (Shannon entropy of asset marginals)
        -> contrastive_margin_loss     (pushes tau_q low/high for healthy/crash)
    Gradient: jax.value_and_grad(loss_fn) -> Adam update

Key design decisions:
    - Pure JAX statevector simulation (NOT PennyLane gate decomposition)
      Reason: MottonenStatePrep requires ~12,000 gates; JAX is 10,000x faster.
    - Single walk step (t=1) to avoid barren plateaus in deep quantum circuits.
    - Warm-started Theta across rolling windows to preserve learned structure.
    - 64x64 bipartite embedding: P[i,j] -> index i*64+j (not i*N+j).

Modules:
    quantum_engine   Core differentiable pipeline (pure JAX, no PennyLane).
    quantum_walk     Training loop, PMFG mask extraction, rolling orchestrator.
    main             Phase 2 orchestrator with verification and benchmark output.
    smoke_test       10-point validation suite (run before full pipeline).
"""

from src.quantum.quantum_engine import (
    theta_to_transition_matrix,
    prepare_state_vector,
    quantum_walk_step,
    measure_register_a,
    compute_tau_q,
    contrastive_margin_loss,
    forward_pass,
    loss_fn,
    # Constants
    N_ASSETS,
    N_QUBITS,
    DIM_A,
    DIM_B,
    HILBERT_DIM,
    MARGIN_HIGH,
    MARGIN_LOW,
    EPS,
)

from src.quantum.quantum_walk import (
    extract_pmfg_mask,
    train_quantum_walker,
    rolling_quantum_analysis,
    QUANTUM_CFG,
)

__all__ = [
    # Engine functions
    "theta_to_transition_matrix",
    "prepare_state_vector",
    "quantum_walk_step",
    "measure_register_a",
    "compute_tau_q",
    "contrastive_margin_loss",
    "forward_pass",
    "loss_fn",
    # Constants
    "N_ASSETS", "N_QUBITS", "DIM_A", "DIM_B", "HILBERT_DIM",
    "MARGIN_HIGH", "MARGIN_LOW", "EPS",
    # Walk / orchestration
    "extract_pmfg_mask",
    "train_quantum_walker",
    "rolling_quantum_analysis",
    "QUANTUM_CFG",
]
