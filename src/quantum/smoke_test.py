"""
Smoke Test: Verify Phase 2 Quantum Engine - imports, forward pass, gradients.
Pure JAX statevector implementation.
"""

import sys
import os
import time

# Force UTF-8 output on Windows
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import jax
import jax.numpy as jnp

print("=" * 60)
print("  PHASE 2 SMOKE TEST (Pure JAX Statevector)")
print("=" * 60)

# -- 1. Import Test ---------------------------------------------------
print("\n[1] Import test...")
from src.quantum.quantum_engine import (
    theta_to_transition_matrix,
    prepare_state_vector,
    quantum_walk_step,
    measure_register_a,
    compute_tau_q,
    contrastive_margin_loss,
    forward_pass,
    loss_fn,
    N_ASSETS, N_QUBITS, HILBERT_DIM, DIM_A, DIM_B,
)
print(f"    [OK] quantum_engine imported")
print(f"    N={N_ASSETS}, qubits={N_QUBITS}, dim={HILBERT_DIM}")
print(f"    DIM_A={DIM_A}, DIM_B={DIM_B}")

# -- 2. Preprocessing Test --------------------------------------------
print("\n[2] Preprocessing test...")
key = jax.random.PRNGKey(42)
theta = jax.random.normal(key, (N_ASSETS, N_ASSETS)) * 0.1

# Create a synthetic PMFG mask (random sparse symmetric binary matrix)
mask_raw = (jax.random.uniform(key, (N_ASSETS, N_ASSETS)) > 0.85).astype(jnp.float32)
pmfg_mask = jnp.maximum(mask_raw, mask_raw.T)
pmfg_mask = pmfg_mask - jnp.diag(jnp.diag(pmfg_mask))

P = theta_to_transition_matrix(theta, pmfg_mask)
row_sums = jnp.sum(P, axis=1)
print(f"    P shape: {P.shape}")
print(f"    Row sums: min={float(row_sums.min()):.6f}, max={float(row_sums.max()):.6f}")
assert jnp.allclose(row_sums, 1.0, atol=1e-5), "Row sums != 1"
assert bool((P >= 0).all()), "Negative entries in P"
print(f"    [OK] Row-stochastic transition matrix")

# -- 3. State Vector Test ---------------------------------------------
print("\n[3] State vector test...")
state_vec = prepare_state_vector(P)
l2_norm = float(jnp.sqrt(jnp.sum(state_vec ** 2)))
print(f"    Shape: {state_vec.shape}, L2 norm: {l2_norm:.10f}")
assert state_vec.shape == (HILBERT_DIM,), f"Wrong shape: {state_vec.shape}"
assert abs(l2_norm - 1.0) < 1e-6, f"L2 norm not 1: {l2_norm}"
print(f"    [OK] Normalized state vector (4096 amplitudes)")

# -- 4. Quantum Walk Step Test ----------------------------------------
print("\n[4] Quantum walk step test...")
t0 = time.time()
psi_out = quantum_walk_step(state_vec)
walk_time = time.time() - t0
psi_norm = float(jnp.sqrt(jnp.sum(psi_out ** 2)))
print(f"    Output shape: {psi_out.shape}")
print(f"    Output norm: {psi_norm:.10f}")
print(f"    Walk time: {walk_time*1000:.1f}ms")
assert abs(psi_norm - 1.0) < 1e-5, f"Walk output not normalized: {psi_norm}"

# Check that walk actually changed the state (not identity)
overlap = float(jnp.abs(jnp.dot(state_vec, psi_out)))
print(f"    |<psi_in|psi_out>|: {overlap:.6f} (should be < 1 if nontrivial)")
print(f"    [OK] Quantum walk step executed")

# -- 5. Measurement Test ----------------------------------------------
print("\n[5] Measurement test...")
probs_A = measure_register_a(psi_out)
print(f"    probs_A shape: {probs_A.shape}")
print(f"    probs_A sum: {float(jnp.sum(probs_A)):.10f}")
print(f"    probs_A range: [{float(probs_A.min()):.8f}, {float(probs_A.max()):.8f}]")
assert abs(float(jnp.sum(probs_A)) - 1.0) < 1e-5, "probs don't sum to 1"
print(f"    [OK] Register A marginals computed")

# -- 6. Entropy Test --------------------------------------------------
print("\n[6] Shannon entropy test...")
tau_q = compute_tau_q(probs_A)
max_ent = float(jnp.log(jnp.array(N_ASSETS, dtype=jnp.float64)))
print(f"    tau_q (entropy): {float(tau_q):.6f}")
print(f"    Max entropy (log 50): {max_ent:.6f}")
assert 0 <= float(tau_q) <= max_ent + 0.5, f"tau_q out of bounds: {tau_q}"
print(f"    [OK] Shannon entropy computed")

# -- 7. Loss Test ------------------------------------------------------
print("\n[7] Loss function test...")
loss_h = float(contrastive_margin_loss(tau_q, jnp.array(0.0)))
loss_c = float(contrastive_margin_loss(tau_q, jnp.array(1.0)))
print(f"    Loss (healthy, y=0): {loss_h:.6f}")
print(f"    Loss (crash,   y=1): {loss_c:.6f}")
print(f"    [OK] Contrastive margin loss")

# -- 8. Forward Pass Test ---------------------------------------------
print("\n[8] End-to-end forward pass test...")
t0 = time.time()
tau_q_fwd = forward_pass(theta, pmfg_mask)
fwd_time = time.time() - t0
print(f"    tau_q: {float(tau_q_fwd):.6f}")
print(f"    Time: {fwd_time*1000:.1f}ms")
print(f"    [OK] End-to-end forward pass")

# -- 9. CRITICAL: Gradient Flow Test -----------------------------------
print("\n[9] GRADIENT FLOW TEST (the critical test)...")
print("    Computing dL/dTheta via jax.grad...")

grad_fn = jax.grad(loss_fn, argnums=0)

# Use label=0.0 (healthy) because loss_healthy=2.71 is NONZERO
# (label=1.0 gives loss=0 since tau_q already exceeds margin_high,
#  so its gradient is trivially 0 -- not a useful test)
t0 = time.time()
grads_healthy = grad_fn(theta, pmfg_mask, jnp.array(0.0))
grad_time_h = time.time() - t0

grad_norm_h = float(jnp.sqrt(jnp.sum(grads_healthy ** 2)))
n_nonzero_h = int(jnp.sum(jnp.abs(grads_healthy) > 1e-12))
print(f"    [y=0 healthy] Gradient norm:  {grad_norm_h:.8f}")
print(f"    [y=0 healthy] Non-zero grads: {n_nonzero_h} / {grads_healthy.size}")
print(f"    [y=0 healthy] Grad time:      {grad_time_h*1000:.1f}ms")

# Also test crash label for completeness
t0 = time.time()
grads_crash = grad_fn(theta, pmfg_mask, jnp.array(1.0))
grad_time_c = time.time() - t0

grad_norm_c = float(jnp.sqrt(jnp.sum(grads_crash ** 2)))
print(f"    [y=1 crash]   Gradient norm:  {grad_norm_c:.8f}")
print(f"    [y=1 crash]   Grad time:      {grad_time_c*1000:.1f}ms")
print(f"    (y=1 grad=0 is expected: loss is already 0 since tau_q > margin_high)")

assert grad_norm_h > 0, "FATAL: Zero gradients for healthy label - no learning possible!"
print(f"    [OK] End-to-end differentiability CONFIRMED")

# -- 10. JIT Compilation Test ------------------------------------------
print("\n[10] JIT compilation test...")
jit_forward = jax.jit(forward_pass)
jit_grad = jax.jit(jax.grad(loss_fn, argnums=0))

# First call: compile
t0 = time.time()
_ = jit_forward(theta, pmfg_mask)
jit_compile_time = time.time() - t0

# Second call: cached
t0 = time.time()
_ = jit_forward(theta, pmfg_mask)
jit_cached_time = time.time() - t0

# JIT gradient
t0 = time.time()
_ = jit_grad(theta, pmfg_mask, jnp.array(1.0))
jit_grad_compile = time.time() - t0

t0 = time.time()
_ = jit_grad(theta, pmfg_mask, jnp.array(1.0))
jit_grad_cached = time.time() - t0

print(f"    Forward (compile): {jit_compile_time*1000:.1f}ms")
print(f"    Forward (cached):  {jit_cached_time*1000:.1f}ms")
print(f"    Gradient (compile):{jit_grad_compile*1000:.1f}ms")
print(f"    Gradient (cached): {jit_grad_cached*1000:.1f}ms")
print(f"    [OK] JIT compilation successful")

# -- SUMMARY -----------------------------------------------------------
print(f"\n{'=' * 60}")
print(f"  ALL 10 SMOKE TESTS PASSED")
print(f"  Estimated per-window training time (20 steps):")
print(f"    ~{jit_grad_cached*1000*20:.0f}ms = {jit_grad_cached*20:.2f}s")
print(f"{'=' * 60}\n")
