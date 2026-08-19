"""
Phase 2 - Quantum Engine: End-to-End Differentiable Szegedy Quantum Walk

This module implements the core QML pipeline:
  1. Differentiable classical preprocessing (Theta -> row-stochastic P)
  2. Qubit mapping and state preparation (P -> |Psi_global>)
  3. Parameterized Global Walk (R_global = 2|Psi><Psi| - I)
  4. Shannon entropy measurement (tau_q)
  5. Contrastive margin loss

Architecture Decision - Pure JAX Statevector Simulation:
  Instead of decomposing state preparation into ~4096 rotation gates via
  MottonenStatePreparation (which creates 12,000+ gate circuit when
  applied 3 times for R_global), we operate directly on the statevector
  using JAX matrix operations. This is mathematically identical but
  executes in milliseconds instead of minutes, and is fully JIT-compatible.

  The quantum walk is implemented as:
    1. Direct state vector construction (no gate decomposition)
    2. R_global as a rank-1 matrix-vector operation: 2|psi><psi|v> - v
    3. Partial trace via tensor reshape for Register A marginals

  This is valid because default.qubit is a statevector simulator anyway -
  we are just bypassing PennyLane's gate-level abstraction to operate
  at the same mathematical level directly in JAX.

All operations are JAX-native, JIT-compiled, and fully differentiable.
"""

import warnings
warnings.filterwarnings("ignore")

import jax
import jax.numpy as jnp

# ============================================================================
#  CONSTANTS
# ============================================================================

N_ASSETS    = 50              # Nifty 50 stocks (nominal; actual may vary)
N_QUBITS_A  = 6               # Register A: ceil(log2(50)) = 6 qubits
N_QUBITS_B  = 6               # Register B: 6 qubits (bipartite)
N_QUBITS    = 12              # Total qubits = A + B
DIM_A       = 2 ** N_QUBITS_A  # 64 states in Register A
DIM_B       = 2 ** N_QUBITS_B  # 64 states in Register B
HILBERT_DIM = 2 ** N_QUBITS    # 4096 amplitudes

EPS = 1e-10  # Numerical stability constant

# Default loss margins (fractions of max entropy = log(50) ~ 3.912)
MAX_ENTROPY  = jnp.log(jnp.array(N_ASSETS, dtype=jnp.float64))
MARGIN_HIGH  = float(MAX_ENTROPY * 0.8)   # ~3.13 - crash must exceed this
MARGIN_LOW   = float(MAX_ENTROPY * 0.3)   # ~1.17 - healthy must stay below


# ============================================================================
#  1. DIFFERENTIABLE CLASSICAL PREPROCESSING
# ============================================================================

def theta_to_transition_matrix(theta: jnp.ndarray,
                               pmfg_mask: jnp.ndarray) -> jnp.ndarray:
    """
    Transform trainable weight matrix Theta into a row-stochastic transition
    matrix P, respecting the frozen PMFG topology.

    Pipeline:
      1. Positivity:          W = softplus(Theta)
      2. Topology enforcement: W = W . pmfg_mask  (Hadamard product)
      3. Symmetry:            W = W + W^T  (undirected graph)
      4. No self-loops:       zero diagonal
      5. Stochasticity:       P_ij = W_ij / sum_k W_ik  (row-normalize)

    Parameters
    ----------
    theta     : (N, N) trainable parameter matrix
    pmfg_mask : (N, N) binary adjacency mask (frozen from Phase 1)

    Returns
    -------
    P : (N, N) row-stochastic transition matrix (differentiable)
    """
    # Step 1: Ensure all weights are positive via softplus
    W = jax.nn.softplus(theta)

    # Step 2: Zero out edges that violate planar structure
    W = W * pmfg_mask

    # Step 3: Enforce symmetry for undirected flow
    W = W + W.T

    # Step 4: Zero the diagonal (no self-loops in a random walk)
    W = W - jnp.diag(jnp.diag(W))

    # Step 5: Row-normalize to get row-stochastic matrix
    row_sums = jnp.sum(W, axis=1, keepdims=True)
    row_sums = jnp.maximum(row_sums, EPS)  # Prevent division by zero
    P = W / row_sums

    return P


# ============================================================================
#  2. QUBIT MAPPING AND STATE PREPARATION
# ============================================================================

def prepare_state_vector(P: jnp.ndarray) -> jnp.ndarray:
    """
    Map the 50x50 transition matrix into a 4096-element quantum state vector
    with correct bipartite register alignment.

    The bipartite Hilbert space has structure |i>_A |j>_B where:
      - Register A spans DIM_A = 64 states (6 qubits)
      - Register B spans DIM_B = 64 states (6 qubits)
      - State vector index for (i,j) = i * DIM_B + j = i * 64 + j

    Pipeline:
      1. Take element-wise sqrt of P (amplitudes encode sqrt(P_ij))
      2. Embed into a 64x64 zero matrix (top-left 50x50 block)
      3. Flatten to 4096-element vector
      4. L2-normalize so sum|psi_i|^2 = 1.0

    CRITICAL: We must embed into 64x64 BEFORE flattening, not flatten
    50x50 and pad. Otherwise P[i,j] lands at position i*50+j instead
    of the correct i*64+j, corrupting the bipartite register alignment
    that SWAP and partial trace depend on.

    Parameters
    ----------
    P : (N, N) row-stochastic transition matrix

    Returns
    -------
    state_vector : (4096,) L2-normalized amplitude vector
    """
    # Element-wise sqrt: amplitudes encode sqrt(P_ij)
    # CRITICAL: jnp.sqrt(x) has gradient 1/(2*sqrt(x)) which is INF at x=0.
    # Since P has many exact zeros (from PMFG mask), we must clamp BEFORE sqrt.
    amplitudes = jnp.sqrt(jnp.maximum(P, EPS))

    # Derive actual N from input (may be 47, 48, or 50 depending on data)
    n = P.shape[0]

    # Embed NxN into 64x64 matrix with correct bipartite alignment
    # This ensures P[i,j] maps to state vector position i*64+j
    embedded = jnp.zeros((DIM_A, DIM_B))
    embedded = embedded.at[:n, :n].set(amplitudes)

    # Flatten to 1D (now correctly aligned: position = i*64 + j)
    padded = embedded.flatten()  # (4096,)

    # L2 normalize: sum|psi_i|^2 = 1.0
    sq_norm = jnp.sum(padded ** 2)
    sq_norm = jnp.maximum(sq_norm, EPS)
    state_vector = padded / jnp.sqrt(sq_norm)

    return state_vector


# ============================================================================
#  3. QUANTUM WALK - PURE JAX STATEVECTOR SIMULATION
# ============================================================================

def apply_r_global(psi: jnp.ndarray) -> jnp.ndarray:
    """
    Apply the global reflection operator R_global = 2|psi><psi| - I
    to the state |psi> itself.

    Mathematics:
      R_global |psi> = (2|psi><psi| - I)|psi>
                     = 2|psi><psi|psi> - |psi>
                     = 2|psi>(1) - |psi>       (since <psi|psi> = 1)
                     = |psi>

    IMPORTANT: When R_global is applied to |psi> itself, it returns |psi>.
    This is expected! The walker starts in |psi> and reflects back to |psi>.

    However, the KEY insight is that R_global is a PARAMETERIZED operator
    because |psi> depends on the trainable weights Theta. The gradient
    dR_global/dTheta is what drives learning. The circuit's sensitivity
    to Theta perturbations creates the interference pattern that
    distinguishes crash vs. healthy topologies.

    For the actual walk, we apply: R_global to a UNIFORM superposition
    (the state after the first preparation), then measure. Alternatively,
    we can apply R_global once starting from |0> and then measure.

    The correct Szegedy walk step is:
      |psi_out> = R_global |psi_initial>

    where |psi_initial> = |Psi_global> (the prepared state).

    Since R_global|psi> = |psi>, we need at least the STRUCTURE of the
    walk to create nontrivial interference. The standard approach is:

      Step 1: Prepare |Psi_global>
      Step 2: Apply a SWAP-based reflection or partial walk step
      Step 3: Measure Register A

    For our modified walk, we use the bipartite structure:
      - R_A = 2 * Pi_A - I  where Pi_A projects onto the column space
        of the A-register states
      - The walk operator is W = R_B * R_A (product of two reflections)

    But per our design decision, we use a SINGLE global reflection.
    The correct implementation that creates nontrivial output is:

      1. Prepare |Psi_global>
      2. Apply the SWAP operator on registers A and B
      3. Apply R_global (reflect against the original |Psi_global>)
      4. Measure Register A

    The SWAP creates a state that is NOT equal to |Psi_global> (unless
    P is symmetric, which it is by construction, BUT the padding breaks
    the symmetry in the 64x64 embedding). This means R_global produces
    nontrivial interference after the SWAP.

    Parameters
    ----------
    psi : (4096,) the reference state for the reflection

    Returns
    -------
    apply_fn : callable that applies R_global to an arbitrary state |v>
    """
    # R_global|v> = 2|psi><psi|v> - |v> = 2 * psi * dot(psi, v) - v
    def _apply(v):
        overlap = jnp.dot(psi, v)
        return 2.0 * psi * overlap - v
    return _apply


def swap_registers(state: jnp.ndarray) -> jnp.ndarray:
    """
    Apply the SWAP operator between Register A and Register B.

    Reshapes the state vector into a (DIM_A, DIM_B) matrix, transposes it,
    and flattens back. This swaps |i>_A|j>_B -> |j>_A|i>_B.

    Parameters
    ----------
    state : (4096,) state vector in the bipartite Hilbert space

    Returns
    -------
    swapped : (4096,) state vector with registers swapped
    """
    # Reshape into bipartite tensor: |i>_A |j>_B -> matrix[i, j]
    matrix = state.reshape(DIM_A, DIM_B)

    # Transpose: swap A <-> B registers
    swapped_matrix = matrix.T

    # Flatten back to state vector
    return swapped_matrix.flatten()


def quantum_walk_step(psi_global: jnp.ndarray,
                      walk_steps: int = 1) -> jnp.ndarray:
    """
    Execute t steps of the parameterized Global Szegedy Walk.

    Circuit (statevector level, per step):
      1. SWAP registers A <-> B (creates interference with asymmetry)
      2. Apply R_global = 2|Psi_global><Psi_global| - I

    This is repeated `walk_steps` times using jax.lax.fori_loop so that
    the loop is JIT-compatible, fully differentiable, and the number of
    steps can be treated as a static integer without graph-unrolling.

    Note: R_global always reflects against the ORIGINAL |Psi_global>
    (not the evolved state). This is the correct Szegedy formulation —
    the operator is parameterized by the market topology encoding, not
    the current walker position.

    For t=1 (default): matches the original single-step behaviour.
    For t>=3: expected to show vanishing gradients (barren plateau).

    Parameters
    ----------
    psi_global : (4096,) normalized state vector encoding market topology
    walk_steps : int, number of SWAP+R_global applications (default: 1)

    Returns
    -------
    psi_out : (4096,) state after t walk steps
    """
    # Build the R_global operator closure once (reflects against fixed psi_global)
    r_global = apply_r_global(psi_global)

    def _walk_body(_, psi):
        """One walk step: SWAP then reflect."""
        psi_swapped = swap_registers(psi)
        return r_global(psi_swapped)

    # fori_loop is JIT-safe and differentiable for static loop counts
    # For walk_steps=1, this is identical to the original single-step.
    psi_out = jax.lax.fori_loop(0, walk_steps, _walk_body, psi_global)

    return psi_out


def measure_register_a(psi: jnp.ndarray) -> jnp.ndarray:
    """
    Compute the marginal probability distribution over Register A
    by tracing out Register B.

    This is equivalent to:
      P(i)_A = sum_j |<i,j|psi>|^2

    Implemented via tensor reshape and sum over the B dimension.

    Parameters
    ----------
    psi : (4096,) state vector

    Returns
    -------
    probs_A : (64,) probability distribution over Register A
    """
    # Reshape into bipartite tensor: (DIM_A, DIM_B) = (64, 64)
    matrix = psi.reshape(DIM_A, DIM_B)

    # Marginal over B: P(i)_A = sum_j |psi[i,j]|^2
    probs_A = jnp.sum(jnp.abs(matrix) ** 2, axis=1)

    return probs_A


# ============================================================================
#  4. MEASUREMENT - SHANNON ENTROPY (tau_q)
# ============================================================================

def compute_tau_q(probs_A: jnp.ndarray,
                  n_assets: int = N_ASSETS) -> jnp.ndarray:
    """
    Compute the quantum mixing time proxy tau_q from Register A probabilities.

    Pipeline:
      1. Slice first n_assets elements from 64-element vector
      2. Re-normalize to valid probability distribution
      3. Compute Shannon entropy: S = -sum p_i * ln(p_i)

    Interpretation:
      - High entropy -> walker spreads evenly -> fast mixing -> CRASH
      - Low entropy  -> walker trapped in sectors -> slow mixing -> HEALTHY

    Parameters
    ----------
    probs_A  : (64,) marginal probability distribution over Register A
    n_assets : int, number of actual assets (default: N_ASSETS)

    Returns
    -------
    tau_q : scalar, Shannon entropy of the asset distribution
    """
    # Slice to actual assets, discard padding states
    probs_assets = probs_A[:n_assets]

    # Re-normalize (padding states may have absorbed some probability)
    prob_sum = jnp.sum(probs_assets) + EPS
    probs_norm = probs_assets / prob_sum

    # Shannon entropy: S = -sum p_i * ln(p_i)
    # Clamp probs to [EPS, 1] before log — this is JAX-trace-safe
    probs_safe = jnp.clip(probs_norm, EPS, 1.0)
    entropy = -jnp.sum(probs_norm * jnp.log(probs_safe))

    return entropy


# ============================================================================
#  5. LOSS FUNCTION - CONTRASTIVE MARGIN LOSS
# ============================================================================

def contrastive_margin_loss(tau_q: jnp.ndarray,
                            label: jnp.ndarray,
                            margin_high: float = MARGIN_HIGH,
                            margin_low: float = MARGIN_LOW) -> jnp.ndarray:
    """
    Contrastive Margin Loss for crash detection.

    Pushes the quantum mixing time proxy in opposite directions
    depending on the market regime:

    Our tau_q is Shannon Entropy:
      - Healthy markets: LOW entropy (walker trapped in sectors)
      - Crash markets:   HIGH entropy (walker spreads globally)

    Loss design:
      y=0 (Healthy): L = max(0, tau_q - margin_low)
        -> Penalize if entropy is too HIGH (should be low for healthy)
      y=1 (Crash):   L = max(0, margin_high - tau_q)
        -> Penalize if entropy is too LOW (should be high for crash)

    Parameters
    ----------
    tau_q       : scalar, Shannon entropy from quantum walk
    label       : scalar, 0 = healthy, 1 = crash
    margin_high : float, minimum entropy threshold for crash windows
    margin_low  : float, maximum entropy threshold for healthy windows

    Returns
    -------
    loss : scalar, non-negative contrastive loss
    """
    # Healthy (y=0): entropy should be LOW -> penalize if above margin_low
    loss_healthy = jnp.maximum(0.0, tau_q - margin_low)

    # Crash (y=1): entropy should be HIGH -> penalize if below margin_high
    loss_crash = jnp.maximum(0.0, margin_high - tau_q)

    # Select based on label (differentiable)
    loss = (1.0 - label) * loss_healthy + label * loss_crash

    return loss


# ============================================================================
#  6. FULL DIFFERENTIABLE FORWARD PASS
# ============================================================================

def forward_pass(theta: jnp.ndarray,
                 pmfg_mask: jnp.ndarray,
                 walk_steps: int = 1) -> jnp.ndarray:
    """
    End-to-end differentiable forward pass: Theta -> P -> |Psi> -> Walk -> tau_q

    Pipeline:
      1. theta_to_transition_matrix: Theta -> P (differentiable preprocessing)
      2. prepare_state_vector: P -> |Psi_global> (zero-pad + L2 normalize)
      3. quantum_walk_step: |Psi_global> -> |Psi_out> (SWAP + R_global, t times)
      4. measure_register_a: |Psi_out> -> probs_A (partial trace)
      5. compute_tau_q: probs_A -> tau_q (Shannon entropy)

    The entire chain is differentiable via JAX autograd.

    Parameters
    ----------
    theta      : (N, N) trainable weight matrix
    pmfg_mask  : (N, N) binary PMFG adjacency mask (frozen)
    walk_steps : int, number of walk steps t (default: 1)

    Returns
    -------
    tau_q : scalar, quantum mixing time proxy
    """
    # Derive N from input shape
    n_assets = theta.shape[0]

    # Classical preprocessing
    P = theta_to_transition_matrix(theta, pmfg_mask)

    # Qubit mapping
    psi_global = prepare_state_vector(P)

    # Quantum walk (t steps of SWAP + R_global)
    psi_out = quantum_walk_step(psi_global, walk_steps=walk_steps)

    # Partial trace: measure Register A
    probs_A = measure_register_a(psi_out)

    # Entropy measurement (pass actual N for correct slicing)
    tau_q = compute_tau_q(probs_A, n_assets=n_assets)

    return tau_q


def loss_fn(theta: jnp.ndarray,
            pmfg_mask: jnp.ndarray,
            label: jnp.ndarray,
            walk_steps: int = 1) -> jnp.ndarray:
    """
    Full loss computation: Theta -> tau_q -> contrastive loss.

    This is the function we differentiate with jax.grad(loss_fn).

    Parameters
    ----------
    theta      : (N, N) trainable weight matrix
    pmfg_mask  : (N, N) binary PMFG adjacency mask
    label      : scalar, 0 = healthy, 1 = crash
    walk_steps : int, number of walk steps t (default: 1)

    Returns
    -------
    loss : scalar, contrastive margin loss
    """
    tau_q = forward_pass(theta, pmfg_mask, walk_steps=walk_steps)
    return contrastive_margin_loss(tau_q, label)
