"""
=============================================================================
DAY 2: ML-Based Kinetic Parameter Estimation via Differential Evolution
=============================================================================

CONTEXT:
  In real process development, you have:
    - A proposed reaction mechanism (from chemistry knowledge)
    - Experimental data from lab/pilot measurements
    - Unknown Arrhenius parameters you need to estimate

  Traditional approach: gradient-based optimisation → sensitive to
  initial guesses, often gets stuck in local minima.

  This script: Differential Evolution (DE) — a global, population-based
  optimisation algorithm. It explores the parameter space broadly,
  doesn't need gradients, and is robust to noise.
  
WHAT THIS SCRIPT DOES:
  1. Loads the noisy synthetic dataset from Day 1
  2. Defines an objective function: simulate PFR → compare to data
  3. Runs differential evolution to find Arrhenius parameters
  4. Compares estimated vs. true parameters
  5. Plots parity plot and convergence curve
  6. Exports results summary CSV

HOW TO RUN (after Day 1):
  python day2_parameter_estimation.py
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution
import time
import os

os.makedirs("outputs", exist_ok=True)

# ─── Import the physics from Day 1 ───────────────────────────────────────────
# (Copy the core functions here so the file is self-contained)

R = 8.314  # J/mol·K

# TRUE parameters (only used at the end for comparison — pretend we don't know these)
A1_TRUE = 4.089e-3;  Ea1_TRUE = 40_100.0
A2_TRUE = 9.560e-4;  Ea2_TRUE = 30_600.0
A3_TRUE = 1.020e-2;  Ea3_TRUE = 94_800.0


def rate_constants(T, A1, A2, A3, Ea1, Ea2, Ea3):
    k1 = A1 * np.exp(-Ea1 / (R * T))
    k2 = A2 * np.exp(-Ea2 / (R * T))
    k3 = A3 * np.exp(-Ea3 / (R * T))
    return k1, k2, k3


def equilibrium_constants(T):
    Kp1 = 10 ** (5139.0 / T - 12.621)
    Kp2 = 10 ** (3066.0 / T - 10.592)
    Kp3 = Kp2 / Kp1
    return Kp1, Kp2, Kp3


def reaction_rates(T, P, y_CO, y_CO2, y_H2, y_MeOH, y_H2O,
                   A1, A2, A3, Ea1, Ea2, Ea3):
    p_CO   = y_CO   * P
    p_CO2  = y_CO2  * P
    p_H2   = y_H2   * P
    p_MeOH = y_MeOH * P
    p_H2O  = y_H2O  * P
    k1, k2, k3 = rate_constants(T, A1, A2, A3, Ea1, Ea2, Ea3)
    Kp1, Kp2, Kp3 = equilibrium_constants(T)
    eps = 1e-12
    eta1 = np.clip(1.0 - p_MeOH / (Kp1 * p_CO * p_H2**2 + eps), -1, 1)
    eta2 = np.clip(1.0 - (p_MeOH * p_H2O) / (Kp2 * p_CO2 * p_H2**3 + eps), -1, 1)
    eta3 = np.clip(1.0 - (p_CO * p_H2O) / (Kp3 * p_CO2 * p_H2 + eps), -1, 1)
    r1 = k1 * p_CO   * p_H2**2 * eta1
    r2 = k2 * p_CO2  * p_H2**3 * eta2
    r3 = k3 * p_CO2  * p_H2    * eta3
    return r1, r2, r3


def pfr_odes(W, F, T, P, A1, A2, A3, Ea1, Ea2, Ea3):
    F_CO, F_CO2, F_H2, F_MeOH, F_H2O = F
    F_total = sum(F) + 1e-12
    y_CO   = F_CO   / F_total
    y_CO2  = F_CO2  / F_total
    y_H2   = F_H2   / F_total
    y_MeOH = F_MeOH / F_total
    y_H2O  = F_H2O  / F_total
    r1, r2, r3 = reaction_rates(T, P, y_CO, y_CO2, y_H2, y_MeOH, y_H2O,
                                 A1, A2, A3, Ea1, Ea2, Ea3)
    return [-r1+r3, -r2-r3, -2*r1-3*r2-r3, r1+r2, r2+r3]


def simulate_outlet_conversion(T, P, W_sample, A1, A2, A3, Ea1, Ea2, Ea3):
    """Run PFR to W_sample and return (X_CO, X_CO2) at the outlet."""
    F0 = [0.04, 0.04, 0.88, 0.02, 0.02]
    try:
        sol = solve_ivp(
            fun=lambda W, F: pfr_odes(W, F, T, P, A1, A2, A3, Ea1, Ea2, Ea3),
            t_span=(0, W_sample),
            y0=F0,
            method='RK45',
            rtol=1e-5,
            atol=1e-8,
            dense_output=False
        )
        if not sol.success:
            return 0.0, 0.0
        F_out = sol.y[:, -1]
        X_CO  = (F0[0] - F_out[0]) / (F0[0] + 1e-12)
        X_CO2 = (F0[1] - F_out[1]) / (F0[1] + 1e-12)
        return float(np.clip(X_CO, 0, 1)), float(np.clip(X_CO2, 0, 1))
    except Exception:
        return 0.0, 0.0


# =============================================================================
# SECTION 1: LOAD EXPERIMENTAL DATA
# =============================================================================

df = pd.read_csv("outputs/synthetic_dataset.csv")
print(f"Loaded dataset: {len(df)} data points")
print(df.to_string(index=False))
print()

# Extract arrays for vectorised objective function
T_data      = df["T_K"].values
P_data      = df["P_bar"].values
W_data      = df["W_kg"].values
X_CO_meas   = df["X_CO_measured"].values
X_CO2_meas  = df["X_CO2_measured"].values


# =============================================================================
# SECTION 2: OBJECTIVE FUNCTION
# =============================================================================

# We optimise in log-space for pre-exponential factors (they span many orders
# of magnitude) and in linear space for activation energies (kJ/mol scale).
# This improves DE convergence significantly.

iteration_count = [0]
loss_history    = []

def objective(params):
    """
    Mean squared error between simulated and measured conversions.

    params = [log10(A1), log10(A2), log10(A3), Ea1_kJ, Ea2_kJ, Ea3_kJ]
    """
    log_A1, log_A2, log_A3, Ea1_kJ, Ea2_kJ, Ea3_kJ = params
    A1  = 10 ** log_A1
    A2  = 10 ** log_A2
    A3  = 10 ** log_A3
    Ea1 = Ea1_kJ * 1000  # convert to J/mol
    Ea2 = Ea2_kJ * 1000
    Ea3 = Ea3_kJ * 1000

    total_mse = 0.0
    for T, P, W, X_co_obs, X_co2_obs in zip(T_data, P_data, W_data,
                                              X_CO_meas, X_CO2_meas):
        X_co_sim, X_co2_sim = simulate_outlet_conversion(T, P, W, A1, A2, A3,
                                                          Ea1, Ea2, Ea3)
        total_mse += (X_co_sim - X_co_obs)**2 + (X_co2_sim - X_co2_obs)**2

    mse = total_mse / len(T_data)
    iteration_count[0] += 1
    loss_history.append(mse)

    if iteration_count[0] % 100 == 0:
        print(f"  Iteration {iteration_count[0]:>5d} | MSE = {mse:.6f}")

    return mse


# =============================================================================
# SECTION 3: DIFFERENTIAL EVOLUTION OPTIMISATION
# =============================================================================

# Search bounds — deliberately wider than the true values to test robustness
# [log10(A1), log10(A2), log10(A3), Ea1 kJ/mol, Ea2 kJ/mol, Ea3 kJ/mol]
bounds = [
    (-5.0, -1.0),    # log10(A1): true ≈ -2.39
    (-5.0, -1.0),    # log10(A2): true ≈ -3.02
    (-4.0, -1.0),    # log10(A3): true ≈ -1.99
    (20.0, 80.0),    # Ea1 kJ/mol: true = 40.1
    (15.0, 60.0),    # Ea2 kJ/mol: true = 30.6
    (60.0, 130.0),   # Ea3 kJ/mol: true = 94.8
]

print("="*60)
print("Starting Differential Evolution optimisation...")
print("(This may take 1-3 minutes depending on your machine)")
print("="*60)

t_start = time.time()

result = differential_evolution(
    func=objective,
    bounds=bounds,
    strategy='best1bin',   # standard DE strategy — good general-purpose choice
    maxiter=500,           # maximum generations (~3-5 min on a typical laptop)
    popsize=12,            # population = 12 × 6 parameters = 72 individuals
    tol=1e-7,              # convergence tolerance
    mutation=(0.5, 1.2),   # mutation factor range
    recombination=0.8,     # crossover probability
    seed=42,               # reproducibility
    disp=False,            # we handle our own printing
    workers=1,             # single-threaded for compatibility
    # TIP: set workers=-1 to use all CPU cores (much faster, requires Python 3.7+)
)

t_elapsed = time.time() - t_start
print(f"\n✓ Optimisation complete in {t_elapsed:.1f} seconds")
print(f"  Converged: {result.success}")
print(f"  Final MSE: {result.fun:.8f}")


# =============================================================================
# SECTION 4: RESULTS — ESTIMATED vs. TRUE PARAMETERS
# =============================================================================

log_A1_est, log_A2_est, log_A3_est, Ea1_kJ_est, Ea2_kJ_est, Ea3_kJ_est = result.x

A1_est = 10**log_A1_est
A2_est = 10**log_A2_est
A3_est = 10**log_A3_est
Ea1_est = Ea1_kJ_est * 1000
Ea2_est = Ea2_kJ_est * 1000
Ea3_est = Ea3_kJ_est * 1000

print("\n" + "="*70)
print(f"{'Parameter':<12} {'True Value':>15} {'Estimated':>15} {'Error %':>10}")
print("-"*70)
params_compare = [
    ("A1",  A1_TRUE,  A1_est),
    ("A2",  A2_TRUE,  A2_est),
    ("A3",  A3_TRUE,  A3_est),
    ("Ea1 (J/mol)", Ea1_TRUE, Ea1_est),
    ("Ea2 (J/mol)", Ea2_TRUE, Ea2_est),
    ("Ea3 (J/mol)", Ea3_TRUE, Ea3_est),
]
for name, true, est in params_compare:
    err = abs(est - true) / abs(true) * 100
    print(f"{name:<12}  {true:>15.4e}  {est:>15.4e}  {err:>9.2f}%")
print("="*70)

# Save summary
results_df = pd.DataFrame([
    {"parameter": n, "true_value": t, "estimated_value": e,
     "error_pct": abs(e-t)/abs(t)*100}
    for n, t, e in params_compare
])
results_df.to_csv("outputs/parameter_estimation_results.csv", index=False)
print("✓ Results saved → outputs/parameter_estimation_results.csv")


# =============================================================================
# SECTION 5: PLOTS
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# ── Plot 1: Convergence curve ────────────────────────────────────────────────
ax = axes[0]
ax.semilogy(loss_history, color='steelblue', lw=1.2, alpha=0.8)
ax.set_xlabel("Objective Function Evaluations", fontsize=11)
ax.set_ylabel("MSE (log scale)", fontsize=11)
ax.set_title("DE Convergence", fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)

# ── Plot 2: Parity plot — X_CO ───────────────────────────────────────────────
X_CO_sim_est, X_CO2_sim_est = [], []
for T, P, W in zip(T_data, P_data, W_data):
    x1, x2 = simulate_outlet_conversion(T, P, W,
                                         A1_est, A2_est, A3_est,
                                         Ea1_est, Ea2_est, Ea3_est)
    X_CO_sim_est.append(x1)
    X_CO2_sim_est.append(x2)

X_CO_sim_est  = np.array(X_CO_sim_est)
X_CO2_sim_est = np.array(X_CO2_sim_est)

for ax, (X_sim, X_meas, title) in zip(axes[1:], [
    (X_CO_sim_est,  X_CO_meas,  "CO Conversion Parity"),
    (X_CO2_sim_est, X_CO2_meas, "CO₂ Conversion Parity"),
]):
    ax.scatter(X_meas, X_sim, c='darkorange', s=80, zorder=5, edgecolors='k', lw=0.5)
    lims = [min(X_meas.min(), X_sim.min()) - 0.02,
            max(X_meas.max(), X_sim.max()) + 0.02]
    ax.plot(lims, lims, 'k--', lw=1.2, label='Perfect fit (y=x)')
    ax.set_xlabel("Measured (noisy synthetic data)", fontsize=10)
    ax.set_ylabel("Simulated (estimated parameters)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    r2 = 1 - np.sum((X_sim - X_meas)**2) / np.sum((X_meas - X_meas.mean())**2)
    ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=10, color='darkgreen', fontweight='bold')

plt.suptitle("Methanol Synthesis: DE-Based Kinetic Parameter Estimation\n"
             "True parameters recovered from noisy synthetic data",
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("outputs/day2_parameter_estimation.png", dpi=150, bbox_inches='tight')
plt.show()
print("✓ Plot saved → outputs/day2_parameter_estimation.png")

print("\n" + "="*60)
print("DAY 2 COMPLETE")
print("="*60)
print("  You have now demonstrated:")
print("  • Mechanistic ODE integration (PFR model)")
print("  • Global optimisation for kinetic parameter estimation")
print("  • Quantitative validation via R² parity plots")
print("  • Structured result export (CSV + figures)")
print()
print("  → Tomorrow (Day 3): DWSIM flowsheet + README write-up")
print("="*60)
