"""
=============================================================================
DAY 1: Methanol Synthesis Kinetic ODE Model + Synthetic Dataset Generation
=============================================================================

Based on the Graaf (1988) kinetic model for methanol synthesis:
    CO  + 2H2  -> CH3OH          (rxn 1)
    CO2 + 3H2  -> CH3OH + H2O   (rxn 2)
    CO2 + H2   -> CO   + H2O    (rxn 3, reverse water-gas shift)

This is the industry-standard heterogeneous model (Cu/ZnO/Al2O3 catalyst).
We use it as a reference case.

WHAT THIS SCRIPT DOES:
  1. Defines Arrhenius-form rate expressions for all 3 reactions
  2. Solves the plug flow reactor (PFR) ODEs across a range of temperatures
  3. Generates synthetic "experimental" data by adding Gaussian noise
  4. Saves the dataset as CSV for use in Day 2 (parameter estimation)
  5. Plots conversion profiles and saves the figure

HOW TO RUN:
  pip install numpy scipy matplotlib pandas
  python day1_ode_model.py
=============================================================================
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import pandas as pd
import os

# ─── OUTPUT FOLDER ────────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)

# =============================================================================
# SECTION 1: KNOWN GRAAF KINETIC PARAMETERS (Literature values)
#   These are the "true" parameters. In Day 2, we'll pretend we don't know
#   them and try to recover them from the noisy synthetic data.
# =============================================================================

# Pre-exponential factors [mol / (kg_cat · s · bar^n)]
A1_TRUE = 4.089e-3   # reaction 1: CO hydrogenation
A2_TRUE = 9.560e-4   # reaction 2: CO2 hydrogenation
A3_TRUE = 1.020e-2   # reaction 3: reverse WGS

# Activation energies [J/mol]
Ea1_TRUE = 40_100.0
Ea2_TRUE = 30_600.0
Ea3_TRUE = 94_800.0

R = 8.314  # universal gas constant [J / mol·K]


def rate_constants(T, A1, A2, A3, Ea1, Ea2, Ea3):
    """
    Arrhenius rate constants for the three reactions.
    k = A * exp(-Ea / RT)

    Args:
        T   : temperature [K]
        A1-3: pre-exponential factors
        Ea1-3: activation energies [J/mol]

    Returns:
        k1, k2, k3 [mol / (kg_cat · s · bar^n)]
    """
    k1 = A1 * np.exp(-Ea1 / (R * T))
    k2 = A2 * np.exp(-Ea2 / (R * T))
    k3 = A3 * np.exp(-Ea3 / (R * T))
    return k1, k2, k3


def equilibrium_constants(T):
    """
    Temperature-dependent equilibrium constants from literature correlations.
    These constrain the reaction rates near equilibrium (thermodynamic consistency).

    Kp1: CO hydrogenation    [bar^-2]
    Kp2: CO2 hydrogenation   [bar^-2]
    Kp3: reverse WGS         [-]
    """
    Kp1 = 10 ** (5139.0 / T - 12.621)
    Kp2 = 10 ** (3066.0 / T - 10.592)
    Kp3 = Kp2 / Kp1  # thermodynamic consistency
    return Kp1, Kp2, Kp3


def reaction_rates(T, P, y_CO, y_CO2, y_H2, y_MeOH, y_H2O,
                   A1, A2, A3, Ea1, Ea2, Ea3):
    """
    Simplified Graaf-style rate expressions [mol / (kg_cat · s)].

    Partial pressures [bar] = mole fraction × total pressure
    Simplified driving force form: r = k * (product of partial pressures)
                                       × (1 - approach to equilibrium)
    """
    # Partial pressures [bar]
    p_CO   = y_CO   * P
    p_CO2  = y_CO2  * P
    p_H2   = y_H2   * P
    p_MeOH = y_MeOH * P
    p_H2O  = y_H2O  * P

    k1, k2, k3 = rate_constants(T, A1, A2, A3, Ea1, Ea2, Ea3)
    Kp1, Kp2, Kp3 = equilibrium_constants(T)

    # Approach-to-equilibrium terms (= 0 at equilibrium → rate goes to 0)
    # Small epsilon avoids division by zero
    eps = 1e-12
    eta1 = 1.0 - (p_MeOH) / (Kp1 * p_CO * p_H2**2 + eps)
    eta2 = 1.0 - (p_MeOH * p_H2O) / (Kp2 * p_CO2 * p_H2**3 + eps)
    eta3 = 1.0 - (p_CO * p_H2O) / (Kp3 * p_CO2 * p_H2 + eps)

    # Clip eta to [-1, 1] to avoid numerical blow-up at start
    eta1 = np.clip(eta1, -1.0, 1.0)
    eta2 = np.clip(eta2, -1.0, 1.0)
    eta3 = np.clip(eta3, -1.0, 1.0)

    r1 = k1 * p_CO   * p_H2**2 * eta1   # CO hydrogenation
    r2 = k2 * p_CO2  * p_H2**3 * eta2   # CO2 hydrogenation
    r3 = k3 * p_CO2  * p_H2    * eta3   # reverse WGS

    return r1, r2, r3


# =============================================================================
# SECTION 2: PLUG FLOW REACTOR (PFR) ODE SYSTEM
# =============================================================================

def pfr_odes(W, F, T, P, A1, A2, A3, Ea1, Ea2, Ea3):
    """
    PFR mole balance ODEs (design equations).

    State vector F = [F_CO, F_CO2, F_H2, F_MeOH, F_H2O]
    Independent variable W = catalyst weight [kg]

    dF_i/dW = nu_i * r_total   [mol / (kg_cat · s)]

    Stoichiometry matrix (rows = species, cols = rxn1, rxn2, rxn3):
        CO  :  -1,   0,  +1
        CO2 :   0,  -1,  -1
        H2  :  -2,  -3,  -1
        MeOH: +1,  +1,   0
        H2O :   0,  +1,  +1
    """
    F_CO, F_CO2, F_H2, F_MeOH, F_H2O = F
    F_total = F_CO + F_CO2 + F_H2 + F_MeOH + F_H2O + 1e-12  # avoid /0

    # Mole fractions
    y_CO   = F_CO   / F_total
    y_CO2  = F_CO2  / F_total
    y_H2   = F_H2   / F_total
    y_MeOH = F_MeOH / F_total
    y_H2O  = F_H2O  / F_total

    r1, r2, r3 = reaction_rates(T, P, y_CO, y_CO2, y_H2, y_MeOH, y_H2O,
                                 A1, A2, A3, Ea1, Ea2, Ea3)

    dF_CO   = -r1       + r3
    dF_CO2  =       -r2 - r3
    dF_H2   = -2*r1 - 3*r2 - r3
    dF_MeOH = +r1   + r2
    dF_H2O  =       + r2 + r3

    return [dF_CO, dF_CO2, dF_H2, dF_MeOH, dF_H2O]


def run_pfr(T, P, F0, W_span, A1, A2, A3, Ea1, Ea2, Ea3, n_points=50):
    """
    Integrate the PFR ODEs from W=0 to W=W_max.

    Args:
        T      : temperature [K]
        P      : pressure [bar]
        F0     : initial molar flow rates [mol/s], [CO, CO2, H2, MeOH, H2O]
        W_span : (0, W_max) catalyst weight range [kg]
        n_points: number of output points

    Returns:
        W_eval  : catalyst weight array [kg]
        X_CO    : CO conversion profile [-]
        X_CO2   : CO2 conversion profile [-]
    """
    W_eval = np.linspace(W_span[0], W_span[1], n_points)

    sol = solve_ivp(
        fun=lambda W, F: pfr_odes(W, F, T, P, A1, A2, A3, Ea1, Ea2, Ea3),
        t_span=W_span,
        y0=F0,
        t_eval=W_eval,
        method='RK45',
        rtol=1e-6,
        atol=1e-9
    )

    F_CO_out   = sol.y[0]
    F_CO2_out  = sol.y[1]
    F_CO0      = F0[0]
    F_CO2_0    = F0[1]

    X_CO  = (F_CO0  - F_CO_out)  / (F_CO0  + 1e-12)
    X_CO2 = (F_CO2_0 - F_CO2_out) / (F_CO2_0 + 1e-12)

    return W_eval, X_CO, X_CO2


# =============================================================================
# SECTION 3: GENERATE SYNTHETIC "EXPERIMENTAL" DATASET
# =============================================================================

# Operating conditions to sweep — mimicking a lab/pilot characterisation campaign
TEMPERATURES = [493, 513, 533, 553]   # [K] — typical methanol synthesis range
PRESSURES    = [50, 75, 100]          # [bar]

# Feed composition (mole fractions → molar flows at 1 mol/s total)
# Typical industrial feed: CO/CO2/H2 = 4/4/92 is too lean for a pilot;
# we use a richer feed representative of lab-scale tests
y0_CO   = 0.04   # 4 mol%
y0_CO2  = 0.04   # 4 mol%
y0_H2   = 0.88   # 88 mol%
y0_MeOH = 0.02   # small initial methanol (avoids numerical singularity)
y0_H2O  = 0.02

F_total_0 = 1.0  # mol/s (arbitrary normalisation)
F0 = [y0_CO*F_total_0, y0_CO2*F_total_0, y0_H2*F_total_0,
      y0_MeOH*F_total_0, y0_H2O*F_total_0]

W_SPAN   = (0, 500)   # kg catalyst
W_SAMPLE = 100        # kg — single "exit" measurement point (simulates reactor outlet)
NOISE_STD = 0.008     # standard deviation of Gaussian noise on conversion (≈ 1%)

np.random.seed(42)    # reproducibility

records = []

print("Generating synthetic dataset...")
print(f"{'T [K]':>8} {'P [bar]':>9} {'X_CO_true':>12} {'X_CO_noisy':>12} {'X_CO2_noisy':>13}")
print("-" * 60)

for T in TEMPERATURES:
    for P in PRESSURES:
        W_eval, X_CO, X_CO2 = run_pfr(
            T, P, F0, W_SPAN,
            A1_TRUE, A2_TRUE, A3_TRUE,
            Ea1_TRUE, Ea2_TRUE, Ea3_TRUE,
            n_points=200
        )
        # Interpolate to our sample point W = W_SAMPLE
        X_CO_sample  = np.interp(W_SAMPLE, W_eval, X_CO)
        X_CO2_sample = np.interp(W_SAMPLE, W_eval, X_CO2)

        # Add Gaussian noise (simulates measurement error)
        X_CO_noisy  = X_CO_sample  + np.random.normal(0, NOISE_STD)
        X_CO2_noisy = X_CO2_sample + np.random.normal(0, NOISE_STD)

        # Clip to physically meaningful range
        X_CO_noisy  = np.clip(X_CO_noisy,  0, 1)
        X_CO2_noisy = np.clip(X_CO2_noisy, 0, 1)

        print(f"{T:>8}  {P:>8}  {X_CO_sample:>12.4f}  {X_CO_noisy:>12.4f}  {X_CO2_noisy:>13.4f}")

        records.append({
            "T_K": T,
            "P_bar": P,
            "W_kg": W_SAMPLE,
            "X_CO_true": round(X_CO_sample, 6),
            "X_CO2_true": round(X_CO2_sample, 6),
            "X_CO_measured": round(X_CO_noisy, 6),
            "X_CO2_measured": round(X_CO2_noisy, 6),
        })

df = pd.DataFrame(records)
df.to_csv("outputs/synthetic_dataset.csv", index=False)
print(f"\n✓ Dataset saved → outputs/synthetic_dataset.csv ({len(df)} rows)")


# =============================================================================
# SECTION 4: PLOT CONVERSION PROFILES AT REFERENCE CONDITIONS
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(TEMPERATURES)))

T_ref_P = 75  # bar — fixed pressure for T-sweep plot

for ax, (x_key, label) in zip(axes, [("X_CO", "CO Conversion [-]"),
                                       ("X_CO2", "CO₂ Conversion [-]")]):
    for T, col in zip(TEMPERATURES, colors):
        W_eval, X_CO, X_CO2 = run_pfr(
            T, T_ref_P, F0, W_SPAN,
            A1_TRUE, A2_TRUE, A3_TRUE,
            Ea1_TRUE, Ea2_TRUE, Ea3_TRUE,
            n_points=200
        )
        data = X_CO if x_key == "X_CO" else X_CO2
        ax.plot(W_eval, data, color=col, lw=2, label=f"T = {T} K")

    ax.axvline(W_SAMPLE, color="grey", ls="--", lw=1, label=f"Sample point\n(W={W_SAMPLE} kg)")
    ax.set_xlabel("Catalyst Weight W [kg]", fontsize=11)
    ax.set_ylabel(label, fontsize=11)
    ax.set_title(f"{label.split()[0]} Conversion Profile\nP = {T_ref_P} bar", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.02, 1.02)

plt.suptitle("Methanol Synthesis PFR — Graaf Kinetic Model (True Parameters)",
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig("outputs/day1_conversion_profiles.png", dpi=150, bbox_inches='tight')
plt.show()
print("✓ Plot saved → outputs/day1_conversion_profiles.png")


# =============================================================================
# QUICK SUMMARY
# =============================================================================
print("\n" + "="*60)
print("DAY 1 COMPLETE — Summary")
print("="*60)
print(f"  True parameters used:")
print(f"    A1={A1_TRUE:.3e}, Ea1={Ea1_TRUE/1000:.1f} kJ/mol")
print(f"    A2={A2_TRUE:.3e}, Ea2={Ea2_TRUE/1000:.1f} kJ/mol")
print(f"    A3={A3_TRUE:.3e}, Ea3={Ea3_TRUE/1000:.1f} kJ/mol")
print(f"  Dataset: {len(df)} T/P combinations, noise σ={NOISE_STD}")
print(f"\n  → Tomorrow (Day 2): use differential_evolution to recover")
print(f"    these parameters from the noisy synthetic_dataset.csv")
print("="*60)
