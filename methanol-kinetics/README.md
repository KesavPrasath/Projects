# Methanol synthesis kinetics (in progress)

Can kinetic parameters be recovered from noisy reactor data? This project simulates a methanol reactor, adds noise to the result, and then tries to find the original parameters again.

Reactions: CO hydrogenation, CO2 hydrogenation and reverse water-gas shift, with simplified rate expressions based on the Graaf (1988) model.

| File | What it does |
|---|---|
| `day1_ode_model.py` | Plug flow reactor model; writes 12 synthetic data points (493 to 553 K, 50 to 100 bar) |
| `day2_parameter_estimation.py` | Searches for six Arrhenius parameters with differential evolution |
| `outputs/` | Synthetic data set and conversion profiles |

![Conversion profiles](outputs/day1_conversion_profiles.png)

## Status
- The reactor model runs and produces the data set.
- The parameter estimation has no confirmed result yet. It is slow, and no estimated values are claimed here.
- All data are synthetic. Nothing was compared with experiments.

## Running it
```bash
pip install numpy scipy matplotlib pandas
python day1_ode_model.py
python day2_parameter_estimation.py
```
