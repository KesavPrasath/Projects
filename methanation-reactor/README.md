# Methanation reactor

Model of a plug flow reactor that turns CO2 and hydrogen into methane, and a search for the operating point with the highest methane output.

`CO2 + 4 H2 <-> CH4 + 2 H2O`

Individual project for the course *Process Optimization*, Otto von Guericke University Magdeburg. The [notebook](methanation_reactor.ipynb) holds my solution; the task text is left out.

## Method
- Four concentration balances along the reactor, solved with `solve_ivp` (DOP853)
- Rate law with adsorption terms and chemical equilibrium
- Grid search over 31 × 31 points of temperature (100 to 800 K) and gas velocity (1 to 10 m/s)

## Results

| | Start | Grid optimum |
|---|---:|---:|
| Temperature | 550 K | 613 K |
| Gas velocity | 1 m/s | 10 m/s |
| Methane output | 0.985 mol/(m² s) | 9.66 mol/(m² s) |
| CO2 at the outlet | 0.50 % | 1.10 % |

## Known issues
- The target was at most 1 % CO2. The grid search does not enforce this limit, and its optimum misses it slightly.
- The optimum lies at the upper velocity bound, so it depends on the chosen range.
- In the two outlet tables after optimisation, the H2 row shows the CO2 mole fraction.
- In part c, pressure and length are passed to the objective function in swapped order, so the two reported optimum values are swapped too.

## Running it
`pip install numpy scipy matplotlib seaborn plotly beautifultable jupyter`
