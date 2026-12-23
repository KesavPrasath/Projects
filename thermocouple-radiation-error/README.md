# Thermocouple radiation error

A thermocouple in hot air reads slightly too low, because it radiates heat to the cooler pipe wall. This MATLAB script estimates the true air temperature from a heat balance: heat gained by convection equals heat lost by radiation.

Written for a laboratory course on thermography, Otto von Guericke University Magdeburg, 2023 (experiment in a group of five).

| Input | Value |
|---|---|
| Thermocouple reading | 459.85 K |
| Pipe wall | 368.45 K |
| Air flow | 5.33 × 10⁻³ m³/s in a 50 mm pipe |
| Thermocouple diameter | 3 mm |

The script plots the error for emissivities from 0.05 to 0.5. At an emissivity of 0.3 the air is about 2.4 K hotter than the reading.

**Limitation:** the heat transfer coefficient uses a correlation for flow inside pipes, not for flow across a thin cylinder, so the result is an estimate.
