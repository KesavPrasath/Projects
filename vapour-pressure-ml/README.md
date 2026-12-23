# Vapour pressure prediction (in progress)

Predicts vapour pressure from temperature and molecular descriptors. Course project for *Machine Learning in Chemical Engineering*, Otto von Guericke University Magdeburg, 2023.

| Part | Status |
|---|---|
| Polynomial regression, one species (ethyl cyanoacetate) | Works. Degree 5 gives R² = 0.9999 on the data it was fitted to |
| Gaussian process regression | The Matérn kernel follows the data. The RBF kernel fails between the data points and needs better settings |
| kNN regression, all species | Stops with an error in the scaling step |
| Feature selection | Filter method works, wrapper method not run |
| Neural network | Training was interrupted, no result |
| PCA with linear regression | Written, not run |

There is no separate test set in the finished parts, so the R² value says nothing about new data.

The data set comes from the [MLCE book](https://edgarsmdn.github.io/MLCE_book/04_DNN_VLE.html) and is not included. The notebook expects `Vapor_pressures_rdkit_reduced_trainall.csv`.
