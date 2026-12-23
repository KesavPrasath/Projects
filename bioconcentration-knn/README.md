# Bioconcentration factor with kNN (in progress)

Predicts how strongly a chemical accumulates in organisms (log bioconcentration factor) from molecular descriptors, using k-nearest-neighbours regression. Course exercise for *Machine Learning in Chemical Engineering*, Otto von Guericke University Magdeburg.

The notebook scales the inputs, compares k from 1 to 22 with 13-fold cross-validation, and fits a final model.

## Known issues
- The cross-validation cell has stray characters after the `for` line and misses the import of `cross_validate`; seaborn is imported as `sn` but used as `sns`. It does not run as saved.
- The printed error (MSE 0.487) is measured on points that were also used for the final fit, so it is too optimistic.

The data set comes from the [MLCE book](https://github.com/edgarsmdn/MLCE_book) and is not included.
