# Classification — Examples

Deep-learning note
- The PyTorch MLP classifier now supports configurable hidden activation, hidden normalization, and weight initialization, in addition to the existing hidden-size and dropout controls.

These examples show how `daltoolboxdp` exposes Python classifiers, especially from the scikit-learn ecosystem, with the same training and prediction flow used in `daltoolbox`.

Across these examples, `predict()` returns a class-score table with one row per case and one column per class. When the Python backend exposes probabilities, those are returned directly; otherwise the package falls back to a compatible score representation so `evaluate()` can be used in the same way.

Use this section when you want to compare modeling behavior:

- neighborhood-based classification (`KNN`)
- probabilistic classification (`Naive Bayes`)
- margin-based classification (`SVC`)
- tree ensembles (`Random Forest`, `Gradient Boosting`)
- neural classification (`MLP`)

Scikit-learn
- [05_skcla_gb.md](05_skcla_gb.md) — Gradient Boosting: additive ensemble of trees fit to gradients of the loss.
- [06_skcla_gb_incremental.md](06_skcla_gb_incremental.md) — Gradient Boosting with incremental learning (`warm_start = TRUE`).

PyTorch
- [07_torch_cla_mlp.md](07_torch_cla_mlp.md) — PyTorch MLP classifier: neural classification with configurable static/dynamic validation and stopping rules.
- [08_torch_cla_mlp_dynamic_patience.md](08_torch_cla_mlp_dynamic_patience.md) — PyTorch MLP classifier with dynamic validation and patience-based early stopping.
- [09_torch_cla_mlp_incremental.md](09_torch_cla_mlp_incremental.md) — PyTorch MLP classifier with incremental learning (`incremental = TRUE` vs `FALSE`).
- [10_torch_tab_resnet.md](10_torch_tab_resnet.md) — PyTorch Tabular ResNet classifier with pre-normalized dense residual blocks.
- [11_torch_tab_fttransformer.md](11_torch_tab_fttransformer.md) — PyTorch FT-Transformer classifier for mixed numerical and categorical tabular data.
- [11_torch_tab_fttransformer.md](11_torch_tab_fttransformer.md) — PyTorch FT-Transformer classifier for mixed numerical and categorical tabular data.
