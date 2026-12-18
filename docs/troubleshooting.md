# Troubleshooting

## `TypeError: logistic_regression_path() got an unexpected keyword argument 'callback_params'`

**Cause:** your scikit-learn is newer than the Extension for Scikit-learn supports. This happens with scikit-learn 1.10.0 and Extension for Scikit-learn 2026.3.0.
**Fix:** install the tested versions: `pip install -r requirements.txt`. This project pins scikit-learn to 1.9.1 for exactly this reason.

## No `running accelerated version` lines, and no speedup

**Cause:** scikit-learn models were imported before `patch_sklearn()` was called, so they were never swapped.
**Fix:** call `patch_sklearn()` first, then import from `sklearn`.

## Some lines say the original scikit-learn was used

**Cause:** that algorithm, or that combination of settings, is not accelerated by oneDAL, so scikit-learn's own version ran ("fallback").
**Fix:** nothing is broken. Check the [Extension for Scikit-learn on GitHub](https://github.com/uxlfoundation/scikit-learn-intelex) for the list of supported algorithms and settings.

## The speedup is smaller than in these docs

**Cause:** the speedup depends on the processor: its number of cores and the math instructions it supports.
**Fix:** none needed. Compare times on your own machine; don't compare with someone else's.