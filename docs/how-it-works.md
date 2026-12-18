# How it works

## The two lines

```python
from sklearnex import patch_sklearn
patch_sklearn()
```

`patch_sklearn()` swaps scikit-learn's own versions of supported algorithms for versions that run on **oneDAL**, the oneAPI Data Analytics Library. Your code does not change: you still write `from sklearn.ensemble import RandomForestClassifier`, and you get oneDAL underneath.

**The order matters:** call `patch_sklearn()` *before* importing scikit-learn models. If you import them first, they are not sped up, and nothing tells you.

## The software stack

```text
train.py                        your normal scikit-learn code
   └─ scikit-learn              the library you already know
       └─ Extension for Scikit-learn (sklearnex)   connects the two
           └─ oneDAL            optimized algorithms, part of oneAPI
               └─ CPU (all cores, wide math instructions)
```

## Training and inference

`train.py` times two steps for each model:

- **Training** (`fit`): the model learns from 160,000 example rows. This is the slow part, and where oneDAL helps most.
- **Inference** (`predict`): the trained model makes predictions on 40,000 rows it has never seen. This is how a model is used in practice, and oneDAL speeds it up too.

## Why it is faster

oneDAL's versions of these algorithms are written to use every core of the processor at once and its wide math instructions, which handle several numbers in one step. The results are equivalent; only the speed changes. That is why `train.py` prints accuracy next to each time.

## How to tell oneDAL really ran

`train.py --onedal` turns on logging. Each line like this one means an algorithm ran on oneDAL:

```text
INFO:sklearnex: sklearn.ensemble.RandomForestClassifier.fit: running accelerated version on CPU
```

Some algorithms, and some settings of supported ones, are not accelerated. In that case scikit-learn's own version runs instead (a "fallback"), and the log says so. Your code still works; it is just not faster.

## Learn more

- [Extension for Scikit-learn on GitHub](https://github.com/uxlfoundation/scikit-learn-intelex)
- [oneDAL on GitHub](https://github.com/uxlfoundation/oneDAL)