# Quickstart: speed up scikit-learn with oneDAL

**Time:** about 5 minutes.
**Result:** three machine learning models trained and then used to make predictions, twice: once with standard scikit-learn and once sped up by oneDAL, with the times side by side.

## Before you start

You need **one** of these:

- **Easiest:** a GitHub account. You will use GitHub Codespaces, a ready-made machine in your browser. Nothing to install.
- **Your own machine:** Linux, macOS or Windows on an x86-64 processor, with Python 3.14.

## Step 1. Open a fresh machine

On this project's GitHub page, click **Code**, then the **Codespaces** tab, then **Create codespace on main**. Wait until a code editor with a terminal opens.

## Step 2. Set everything up with one command

In the terminal, type:

```bash
bash setup.sh
```

This installs exact, tested versions of scikit-learn and Intel's Extension for Scikit-learn, which runs on oneDAL.

**Expected output (last line):**

```text
Setup complete. Now run: python train.py, then python train.py --onedal
```

## Step 3. Train with standard scikit-learn

```bash
python train.py
```

**Expected output** (your times will differ):

```text
Mode: standard scikit-learn
Training on 160,000 rows, then predicting 40,000 new rows.
K-means clustering: training 0.95 s, predictions 0.005 s, no accuracy (it groups rows, it doesn't predict labels)
Logistic regression: training 0.15 s, predictions 0.004 s, accuracy 0.958
Random forest: training 23.24 s, predictions 0.058 s, accuracy 0.981
```

## Step 4. Train again with oneDAL

```bash
python train.py --onedal
```

**Expected output:** lines saying `running accelerated version on CPU`, which prove oneDAL is doing the work, then:

```text
Mode: scikit-learn + oneDAL
Training on 160,000 rows, then predicting 40,000 new rows.
K-means clustering: training 0.87 s, predictions 0.004 s, no accuracy (it groups rows, it doesn't predict labels)
Logistic regression: training 0.09 s, predictions 0.004 s, accuracy 0.958
Random forest: training 1.56 s, predictions 0.030 s, accuracy 0.981
```

Compare with Step 3: the **accuracy is the same**, and the times are shorter. Training speeds up the most; predictions are already fast, but the random forest's still speed up. How much depends on your processor.

## Step 5. Check it automatically (optional)

```bash
pytest -v
```

**Expected output:** `2 passed`.

## Next steps

- See what happens inside: [How it works](how-it-works.md).
- Hit a problem? [Troubleshooting](troubleshooting.md).