"""Train three common machine learning models, then use them to make predictions.
Time both steps.

Run it two ways and compare:
    python train.py            standard scikit-learn
    python train.py --onedal   scikit-learn sped up by oneDAL
"""
import argparse
import logging
import time

parser = argparse.ArgumentParser(description="Time three scikit-learn models.")
parser.add_argument("--onedal", action="store_true", help="speed up scikit-learn with oneDAL")
args = parser.parse_args()

if args.onedal:
    # Show a message each time a model runs on oneDAL.
    logging.getLogger("sklearnex").setLevel(logging.INFO)

    # Turn on oneDAL. This must happen BEFORE the scikit-learn models are imported.
    from sklearnex import patch_sklearn
    patch_sklearn()

from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Make a practice dataset: 200,000 rows, 50 columns, two classes.
X, y = make_classification(n_samples=200_000, n_features=50, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

models = [
    ("K-means clustering", KMeans(n_clusters=10, n_init=1, random_state=0)),
    ("Logistic regression", LogisticRegression(max_iter=200)),
    ("Random forest", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=0, n_jobs=-1)),
]

print("Mode:", "scikit-learn + oneDAL" if args.onedal else "standard scikit-learn")
print(f"Training on {len(X_train):,} rows, then predicting {len(X_test):,} new rows.")
for name, model in models:
    # Training: the model learns from the examples.
    start = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - start

    # Inference: the trained model makes predictions on rows it has never seen.
    start = time.time()
    predictions = model.predict(X_test)
    predict_seconds = time.time() - start

    if name == "K-means clustering":
        quality = "no accuracy (it groups rows, it doesn't predict labels)"
    else:
        accuracy = (predictions == y_test).mean()
        quality = f"accuracy {accuracy:.3f}"
    print(f"{name}: training {train_seconds:.2f} s, predictions {predict_seconds:.3f} s, {quality}")