"""Automatic checks that the quickstart works."""
import subprocess
import sys

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier as StandardForest
from sklearnex.ensemble import RandomForestClassifier as OneDALForest


def test_quickstart_runs_on_onedal():
    """train.py --onedal finishes without errors, and oneDAL really ran."""
    result = subprocess.run(
        [sys.executable, "train.py", "--onedal"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "running accelerated version" in result.stderr


def test_onedal_gives_similar_accuracy():
    """oneDAL should be faster, not worse: accuracy within 2 points of standard."""
    X, y = make_classification(n_samples=5_000, n_features=20, random_state=0)
    standard = StandardForest(n_estimators=20, random_state=0).fit(X, y).score(X, y)
    onedal = OneDALForest(n_estimators=20, random_state=0).fit(X, y).score(X, y)
    assert abs(standard - onedal) < 0.02