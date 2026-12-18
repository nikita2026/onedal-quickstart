# Instructions for AI coding agents

- Set up: `bash setup.sh` (installs pinned versions from requirements.txt).
- Run: `python train.py` (standard) and `python train.py --onedal` (oneDAL).
- Test: `pytest -v`.
- Keep scikit-learn pinned to 1.9.1: version 1.10.0 is not yet supported by scikit-learn-intelex 2026.3.0.
- `patch_sklearn()` must run before any `sklearn` model is imported.
- Docs live in `docs/` and are built with `mkdocs build --strict`.