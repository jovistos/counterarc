# Agent Guidelines

## Running Tests

- For full-suite pytest runs, use `pytest-xdist` with single-threaded BLAS to utilize available CPU threads without oversubscribing NumPy/SciPy:
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -n auto
  ```
- For targeted single-file or debugging runs (e.g., `--pdb`), run pytest directly without `-n auto` (or pass `-n 0`) to avoid worker startup overhead.
