# steerfb

## Environment

Requires Python 3.11.

```bash
conda env create -f environment.yml
conda activate steerfb-core
# CPU build of PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`environment.yml` installs numpy, scipy, networkx, pytest, pytest-timeout,
PyMaxflow 1.3.2, pycpd, pygmtools 0.6.0 (with easydict/appdirs), and rdata.
Optional: `traccuracy` (for the traccuracy-backed metrics in
`src/ctc_sequence_metrics.py`) and `numba` (JIT path in `src/matching.py`).

Verify the environment from the repository root:

```bash
python -m pytest -q
```
