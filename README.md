# steerfb

Point-set correspondence toolkit: SE(2)-invariant Fourier–Bessel features,
steerable rotation matching, partial assignment decoders, displacement-MRF
graph-cut / ICM optimisation, lineage (division-aware) matching, and a
point-benchmark pipeline.

## Environment

Requires Python 3.11. A conda environment file is provided:

```bash
conda env create -f environment.yml
conda activate steerfb-core
# CPU build of PyTorch (needed by the descriptor encoder and steerable matcher)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`environment.yml` installs numpy, scipy, networkx, pytest, pytest-timeout,
PyMaxflow 1.3.2, pycpd, pygmtools 0.6.0 (with easydict/appdirs), and rdata.
Optional: `traccuracy` (for the traccuracy-backed metrics in
`src/ctc_sequence_metrics.py`) and `numba` (JIT path in `src/matching.py`).

Run the test suite from the repository root:

```bash
python -m pytest -q
```

## Core API

```python
import numpy as np
from src.methods import POINT_METHODS, get_method

src = np.random.default_rng(0).normal(size=(20, 2))
tgt = src + np.array([1.0, 2.0])

# Hungarian head
matches = get_method("SteerFB+H")(src, tgt)

# MRF heads (ICM or graph cut)
res_icm = get_method("SteerFB+ICM")(src, tgt, graph_config={"backend": "dinic"})
res_gc = get_method("SteerFB+GC")(src, tgt, graph_config={"backend": "dinic"})
print(res_gc.matches, res_gc.final_energy)

# Available names
print(sorted(POINT_METHODS))
```

- `SteerFB+H` / `SteerFB+ICM` / `SteerFB+GC`: steerable Fourier–Bessel descriptor
  with the shared partial-assignment decoder or the displacement-MRF optimiser.
  `graph_config={"backend": "pymaxflow"}` uses the PyMaxflow min-cut backend;
  `"dinic"` is the dependency-free reference backend.
- `PS+H`, `PS+ICM`, `PS+GC`, `SC+H`, `SC+ICM`, `SC+GC`, `Coord+H`, `ZM+H`,
  `ICP+H`, `CPD-rigid+H`, `CPD-nonrigid+H`, `PS+H-0710`, `PS+H-shared`,
  `Legacy PS+GC`: comparator methods.
- `src.methods.get_method("SteerFB")` raises `KeyError`; pick a suffixed head.
- `src.lineage_matching.match_lineage`: division-aware ILP lineage solver.
- `src.matching.match_partial_hungarian`, `src.partial_assignment.assign`:
  one-to-one / partial assignment with dummy rejection costs.

Preset configuration: `configs/point_preset.json`.

## Point benchmark pipeline

The point benchmark builds verified point-input files from raw coordinates,
freezes the validation threshold, reruns the matchers, and aggregates results.

### 1. Raw data

Expected layout under a data root `DATA`:

```
DATA/cmu_house/house_frames_real.npy   # CMU House (111, 30, 2) float64
DATA/cmu_house/hotel_frames_real.npy   # CMU Hotel (101, 30, 2) uint16
DATA/chui_fish/fish_source.txt         # 91 x 2
DATA/chui_fish/fish_target.txt         # 91 x 2
DATA/plethodon/plethodon.rda           # geomorph plethodon data
```

Public sources (pinned commits):

- CMU House/Hotel landmarks: `https://codeload.github.com/CMACH508/2021-IA-GM/zip/5d4b8ea5f8bba52622a0db7906d66ff830c652bc`
  (`data/Cmu-hotel-house/house/houses/houseNNN` and `.../hotel/hotels/hotelNNN`,
  one coordinate file per frame).
- Chui–Rangarajan fish:
  `https://raw.githubusercontent.com/siavashk/pycpd/e5ca02d2501fb4b633c1664de939c336ffa2349e/data/fish_source.txt`
  and `.../fish_target.txt`.
- Plethodon:
  `https://raw.githubusercontent.com/geomorphR/geomorph/09c85c1a638396378f84bebcc2621714d9584e45/data/plethodon.rda`.

Prepare the raw data layout:

```bash
python scripts/prepare_raw_data.py --out DATA \
    --cmu-extracted /path/to/extracted/2021-IA-GM-5d4b8ea5f8bba52622a0db7906d66ff830c652bc \
    --fish-dir /path/to/fish_files \
    --plethodon-rda /path/to/plethodon.rda
```

### 2. Build point inputs and score maps

```bash
python -m point_benchmark.point_inputs_build --data-root DATA --out POINTS
```

This writes `POINTS/POINT_MANIFEST.json`, `POINTS/point_inputs/*.npz`, and
`POINTS/score_maps/*.json` (461 conditions over `cmu_hotel`, `chui_fish`,
`cmu_house` validation, and `plethodon`).

### 3. Freeze the RRWM validation threshold

Requires `pygmtools` 0.6.0:

```bash
python -m point_benchmark.point_freeze --points POINTS --out POINTS/RRWM_VALIDATION_FREEZE.json
```

### 4. Rerun matchers

Descriptor arm (requires `torch`):

```bash
python -m point_benchmark.point_rerun --points POINTS --repo . \
    --out ROWS/descriptor_rows.json --families descriptors
```

RRWM arm (requires `pygmtools` 0.6.0 and the frozen threshold):

```bash
python -m point_benchmark.point_rerun --points POINTS --repo . \
    --out ROWS/rrwm_rows.json --families rrwm
```

Use `--datasets chui_fish` and `--limit N` for a quick subset.

### 5. Aggregate results

```bash
python -m point_benchmark.point_table --points POINTS --rows ROWS --out ROWS/table.json
```

Optional: `--reference reference.csv` compares the table against a reference
CSV and exits non-zero on any mismatch.

### 6. Per-case scoring and CSV reports

```bash
python -m point_benchmark.point_matching --points POINTS --repo . \
    --output POINTS --family rrwm --group validation
python -m point_benchmark.point_score --output POINTS --report REPORT --stage freeze
python -m point_benchmark.point_score --output POINTS --report REPORT --stage score
```

`point_matching` runs one prediction family over a point-input directory and
writes terminal JSON records under `POINTS/point_predictions/`; `point_score`
aggregates them into CSV tables under `REPORT`.
