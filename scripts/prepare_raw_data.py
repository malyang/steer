"""Prepare the raw point-set inputs from the public CMU House/Hotel, Chui-Rangarajan
fish, and geomorph Plethodon sources.

Raw layout written under ``--out`` (``--data-root`` feed target)::

    cmu_house/hotel_frames_real.npy   (101, 30, 2) uint16
    cmu_house/house_frames_real.npy   (111, 30, 2) float64
    chui_fish/fish_source.txt         (91, 2)
    chui_fish/fish_target.txt         (91, 2)
    plethodon/plethodon.rda           (R data)

Sources:

* CMU House/Hotel landmarks: mirror ``CMACH508/2021-IA-GM`` at commit
  ``5d4b8ea5f8bba52622a0db7906d66ff830c652bc``. The coordinates are the plain-text
  frame files ``data/Cmu-hotel-house/{house/houses,hotel/hotels}/<seq><nnn>``.
* Chui-Rangarajan fish: ``pycpd`` mirror at commit
  ``e5ca02d2501fb4b633c1664de939c336ffa2349e`` (``data/fish_source.txt``,
  ``data/fish_target.txt``).
* Plethodon: ``geomorphR/geomorph`` at commit
  ``09c85c1a638396378f84bebcc2621714d9584e45`` (``data/plethodon.rda``).

Example::

    python scripts/prepare_raw_data.py --downloads DIR --out DATA \\
        --cmu-extracted EXTRACTED_2021-IA-GM --fish-dir FISH_DIR --plethodon-rda FILE
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CMU_MIRROR_COMMIT = '5d4b8ea5f8bba52622a0db7906d66ff830c652bc'
CMU_MIRROR_ZIP = ('https://codeload.github.com/CMACH508/2021-IA-GM/zip/'
                  + CMU_MIRROR_COMMIT)
FISH_COMMIT = 'e5ca02d2501fb4b633c1664de939c336ffa2349e'
FISH_SOURCE_URL = ('https://raw.githubusercontent.com/siavashk/pycpd/'
                   + FISH_COMMIT + '/data/fish_source.txt')
FISH_TARGET_URL = ('https://raw.githubusercontent.com/siavashk/pycpd/'
                   + FISH_COMMIT + '/data/fish_target.txt')
PLETHODON_COMMIT = '09c85c1a638396378f84bebcc2621714d9584e45'
PLETHODON_URL = ('https://raw.githubusercontent.com/geomorphR/geomorph/'
                 + PLETHODON_COMMIT + '/data/plethodon.rda')


def build_cmu_arrays(extracted_root: Path):
    """Read ``house/houses/houseNNN`` and ``hotel/hotels/hotelNNN`` coordinate files."""
    base = Path(extracted_root) / 'data' / 'Cmu-hotel-house'
    out = {}
    for seq, folder in (('house', 'houses'), ('hotel', 'hotels')):
        files = sorted((base / seq / folder).glob(f'{seq}[0-9]*'))
        if not files:
            raise FileNotFoundError(f'no {seq} coordinate files under {base / seq / folder}')
        out[seq] = np.array([np.loadtxt(f, dtype=np.float64) for f in files])
    return out


def write_cmu(out_dir: Path, extracted_root: Path):
    arrays = build_cmu_arrays(extracted_root)
    dest = Path(out_dir) / 'cmu_house'
    dest.mkdir(parents=True, exist_ok=True)
    # Hotel frames are stored as integer pixel coordinates (uint16); house frames
    # keep float64 coordinates.
    np.save(dest / 'hotel_frames_real.npy', arrays['hotel'].astype(np.uint16))
    np.save(dest / 'house_frames_real.npy', arrays['house'].astype(np.float64))
    return dest


def write_fish(out_dir: Path, fish_dir: Path):
    dest = Path(out_dir) / 'chui_fish'
    dest.mkdir(parents=True, exist_ok=True)
    for name in ('fish_source.txt', 'fish_target.txt'):
        src = Path(fish_dir) / name
        if not src.is_file():
            raise FileNotFoundError(f'missing fish file: {src}')
        (dest / name).write_bytes(src.read_bytes())
    return dest


def write_plethodon(out_dir: Path, rda: Path):
    dest = Path(out_dir) / 'plethodon'
    dest.mkdir(parents=True, exist_ok=True)
    if not Path(rda).is_file():
        raise FileNotFoundError(f'missing plethodon.rda: {rda}')
    (dest / 'plethodon.rda').write_bytes(Path(rda).read_bytes())
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='raw-data root to write')
    ap.add_argument('--cmu-extracted', type=Path,
                    help='extracted CMACH508/2021-IA-GM mirror directory')
    ap.add_argument('--fish-dir', type=Path,
                    help='directory holding fish_source.txt and fish_target.txt')
    ap.add_argument('--plethodon-rda', type=Path, help='plethodon.rda file')
    args = ap.parse_args()
    if args.cmu_extracted:
        write_cmu(args.out, args.cmu_extracted)
    if args.fish_dir:
        write_fish(args.out, args.fish_dir)
    if args.plethodon_rda:
        write_plethodon(args.out, args.plethodon_rda)
    print(f'raw data written under {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
