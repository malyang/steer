"""Build point-set inputs (``POINT_MANIFEST.json`` + ``point_inputs/*.npz`` +
``score_maps/*.json``) from the raw coordinate datasets.

    python -m point_benchmark.point_inputs_build \
        --data-root DATA --out OUT [--datasets ...]

Expected raw layout under ``--data-root``::

    cmu_house/hotel_frames_real.npy   (101 frames x 30 landmarks x 2, uint16)
    cmu_house/house_frames_real.npy   (frames x 30 landmarks x 2)
    chui_fish/fish_source.txt         (91 points x 2)
    chui_fish/fish_target.txt         (91 points x 2)
    plethodon/plethodon.rda           (geomoph R data: 12 landmarks x 2 coords x 40 specimens)

Conditions built:

* ``cmu_hotel`` — ``gaps = [10, 30, 50, 70, 90]``, ``stride = 10``,
  ``max_pairs_per_gap = 10`` gives 30 frame pairs; each pair appears at target
  rotations 0/30/60/90/150 degrees, for **150 conditions**. The 30 landmark ids
  are the ground truth.
* ``chui_fish`` — five rotations (0/30/60/90/150) of the target, **5 conditions**.
* ``cmu_house`` — six *validation* conditions: source is ``house_frames_real.npy``
  frame 0, target frame 20, each independently centred/scaled, rotations 0/90,
  deletion of 2 rows from source, target, or both.
* ``plethodon`` — 20 disjoint specimen pairs x 3 deletion patterns x 5 rotations
  = **300 conditions**.

Nothing here reads a prediction or a score. The score map is the identity
correspondence of the landmark ids (Hotel/fish) or the surviving-id
correspondence (house validation / plethodon); both are read off the
construction, so a rebuilt case carries its own truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 'steerfb-point-inputs/1'
SEED = 4220

VALIDATION_RULE = ('House mean case edge F1; ties broken by the smaller tau; '
                   'scaled soft scores sqrt(n1*n2), dummy endpoint score tau/2 each')

VALIDATION_NOTE = ('row order of the validation inputs is a fixed permutation of the '
                   'house frame order; rebuilt cases are compared as point sets, not bytes')

PLETHODON_NOTE = ('row order and the two deleted landmark ids per side are drawn from the '
                  'single default_rng(4220) stream, in the order the generator uses: House '
                  'consumes three choice/permutation pairs first (including the (0,0) '
                  'condition, where nothing is dropped), then the pairing is drawn, then '
                  "each pair's deletions and row orders. Coordinates are taken from the raw "
                  'landmarks first and normalised afterwards. The pairing is checked against '
                  'the species/site labels in plethodon.rda.')

VALIDATION_SPECS = [
    # case stem, angle, source rows dropped, target rows dropped
    ('house_val_d0-0_a0', 0., (), ()),
    ('house_val_d0-0_a90', 90., (), ()),
    ('house_val_d2-0_a0', 0., (9, 24), ()),
    ('house_val_d2-0_a90', 90., (9, 24), ()),
    ('house_val_d2-2_a0', 0., (2, 17), (11, 21)),
    ('house_val_d2-2_a90', 90., (2, 17), (11, 21)),
]

HOTEL_GAPS = (10, 30, 50, 70, 90)
HOTEL_STRIDE = 10
HOTEL_MAX_PAIRS = 10
HOTEL_ANGLES = (0., 30., 60., 90., 150.)
FISH_ANGLES = (0., 30., 60., 90., 150.)
VALIDATION_ANGLES = (0., 90.)
PLETHODON_ANGLES = (0., 45., 90., 135., 180.)
PLETHODON_DELETIONS = ((0, 0), (2, 0), (2, 2))
PLETHODON_PREPROCESSING = ('independent retained-set centroid/RMS, no GT Procrustes; '
                           'row order drawn from the generator seed 4220')


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(Path(p).read_bytes())


def rotate_points(pts, angle_deg, center=None):
    """Rotate points about ``center`` (default: the centroid)."""
    if not angle_deg:
        return np.array(pts, dtype=np.float64, copy=True)
    theta = np.radians(angle_deg)
    if center is None:
        center = np.asarray(pts, dtype=np.float64).mean(axis=0)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return (np.asarray(pts, dtype=np.float64) - center) @ R.T + center


def unit_shape(points):
    """Centre on the centroid and scale to unit RMS."""
    P = np.asarray(points, dtype=np.float64)
    c = P.mean(axis=0)
    rms = np.sqrt(((P - c) ** 2).sum(axis=1).mean())
    return (P - c) / rms


# ------------------------------------------------------------------ raw readers
def read_hotel(data_root: Path):
    path = Path(data_root) / 'cmu_house' / 'hotel_frames_real.npy'
    if not path.is_file():
        raise FileNotFoundError(f'hotel frames not found: {path}')
    frames = np.load(path).astype(np.float64)      # uint16 on disk; centre in float
    if frames.ndim != 3 or frames.shape[2] != 2:
        raise ValueError(f'hotel frames must be (T, N, 2): {frames.shape}')
    return frames, path


def read_fish(data_root: Path):
    d = Path(data_root) / 'chui_fish'
    src, tgt = d / 'fish_source.txt', d / 'fish_target.txt'
    for p in (src, tgt):
        if not p.is_file():
            raise FileNotFoundError(f'fish points not found: {p}')
    a, b = np.loadtxt(src), np.loadtxt(tgt)
    for name, arr in (('fish_source', a), ('fish_target', b)):
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f'{name} must be (N, 2): {arr.shape}')
    return a, b, (src, tgt)


def read_house(data_root: Path):
    path = Path(data_root) / 'cmu_house' / 'house_frames_real.npy'
    if not path.is_file():
        raise FileNotFoundError(f'house frames not found: {path}')
    return np.load(path).astype(np.float64), path


# --------------------------------------------------------------------- builders
def hotel_cases(data_root: Path):
    frames, path = read_hotel(data_root)
    out = []
    for gap in HOTEL_GAPS:
        starts = list(range(0, len(frames) - gap, HOTEL_STRIDE))[:HOTEL_MAX_PAIRS]
        for start in starts:
            for angle in HOTEL_ANGLES:
                out.append(dict(
                    dataset='cmu_hotel', purpose='test',
                    case_id=f"hotel_s{start:03d}_g{gap:02d}_a{int(angle):03d}",
                    source=np.array(frames[start], copy=True),
                    target=rotate_points(frames[start + gap], angle),
                    gt=[[i, i] for i in range(frames.shape[1])],
                    meta=dict(dataset='cmu_hotel', frame_src=start, frame_tgt=start + gap,
                              gap=gap, extra_rotation_deg=float(angle),
                              raw_source=str(path.name),
                              raw_sha256=sha_file(path))))
    return out


def fish_cases(data_root: Path):
    a, b, paths = read_fish(data_root)
    n = min(len(a), len(b))
    out = []
    for angle in FISH_ANGLES:
        out.append(dict(
            dataset='chui_fish', purpose='test',
            case_id=f"fish_a{int(angle):03d}",
            source=np.array(a, copy=True), target=rotate_points(b, angle),
            gt=[[i, i] for i in range(n)],
            meta=dict(dataset='chui_fish', pair='fish', extra_rotation_deg=float(angle),
                      raw_source=';'.join(p.name for p in paths),
                      raw_sha256=';'.join(sha_file(p) for p in paths))))
    return out


def validation_cases(data_root: Path):
    """The six RRWM-threshold conditions: house frame 0 -> frame 20, deletion variants."""
    frames, path = read_house(data_root)
    made = []
    for case_id, angle, drop_src, drop_tgt in VALIDATION_SPECS:
        src = frames[0]
        tgt = rotate_points(frames[20], angle)
        keep_src = np.array([i for i in range(len(src)) if i not in drop_src], dtype=int)
        keep_tgt = np.array([i for i in range(len(tgt)) if i not in drop_tgt], dtype=int)
        src, tgt = src[keep_src], tgt[keep_tgt]
        # Normalise each side from its own retained set.
        tgt = unit_shape(tgt)
        src = unit_shape(src)
        # Ground truth is the landmark identity, not the row position: after a deletion the
        # surviving rows sit at different positions on each side, so pair by frame row id.
        pos_tgt = {int(fid): j for j, fid in enumerate(keep_tgt)}
        gt = [[i, pos_tgt[int(fid)]] for i, fid in enumerate(keep_src)
              if int(fid) in pos_tgt]
        made.append(dict(
            dataset='cmu_house', purpose='validation', case_id=case_id,
            source=src, target=tgt, gt=gt,
            kept_source=[int(i) for i in keep_src],
            kept_target=[int(i) for i in keep_tgt],
            meta=dict(dataset='cmu_house', frame_src=0, frame_tgt=20,
                      extra_rotation_deg=float(angle), drop_source=len(drop_src),
                      drop_target=len(drop_tgt), raw_source=str(path.name),
                      preprocessing='independent retained-set centroid/RMS, no GT Procrustes',
                      raw_sha256=sha_file(path))))
    return made


def new_shape_cases(data_root: Path, rng):
    """House validation + Plethodon, replayed from the generator's RNG order.

    The draws come from one shared stream and the order matters:

      1. House first: three ``choice`` + two ``permutation`` per deletion pair
         (including (0,0), where the choice keeps every landmark).
      2. Then ``permutation(40).reshape(20, 2)`` for the pairing.
      3. Per pair, per deletion pair, per angle: the row order is drawn once per
         deletion pair and reused across the five angles.
      4. Coordinates: index the raw 12 landmarks first, then ``unit_shape`` on
         the retained set, then rotate the target.

    The draws run over landmarks on one side (12), not over the 40 specimens.
    """
    import rdata
    rda = data_root / 'plethodon' / 'plethodon.rda'
    house_path = data_root / 'cmu_house' / 'house_frames_real.npy'
    for p_ in (rda, house_path):
        if not p_.is_file():
            raise FileNotFoundError(f'raw input missing: {p_}')

    made = []

    def emit(base_id, dataset, purpose, s, t, angles, **meta):
        for ds, dt in PLETHODON_DELETIONS:
            left = np.sort(rng.choice(len(s), len(s) - ds, replace=False))
            right = np.sort(rng.choice(len(t), len(t) - dt, replace=False))
            left = left[rng.permutation(len(left))]
            right = right[rng.permutation(len(right))]
            src = unit_shape(s[left])
            tgt = unit_shape(t[right])
            pos = {fid: n for n, fid in enumerate(right)}
            gt = [[n, pos[fid]] for n, fid in enumerate(left) if fid in pos]
            for angle in angles:
                # Bare rotation matrix on the already-normalised target.
                rad = np.deg2rad(angle)
                rot = np.asarray([[np.cos(rad), -np.sin(rad)],
                                  [np.sin(rad), np.cos(rad)]])
                made.append(dict(
                    dataset=dataset, purpose=purpose,
                    case_id=f'{base_id}_d{ds}-{dt}_a{angle:g}',
                    source=src, target=tgt @ rot.T, gt=gt,
                    meta=dict(dataset=dataset, pair_id=base_id, angle=angle,
                              delete_source=ds, delete_target=dt,
                              preprocessing=PLETHODON_PREPROCESSING, **meta)))

    house = np.load(house_path, allow_pickle=False)
    if house.ndim != 3 or house.shape[1:] != (30, 2):
        raise ValueError(f'House array shape {house.shape} is not (N, 30, 2)')
    emit('house_val', 'cmu_house', 'validation', house[0], house[20], (0., 90.),
         raw_sha256=sha_file(house_path))

    data = rdata.conversion.convert(rdata.parser.parse_file(rda))['plethodon']
    coords = np.asarray(data['land'])
    if coords.shape != (12, 2, 40):
        raise ValueError(f'plethodon land shape {coords.shape} is not 12x2x40')
    specimens = ([str(v) for v in data['land'].coords['dim_2'].values]
                 if 'dim_2' in data['land'].coords else [str(i + 1) for i in range(40)])
    species = [str(v) for v in data['species']] if 'species' in data else [''] * 40
    site = [str(v) for v in data['site']] if 'site' in data else [''] * 40
    pairing = rng.permutation(40).reshape(20, 2)
    pairing_rows = []
    for k, (i, j) in enumerate(pairing):
        base_id = f'plethodon_pair{k + 1:02}'
        pairing_rows.append(dict(
            pair_id=base_id, specimen_source=specimens[i], specimen_target=specimens[j],
            source_index=int(i), target_index=int(j),
            species_source=species[i], species_target=species[j],
            site_source=site[i], site_target=site[j]))
        emit(base_id, 'plethodon', 'test',
             coords[:, :, i], coords[:, :, j], PLETHODON_ANGLES,
             source_specimen=specimens[i], target_specimen=specimens[j],
             seed=SEED, raw_source=rda.name, raw_sha256=sha_file(rda))
    return made, pairing_rows


def plethodon_cases(data_root: Path, rng=None):
    """Plethodon alone; the draws use the same stream (House consumed first)."""
    if rng is None:
        rng = np.random.default_rng(SEED)
        new_shape_cases(data_root, rng)          # consume House first
    made, _ = new_shape_cases(data_root, rng)
    return [c for c in made if c['dataset'] == 'plethodon']


BUILDERS = {'cmu_hotel': hotel_cases, 'chui_fish': fish_cases, 'cmu_house': validation_cases,
            'plethodon': plethodon_cases}


# ------------------------------------------------------------------- serialising
def payload_hashes(source, target):
    """Per-array digests in the reader's convention: shape + dtype.str + bytes."""
    def one(a):
        a = np.ascontiguousarray(a)
        return sha_bytes(str(a.shape).encode() + a.dtype.str.encode() + a.tobytes())
    return dict(source=one(source), target=one(target))


def write_case(out_dir: Path, case, write_npz=True):
    cid = case['case_id']
    inp = out_dir / 'point_inputs' / f'{cid}.npz'
    sm = out_dir / 'score_maps' / f'{cid}.json'
    inp.parent.mkdir(parents=True, exist_ok=True)
    sm.parent.mkdir(parents=True, exist_ok=True)
    if write_npz:
        meta = dict(identity=dict(case_id=cid, dataset=case['dataset'],
                                  purpose=case['purpose'], seed=SEED,
                                  preprocessing=case['meta'].get('preprocessing',
                                                                  'raw coordinates')),
                    payload=payload_hashes(case['source'], case['target']))
        np.savez_compressed(inp, _meta=np.asarray(json.dumps(meta, sort_keys=True)),
                            source=case['source'], target=case['target'])
    truth = dict(GT=case['gt'], n_source=int(len(case['source'])),
                 n_target=int(len(case['target'])))
    sm.write_text(json.dumps(truth, indent=0) + '\n')
    extra = {k: v for k, v in case['meta'].items()
             if k not in ('dataset', 'raw_sha256')}
    return dict(case_id=cid, dataset=case['dataset'], purpose=case['purpose'],
                input=str(inp.relative_to(out_dir)), input_sha256=sha_file(inp),
                score_map=str(sm.relative_to(out_dir)), score_map_sha256=sha_file(sm),
                n_source=len(case['source']), n_target=len(case['target']),
                **extra, raw_sha256=case['meta'].get('raw_sha256'))


def build(data_root: Path, out_dir: Path, datasets=('cmu_hotel', 'chui_fish', 'cmu_house'),
          write_npz=True):
    out_dir = Path(out_dir)
    cases, rows = [], []
    # House + Plethodon share one RNG stream and must run in the original order, so they are
    # generated together and then filtered to whatever this call asked for.
    rng = np.random.default_rng(SEED)
    combined, pairing_rows = new_shape_cases(data_root, rng)
    for name in datasets:
        if name in ('cmu_house', 'plethodon'):
            made = [c for c in combined if c['dataset'] == name]
        else:
            made = BUILDERS[name](data_root)
        for case in made:
            cases.append(case)
            rows.append(write_case(out_dir, case, write_npz=write_npz))
    manifest = dict(schema=SCHEMA, seed=SEED,
                    validation_rule=VALIDATION_RULE,
                    RRWM_tau_grid=[0.0, 0.25, 0.5],
                    sources={k: sorted({r['raw_sha256'] for r in rows if r['dataset'] == k})
                             for k in datasets},
                    counts={k: sum(r['dataset'] == k for r in rows) for k in datasets},
                    validation_note=VALIDATION_NOTE, plethodon_note=PLETHODON_NOTE,
                    pairing=pairing_rows if 'plethodon' in datasets else [],
                    cases=rows)
    (out_dir / 'POINT_MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--datasets', nargs='+', default=list(BUILDERS), choices=list(BUILDERS))
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f'refusing to write into a non-empty directory: {args.out}')
    manifest = build(args.data_root, args.out, tuple(args.datasets))
    print(f'built {sum(manifest["counts"].values())} cases: {manifest["counts"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
