"""Patch kaggle_qska_sen12flood.ipynb -> v4: fail-fast + group-aware split + 探活."""
import json
from pathlib import Path

NB_PATH = Path(__file__).parent / 'kaggle_qska_sen12flood.ipynb'

CELL3_NEW = '''import os, json, time, glob, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score, confusion_matrix

# Smart device selection: T4 has CUDA capability 7.5, P100 has 6.0.
# Kaggle's pre-installed torch only supports sm_70+, so on P100 we must use CPU.
device = torch.device('cpu')
gpu_name = 'cpu (no GPU)'
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    cap_major, cap_minor = torch.cuda.get_device_capability(0)
    cap = cap_major * 10 + cap_minor
    if cap >= 70:
        device = torch.device('cuda')
        print(f'GPU compatible: {gpu_name} (sm_{cap}) -> using CUDA')
    else:
        print(f'WARNING: {gpu_name} has sm_{cap}, but Kaggle torch needs sm_70+; falling back to CPU')
print(f'Device: {device}, GPU: {gpu_name}')

# === 探活: deep listing of /kaggle/input so the next runner can SEE what mounted ===
def deep_list(root, max_depth=3, max_entries_per_dir=20):
    if not os.path.exists(root):
        print(f'  {root} does NOT exist')
        return
    for d_path, dirs, files in os.walk(root):
        depth = d_path[len(root):].count(os.sep)
        if depth > max_depth:
            dirs[:] = []
            continue
        indent = '  ' * (depth + 1)
        rel = os.path.relpath(d_path, root) if d_path != root else '.'
        n_files = len(files)
        n_dirs = len(dirs)
        print(f'{indent}{rel}/  ({n_dirs} subdirs, {n_files} files)')
        # Show a handful of files (bias to .csv/.json/.tif/.png — informative for format detection)
        files_sorted = sorted(files, key=lambda f: (0 if f.lower().endswith(('.csv', '.json', '.txt', '.md')) else 1, f))
        for f in files_sorted[:max_entries_per_dir]:
            print(f'{indent}  {f}')
        if n_files > max_entries_per_dir:
            print(f'{indent}  ... ({n_files - max_entries_per_dir} more files)')
        if depth == max_depth and n_dirs > 0:
            print(f'{indent}  [{n_dirs} subdirs not expanded — increase max_depth]')

print('\\n--- /kaggle/input contents (deep listing, depth=3) ---')
if os.path.exists('/kaggle/input'):
    for entry in sorted(os.listdir('/kaggle/input')):
        sub = os.path.join('/kaggle/input', entry)
        if os.path.isdir(sub):
            print(f'\\n>>> {entry}')
            deep_list(sub, max_depth=3, max_entries_per_dir=10)
else:
    print('  /kaggle/input does not exist (running locally?)')
'''

CELL5_NEW = '''CHIP_SIZE = 64
WATER_THRESHOLD_PCT = 5.0  # for Sen1Floods11 chip-aggregation: chip is flooded if >5% pixels are water

candidate_roots = [
    '/kaggle/input/sen12flood-flood-detection-dataset',
    '/kaggle/input/sen12flood',
    '/kaggle/input/sen12-flood',
    '/kaggle/input/sen12-flood-dataset',
    '/kaggle/input/sentinel12-flood',
    '/kaggle/input/sen1floods11',
    '/kaggle/input/sen1floods11-essentials',
]

# Auto-discovery — anything in /kaggle/input that has 'flood'/'sen12'/'sen1' in name
if os.path.exists('/kaggle/input'):
    for entry in sorted(os.listdir('/kaggle/input')):
        sub = os.path.join('/kaggle/input', entry)
        if os.path.isdir(sub) and ('flood' in entry.lower() or 'sen12' in entry.lower() or 'sen1' in entry.lower()):
            if sub not in candidate_roots:
                candidate_roots.append(sub)

data_root = None
data_format = None
for p in candidate_roots:
    if os.path.exists(p):
        data_root = p
        if 'sen1floods' in p.lower():
            data_format = 'sen1floods11'
        else:
            data_format = 'sen12flood'
        print(f'Found dataset at {p}, format: {data_format}')
        break

# === FAIL-FAST: no real flood dataset → raise immediately ===
# Prevents silent fallback to synthetic data (which produces trivially-separable
# 1.0 F1/AUC/BAcc and silently pollutes the experiment record).
# To run synthetic stress-test for arch debugging: set ALLOW_SYNTHETIC=1 in env.
if data_root is None:
    if os.environ.get('ALLOW_SYNTHETIC') == '1':
        print('WARNING: ALLOW_SYNTHETIC=1 — falling back to synthetic stress-test data.')
        print('         This is for architecture debugging only. Results MUST NOT be reported.')
        data_format = 'synthetic'
    else:
        raise RuntimeError(
            'No real flood dataset found under /kaggle/input/. Tried: '
            + ', '.join(candidate_roots)
            + '. Attach a SEN12-FLOOD or Sen1Floods11 Kaggle dataset to the notebook, '
            + 'or set ALLOW_SYNTHETIC=1 to run the architecture sanity-check.'
        )
'''

CELL6_NEW = '''def load_sen12flood(root, max_per_class=2000, seed=0):
    """Load SEN12-FLOOD chips. Per-event directories with S2/*.tif and S1/*.tif files.
    Returns (X, y, groups) where groups[i] = event-dir name (for GroupShuffleSplit).
    NOTE: label rule (B.2) is still the placeholder string-match — must be replaced
    with timestamp-vs-flood-window logic once the real dataset structure is confirmed
    via the探活 dump in the previous cell."""
    import rasterio
    rng = np.random.default_rng(seed)
    chips_pos, groups_pos = [], []
    chips_neg, groups_neg = [], []
    for evt_dir in sorted(os.listdir(root)):
        evt_path = os.path.join(root, evt_dir)
        if not os.path.isdir(evt_path):
            continue
        s2_files = sorted(glob.glob(os.path.join(evt_path, '**/S2*.tif'), recursive=True))
        s1_files = sorted(glob.glob(os.path.join(evt_path, '**/S1*.tif'), recursive=True))
        for s2_f in s2_files[:5]:
            try:
                with rasterio.open(s2_f) as src:
                    s2 = src.read().astype(np.float32)
                if s1_files:
                    with rasterio.open(s1_files[0]) as src:
                        s1 = src.read().astype(np.float32)
                else:
                    s1 = np.zeros((2, s2.shape[1], s2.shape[2]), dtype=np.float32)
                if s2.shape[1] != CHIP_SIZE:
                    s2 = s2[:, :CHIP_SIZE, :CHIP_SIZE]
                    s1 = s1[:, :CHIP_SIZE, :CHIP_SIZE]
                if s2.shape != (13, 64, 64) or s1.shape != (2, 64, 64):
                    continue
                chip = np.concatenate([s2, s1], axis=0)
                # Label: PLACEHOLDER — see TODO above
                if 'flood' in evt_dir.lower() or 'event' in evt_dir.lower():
                    chips_pos.append(chip); groups_pos.append(evt_dir)
                else:
                    chips_neg.append(chip); groups_neg.append(evt_dir)
            except Exception:
                continue
    print(f'  pos chips: {len(chips_pos)}, neg chips: {len(chips_neg)}')
    n_min = min(len(chips_pos), len(chips_neg), max_per_class)
    perm_pos = rng.permutation(len(chips_pos))
    perm_neg = rng.permutation(len(chips_neg))
    chips_pos = [chips_pos[i] for i in perm_pos[:n_min]]
    groups_pos = [groups_pos[i] for i in perm_pos[:n_min]]
    chips_neg = [chips_neg[i] for i in perm_neg[:n_min]]
    groups_neg = [groups_neg[i] for i in perm_neg[:n_min]]
    X = np.stack(chips_pos + chips_neg, axis=0)
    y = np.array([1] * n_min + [0] * n_min, dtype=np.int64)
    groups = np.array(groups_pos + groups_neg, dtype=object)
    return X, y, groups


def load_sen1floods11(root, max_per_class=2000, seed=0):
    """Load Sen1Floods11 with chip-level binary aggregation. Returns (X, y, groups)
    where groups[i] = region prefix from filename (Bolivia / Spain / ...) — used
    for GroupShuffleSplit so train and test never share an AOI."""
    import rasterio
    rng = np.random.default_rng(seed)
    chips_pos, groups_pos = [], []
    chips_neg, groups_neg = [], []
    s1_dir = os.path.join(root, 'S1')
    s2_dir = os.path.join(root, 'S2')
    label_dir = os.path.join(root, 'LabelHand')
    if not all(os.path.exists(d) for d in [s1_dir, s2_dir, label_dir]):
        for alt in ['v1.1/data', 'data']:
            alt_path = os.path.join(root, alt)
            if os.path.exists(alt_path):
                root = alt_path
                s1_dir = os.path.join(root, 'S1')
                s2_dir = os.path.join(root, 'S2')
                label_dir = os.path.join(root, 'LabelHand')
                break
    for fname in sorted(os.listdir(label_dir))[:6000]:
        if not fname.endswith('.tif'):
            continue
        try:
            base = fname.replace('LabelHand.tif', '')
            # group_id = region prefix (e.g. "Bolivia_103757_" -> "Bolivia")
            m = re.match(r'^([A-Za-z]+)_', base)
            group_id = m.group(1) if m else base
            with rasterio.open(os.path.join(label_dir, fname)) as src:
                mask = src.read(1)
            water_pct = (mask == 1).sum() * 100.0 / mask.size
            with rasterio.open(os.path.join(s2_dir, base + 'S2Hand.tif')) as src:
                s2 = src.read().astype(np.float32) / 10000.0
            with rasterio.open(os.path.join(s1_dir, base + 'S1Hand.tif')) as src:
                s1 = src.read().astype(np.float32)
            if s2.shape[0] < 13 or s1.shape[0] < 2:
                continue
            s2 = s2[:13]; s1 = s1[:2]
            H, W = s2.shape[1], s2.shape[2]
            if H < CHIP_SIZE or W < CHIP_SIZE:
                continue
            cy, cx = H // 2 - CHIP_SIZE // 2, W // 2 - CHIP_SIZE // 2
            s2 = s2[:, cy:cy+CHIP_SIZE, cx:cx+CHIP_SIZE]
            s1 = s1[:, cy:cy+CHIP_SIZE, cx:cx+CHIP_SIZE]
            chip = np.concatenate([s2, s1], axis=0)
            if chip.shape != (15, 64, 64):
                continue
            if water_pct > WATER_THRESHOLD_PCT:
                chips_pos.append(chip); groups_pos.append(group_id)
            else:
                chips_neg.append(chip); groups_neg.append(group_id)
        except Exception:
            continue
    print(f'  Sen1Floods11 chip-aggregated: pos={len(chips_pos)}, neg={len(chips_neg)}')
    n_min = min(len(chips_pos), len(chips_neg), max_per_class)
    perm_pos = rng.permutation(len(chips_pos))
    perm_neg = rng.permutation(len(chips_neg))
    chips_pos = [chips_pos[i] for i in perm_pos[:n_min]]
    groups_pos = [groups_pos[i] for i in perm_pos[:n_min]]
    chips_neg = [chips_neg[i] for i in perm_neg[:n_min]]
    groups_neg = [groups_neg[i] for i in perm_neg[:n_min]]
    X = np.stack(chips_pos + chips_neg, axis=0)
    y = np.array([1] * n_min + [0] * n_min, dtype=np.int64)
    groups = np.array(groups_pos + groups_neg, dtype=object)
    return X, y, groups


def synthetic_flood_data(n=600, seed=0):
    """Synthetic 15-channel chips — ARCHITECTURE SANITY CHECK ONLY.
    Trivially separable (3-6 sigma class-mean separation) → produces ~1.0 metrics.
    Will NOT be invoked unless ALLOW_SYNTHETIC=1 in env. Reports MUST flag synthetic origin."""
    rng = np.random.default_rng(seed)
    n_per = n // 2
    pos = rng.normal(0.5, 0.1, size=(n_per, 15, 64, 64)).astype(np.float32)
    pos[:, 8:13] += 0.4
    pos[:, 13:15] += 0.6
    neg = rng.normal(0.5, 0.1, size=(n_per, 15, 64, 64)).astype(np.float32)
    neg[:, 0:7] += 0.3
    X = np.concatenate([pos, neg], axis=0)
    y = np.array([1] * n_per + [0] * n_per, dtype=np.int64)
    # Each chip is its own "group" — synthetic has no AOI structure, so group split == random split
    groups = np.array([f'synth_{i}' for i in range(n)], dtype=object)
    print(f'  Synthetic data: {X.shape}, pos={n_per}, neg={n_per}')
    return X, y, groups


if data_format == 'sen12flood':
    X, y, groups = load_sen12flood(data_root)
elif data_format == 'sen1floods11':
    X, y, groups = load_sen1floods11(data_root)
elif data_format == 'synthetic':
    X, y, groups = synthetic_flood_data(n=600)
    print('  *** SYNTHETIC DATA — DO NOT REPORT THESE NUMBERS ***')
else:
    raise RuntimeError(f'Unknown data_format={data_format!r}; this should have been caught earlier.')

n_groups = len(np.unique(groups))
print(f'Total chips: {X.shape}, label balance: pos={y.sum()}, neg={(1-y).sum()}, '
      f'unique groups={n_groups}')
if n_groups < 4:
    raise RuntimeError(
        f'Only {n_groups} unique groups — GroupShuffleSplit needs >=4 (ideally >=10) '
        f'distinct AOIs/events to give a meaningful train/test split. Refusing to proceed.'
    )
'''

CELL13_NEW = '''MODEL_CTORS = {
    'qska_g5_with_sar':   lambda: QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5),
    'qska_g4_s2only':     lambda: QSKAHybridFlood(num_bands=13, band_groups=BAND_GROUPS_G4),
    'vit_tiny_g5':        lambda: ViTTinyFlood(num_bands=15, embed_dim=20),
}

SEEDS = [42, 1337, 2024]
SIZES = [50, 100, 200]
EPOCHS = 40

def group_aware_split(groups, y, seed, test_frac=0.15, val_frac=0.15):
    """Two-stage GroupShuffleSplit: groups never overlap between splits."""
    n = len(groups)
    idx_all = np.arange(n)
    # 1st split: trainval vs test
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(idx_all, y, groups))
    # 2nd split: train vs val (within trainval, by group)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    sub_train, sub_val = next(gss_val.split(trainval_idx, y[trainval_idx], groups[trainval_idx]))
    train_idx = trainval_idx[sub_train]
    val_idx = trainval_idx[sub_val]
    # Sanity: verify no group leakage
    g_train = set(groups[train_idx]); g_val = set(groups[val_idx]); g_test = set(groups[test_idx])
    assert not (g_train & g_test), f'GROUP LEAK train↔test: {g_train & g_test}'
    assert not (g_train & g_val),  f'GROUP LEAK train↔val: {g_train & g_val}'
    assert not (g_val & g_test),   f'GROUP LEAK val↔test: {g_val & g_test}'
    return train_idx, val_idx, test_idx

results = []
for size in SIZES:
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        # Group-aware split: AOI/event never shared between train and test
        idx_train, idx_val, idx_test = group_aware_split(groups, y, seed=seed)
        # Subsample train to `size` per class (within already-split train set)
        sub = stratified_subsample(y[idx_train], n_per_class=size, seed=seed)
        idx_train_sub = idx_train[sub]
        # Diagnostic — once per (size, seed)
        print(f'  [split] n_train={len(idx_train_sub)} n_val={len(idx_val)} n_test={len(idx_test)} '
              f'pos_test={int(y[idx_test].sum())}/{len(idx_test)} '
              f'unique_train_groups={len(set(groups[idx_train_sub]))} '
              f'unique_test_groups={len(set(groups[idx_test]))}')

        for model_name, ctor in MODEL_CTORS.items():
            torch.manual_seed(seed)
            t0 = time.time()
            try:
                X_in = X_norm[:, :13] if 's2only' in model_name else X_norm
                model = ctor()
                metrics = train_one(model, X_in[idx_train_sub], y[idx_train_sub],
                                     X_in[idx_test], y[idx_test], epochs=EPOCHS)
                n_params = sum(p.numel() for p in model.parameters())
                wall = time.time() - t0
                print(f'  size={size} seed={seed} {model_name:25s} params={n_params}  '
                      f'F1={metrics["f1"]:.4f} AUC={metrics["auc"]:.4f} BAcc={metrics["balanced_acc"]:.4f} '
                      f'FNR={metrics["fnr"]:.4f} wall={wall:.0f}s')
                results.append({'size': size, 'seed': seed, 'model': model_name, 'n_params': n_params,
                                **metrics, 'wall_s': wall,
                                'split': {'n_train': int(len(idx_train_sub)),
                                           'n_test': int(len(idx_test)),
                                           'unique_train_groups': len(set(groups[idx_train_sub])),
                                           'unique_test_groups': len(set(groups[idx_test]))}})
            except Exception as e:
                print(f'  size={size} seed={seed} {model_name}: FAIL {type(e).__name__}: {e}')
                results.append({'size': size, 'seed': seed, 'model': model_name, 'error': str(e)})

with open('/kaggle/working/sen12flood_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f'\\nSaved {len(results)} runs to /kaggle/working/sen12flood_results.json')
'''


def src_to_lines(src):
    """ipynb cell sources are arrays of lines, each ending in \\n except possibly the last."""
    lines = src.splitlines(keepends=True)
    # Remove trailing newline on last line to match ipynb convention
    return lines


with open(NB_PATH, encoding='utf-8') as f:
    nb = json.load(f)

# Map indices to new sources
patches = {3: CELL3_NEW, 5: CELL5_NEW, 6: CELL6_NEW, 13: CELL13_NEW}
for idx, new_src in patches.items():
    if nb['cells'][idx]['cell_type'] != 'code':
        raise SystemExit(f'cell {idx} is not code — refusing to patch')
    nb['cells'][idx]['source'] = src_to_lines(new_src)
    nb['cells'][idx]['outputs'] = []
    nb['cells'][idx]['execution_count'] = None

# Strip outputs from all cells (clean state for push)
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'] = []
        c['execution_count'] = None

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f'Patched {NB_PATH} — cells {sorted(patches)} replaced.')
