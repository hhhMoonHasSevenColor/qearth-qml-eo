"""v8 full patch: applies first+second wave fairness fixes from the audit.
Run AFTER inspecting v7-probe log to fill in REAL_S2_PATTERN / REAL_S1_PATTERN below.

Edits in main ipynb (kaggle_qska_sen12flood.ipynb):
  cell-1  (markdown title): rewrite narrative to "design flexibility demo" (weak claim)
  cell-7  (loader): real filename pattern + ceiling print
  cell-11 (models): add forward mask=zero_sar support; slim _audit dict to 4 entries
  cell-13 (dead train_one cell): delete entirely
  cell-14 (training loop): 4-model MODEL_CTORS, F2-best-epoch, warmup, patience, 5 seeds
  cell-16 (aggregate): fix typo + correct C1 comparisons
"""
import json
from pathlib import Path

NB = Path(__file__).parent / "kaggle_qska_sen12flood.ipynb"

# ============================================================================
# FILLED IN FROM v7-probe RESULTS (2026-05-01)
# ============================================================================
# The probe confirmed the OLD pattern S2_<date>_<band>.tif was correct.
# The real bug was BAND_ORDER assumed 13 bands including B10, but the
# rhythmroy/SEN12FLOOD dataset has only 12 bands (no B10 — it's the cirrus
# band, dropped in surface-reflectance products). Every sample missing B10
# was hitting `sk['miss_band']` -> 2671/2671 skipped.
S2_FILENAME_PATTERN = "S2_{date}_{band}.tif"
S1_VV_PATTERN       = "{base}_corrected_VV.tif"
S1_VH_PATTERN       = "{base}_corrected_VH.tif"

# ============================================================================
# CELL CONTENTS
# ============================================================================

CELL1_MD = """# QSKA-Hybrid SEN12-FLOOD Pilot — architecture flexibility demonstration

**Position Paper supplementary experiment.**

This pilot demonstrates that QSKA-Hybrid's G-token design can accommodate a non-spectral modality (SAR) as an additional band-group token, **without breaking the rest of the spectral attention pipeline**. We do **not** claim that spectral-token > spatial-token on multimodal flood data — that comparison would require a separate study with proper SAR-aware architectural baselines.

**Pre-registered success criteria** (set before any results are seen):
1. `g5_with_sar` mean F2 ≥ `vit_l4_h2_e18` mean F2 − 0.03  (architecture survives the extension)
2. `g5_with_sar` mean F2 ≥ `g5_zero_sar` mean F2 + 0.02      (SAR token is being used)
3. `g5_with_sar` mean AUC ≥ 0.65                            (overall model is non-trivial)

If 1 fails: the design does not extend cleanly; demote pilot to limitation.
If only 2 fails: design is robust but SAR isn't useful here; report as honest negative.

**Setup:**
- Input: 64×64 chips with 14 channels (12 S2 + 2 S1). The rhythmroy/SEN12FLOOD distribution drops B10 (cirrus, atmospheric absorption band) standard for L2A surface-reflectance products.
- G = 5 band-groups: Visible (B01-B03) / Red-edge (B04-B06) / NIR (B07-B08) / SWIR+residual (B8A,B09,B11,B12) / **SAR (VV,VH)**
- Per-band z-score normalization (S2 and S1 normalized independently)
- Binary classification: flooded vs non-flooded chip
- Group-aware split by event-ID (no event leakage between train/val/test)
- 5 seeds × 3 sample sizes (50, 100, 200/class) per architecture

**Models compared (all matched-param, max/min ratio < 1.04×):**
1. `qska_g5_with_sar`     — G=5 with SAR token (main)
2. `qska_g5_zero_sar`     — same architecture, SAR input zeroed (clean ablation: SAR utility)
3. `qska_g5_no_spectral`  — G=5 without spectral attention path (quantum-component ablation)
4. `vit_l4_h2_e18`        — classical ViT-Tiny baseline (architecture sanity)

**Cross-architecture quantum baselines** (Cherrat-QViT-Hybrid, Papa-HQViT) **are evaluated on EuroSAT/IP in the main paper, §\\ref{sec:eurosat}** and §\\ref{sec:ip}. We do not repeat those comparisons here — this pilot's purpose is the G-token design extension, not quantum-vs-quantum architecture choice.

**Primary metric**: F2-score (recall-weighted, since missing a flood is operationally worse than a false alarm).
**Reported as sanity**: F1, AUC, BAcc, FNR.

**Compute**: ~3-5 hours on Kaggle T4 (longer if scheduled to P100 — PyTorch sm_70+ requirement forces CPU fallback).
"""

# Loader cell — uses S2_FILENAME_PATTERN; adds ceiling print + BAND_ORDER without B10
CELL7_LOADER = '''# Global pipeline constants (SEN12-FLOOD has 12 S2 bands — no B10)
N_S2      = 12
N_S1      = 2
NUM_BANDS = N_S2 + N_S1   # 14
S2_SLICE  = slice(0, N_S2)
S1_SLICE  = slice(N_S2, NUM_BANDS)

def load_sen12flood_real(root, max_per_class=2000, seed=0,
                         require_full_coverage=True, chip_size=64,
                         s1_max_days=15):
    """Load SEN12-FLOOD with corrected band list (v8).
    SEN12-FLOOD ships 12 S2 bands (no B10 cirrus band) + 2 S1 bands.
    s1_max_days: max time gap between S2 and matched S1; None disables threshold.
    """
    import rasterio
    from scipy.ndimage import zoom
    rng = np.random.default_rng(seed)
    s2_meta = _json.load(open(os.path.join(root,'S2list.json')))
    s1_meta = _json.load(open(os.path.join(root,'S1list.json')))
    # 12 S2 bands present in dataset (B10 is missing — surface reflectance product drops it).
    BAND_ORDER = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12']
    pos, neg = [], []; sk = {'no_s1':0,'shape':0,'miss_band':0,'rio':0,'s1_far':0}
    def s1_nearest(ev, date):
        evt = s1_meta.get(ev, {})
        cands = [(abs(np.datetime64(v['date']) - np.datetime64(date)), v['filename'])
                 for k,v in evt.items() if k.isdigit()]
        if not cands: return None, None
        dt, fn = sorted(cands)[0]
        return fn, dt
    for ev, meta in s2_meta.items():
        folder = os.path.join(root, meta.get('folder', ev))
        if not os.path.isdir(folder): continue
        for k, v in meta.items():
            if not k.isdigit(): continue
            if require_full_coverage and not v.get('FULL-DATA-COVERAGE', False): continue
            date = v['date']; label = bool(v['FLOODING'])
            band_paths = [os.path.join(folder, S2_PATTERN.format(ev=ev, date=date, band=b)) for b in BAND_ORDER]
            if not all(os.path.exists(p) for p in band_paths):
                sk['miss_band']+=1; continue
            try:
                arrs = []
                for p in band_paths:
                    with rasterio.open(p) as src: arrs.append(src.read(1).astype(np.float32))
                ref_h, ref_w = arrs[1].shape
                arrs = [zoom(a,(ref_h/a.shape[0], ref_w/a.shape[1]),order=1) if a.shape!=(ref_h,ref_w) else a for a in arrs]
                s2 = np.stack(arrs, axis=0)
                if s2.shape[1]<chip_size or s2.shape[2]<chip_size: sk['shape']+=1; continue
                cy,cx = (s2.shape[1]-chip_size)//2, (s2.shape[2]-chip_size)//2
                s2 = s2[:, cy:cy+chip_size, cx:cx+chip_size]
            except Exception: sk['rio']+=1; continue
            base, dt = s1_nearest(ev, date)
            if base is None: sk['no_s1']+=1; continue
            if s1_max_days is not None and dt > np.timedelta64(s1_max_days,'D'):
                sk['s1_far']+=1; continue
            vv_p = os.path.join(folder, S1_VV_PATTERN.format(base=base))
            vh_p = os.path.join(folder, S1_VH_PATTERN.format(base=base))
            if not (os.path.exists(vv_p) and os.path.exists(vh_p)): sk['no_s1']+=1; continue
            try:
                with rasterio.open(vv_p) as src: vv = src.read(1).astype(np.float32)
                with rasterio.open(vh_p) as src: vh = src.read(1).astype(np.float32)
                if vv.shape[0]<chip_size or vv.shape[1]<chip_size: sk['shape']+=1; continue
                cy,cx = (vv.shape[0]-chip_size)//2, (vv.shape[1]-chip_size)//2
                s1 = np.stack([vv[cy:cy+chip_size,cx:cx+chip_size],
                               vh[cy:cy+chip_size,cx:cx+chip_size]], axis=0)
            except Exception: sk['rio']+=1; continue
            (pos if label else neg).append((np.concatenate([s2,s1],axis=0), ev))
    print(f'[v8 loader] pos={len(pos)} neg={len(neg)} skipped={sk}')
    n_avail = min(len(pos), len(neg))
    print(f'[v8 ceiling] available_n_per_class = {n_avail}; cap requested = {max_per_class}')
    if n_avail < 4:
        raise RuntimeError(f'Too few samples to build a pilot: {n_avail}/class')
    n = min(n_avail, max_per_class)
    rng.shuffle(pos); rng.shuffle(neg)
    pos, neg = pos[:n], neg[:n]
    X = np.stack([c for c,_ in pos]+[c for c,_ in neg], axis=0)
    y = np.array([1]*n+[0]*n, dtype=np.int64)
    g = np.array([gid for _,gid in pos]+[gid for _,gid in neg], dtype=object)
    n_g_pos = len(set(gid for _,gid in pos)); n_g_neg = len(set(gid for _,gid in neg))
    print(f'[v8 loader] balanced n={n} per class; events: pos={n_g_pos} neg={n_g_neg}')
    assert n_g_pos>=4 and n_g_neg>=4, f'too few groups: pos={n_g_pos} neg={n_g_neg}'
    return X, y, g

# v8 patterns (filled by inject_v8.py from probe results)
S2_PATTERN     = __S2_PATTERN__
S1_VV_PATTERN  = __S1_VV_PATTERN__
S1_VH_PATTERN  = __S1_VH_PATTERN__

if SEN12_ROOT is not None:
    X, y, groups = load_sen12flood_real(SEN12_ROOT, seed=0, max_per_class=2000)
else:
    raise RuntimeError('SEN12_ROOT not found in /kaggle/input')
print(f'[v8] X={X.shape}, pos={int(y.sum())}/{len(y)}, n_groups={len(np.unique(groups))}')
'''

# Models cell — adds zero_sar flag to QSKAHybridFlood.forward; slim _audit
CELL11_MODELS = '''# Band groups for 14-channel input (12 S2 + 2 S1; no B10).
# S2 bands order: B01,B02,B03 | B04,B05,B06 | B07,B08 | B8A,B09,B11,B12 | (S1) VV,VH
BAND_GROUPS_G5 = [[0,1,2],[3,4,5],[6,7],[8,9,10,11],[12,13]]
assert len(BAND_GROUPS_G5) == 5
assert sum(len(g) for g in BAND_GROUPS_G5) == NUM_BANDS, f'band groups cover {sum(len(g) for g in BAND_GROUPS_G5)} but NUM_BANDS={NUM_BANDS}'

class BandPreservingTokenizer(nn.Module):
    def __init__(self, num_bands=NUM_BANDS, patch_size=8, image_size=64):
        super().__init__()
        self.conv = nn.Conv2d(num_bands, num_bands, patch_size, patch_size, groups=num_bands)
    def forward(self, x):
        return self.conv(x).flatten(2).transpose(1,2)

def butterfly_d4(t):
    M = torch.eye(4, dtype=t.dtype, device=t.device)
    for idx,(i,j) in enumerate([(0,2),(1,3),(0,1),(2,3)]):
        c,s = torch.cos(t[idx]), torch.sin(t[idx])
        ri,rj = M[i].clone(), M[j].clone()
        M = M.clone(); M[i] = c*ri-s*rj; M[j] = s*ri+c*rj
    return M

class QSKAFastLayer(nn.Module):
    def __init__(self, d=4):
        super().__init__()
        self.V_params = nn.Parameter(torch.randn(4)*0.01)
        self.W_params = nn.Parameter(torch.randn(4)*0.01)
    def forward(self, phi):
        Mv,Mw = butterfly_d4(self.V_params), butterfly_d4(self.W_params)
        Vp = phi @ Mv.T
        n = torch.linalg.vector_norm(phi, dim=-1).clamp(min=1e-12)
        u = phi/n.unsqueeze(-1)
        a = ((u @ Mw) @ u.transpose(-2,-1))**2
        return F.softmax(a, dim=-1) @ Vp

class PerBandGroupMLP(nn.Module):
    def __init__(self, G, d):
        super().__init__()
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d,4*d), nn.GELU(), nn.Linear(4*d,d))
            for _ in range(G)])
    def forward(self, phi):
        return torch.stack([m(phi[...,g,:]) for g,m in enumerate(self.mlps)], dim=-2)

class QSKAHybridLayer(nn.Module):
    def __init__(self, d=4, G=5, num_heads=2, spectral='butterfly'):
        super().__init__()
        self.G = G; self.embed_dim = G*d; self.spectral = spectral
        if spectral == 'butterfly':   self.spec = QSKAFastLayer(d=d)
        elif spectral == 'linear':    self.spec = nn.Linear(d, d, bias=False)
        elif spectral == 'none':      self.spec = None
        else: raise ValueError(spectral)
        self.spatial_norm = nn.LayerNorm(self.embed_dim)
        self.spatial_attn = nn.MultiheadAttention(self.embed_dim, num_heads, batch_first=True)
    def forward(self, phi):
        B,T,G,d = phi.shape
        if self.spec is not None:
            phi = phi + self.spec(phi)
        flat = phi.reshape(B,T,self.embed_dim)
        norm = self.spatial_norm(flat)
        out,_ = self.spatial_attn(norm,norm,norm,need_weights=False)
        flat = flat + out
        return flat.reshape(B,T,G,d)

class QSKAHybridFlood(nn.Module):
    def __init__(self, num_bands=NUM_BANDS, band_groups=BAND_GROUPS_G5, d=4, L=4,
                 num_classes=2, num_heads=2, spectral='butterfly', zero_sar=False):
        super().__init__()
        self.bg = band_groups; self.G = len(band_groups); self.d = d; self.embed_dim = self.G*d
        self.zero_sar = zero_sar
        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands)
        self.band_proj = nn.ModuleList([nn.Linear(len(g),d) for g in band_groups])
        self.pos_embed = nn.Parameter(torch.zeros(1,64,self.embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList([QSKAHybridLayer(d=d,G=self.G,num_heads=num_heads,spectral=spectral) for _ in range(L)])
        self.mlps = nn.ModuleList([PerBandGroupMLP(self.G,d) for _ in range(L)])
        self.classifier = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim,32),
                                         nn.GELU(), nn.Linear(32,num_classes))
    def forward(self, x):
        # zero_sar: same architecture as g5_with_sar but SAR input channels are
        # masked to 0 BEFORE tokenization. This isolates "SAR token utility"
        # while keeping params, gradients, and band-group structure identical.
        if self.zero_sar:
            x = x.clone(); x[:, S1_SLICE] = 0.0
        tk = self.tokenizer(x)
        ph = [self.band_proj[i](tk[..., g]) for i,g in enumerate(self.bg)]
        phi = torch.stack(ph, dim=-2)
        flat = phi.reshape(phi.shape[0],64,self.embed_dim) + self.pos_embed
        phi = flat.reshape(phi.shape[0],64,self.G,self.d)
        for layer, mlp in zip(self.layers, self.mlps):
            phi = phi + mlp(layer(phi))
        pooled = phi.reshape(phi.shape[0],64,self.embed_dim).mean(dim=1)
        return self.classifier(pooled)

class ViTFlood(nn.Module):
    def __init__(self, num_bands=NUM_BANDS, embed_dim=18, num_layers=4, num_heads=2, num_classes=2):
        super().__init__()
        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands)
        self.proj = nn.Linear(num_bands, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1,64,embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(embed_dim, num_heads, dim_feedforward=embed_dim*2,
                                            batch_first=True, norm_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Linear(embed_dim, num_classes)
    def forward(self, x):
        z = self.tokenizer(x); z = self.proj(z) + self.pos_embed
        return self.head(self.transformer(z).mean(dim=1))

def _n(m): return sum(p.numel() for p in m.parameters())
_audit = {
    'qska_g5_with_sar':    QSKAHybridFlood(),
    'qska_g5_zero_sar':    QSKAHybridFlood(zero_sar=True),
    'qska_g5_no_spectral': QSKAHybridFlood(spectral='none'),
    'vit_l4_h2_e18':       ViTFlood(),
}
print('[v8 param audit]')
counts = {k: _n(m) for k,m in _audit.items()}
for k,v in counts.items(): print(f'  {k:24s} {v:>7,}')
ratio = max(counts.values()) / min(counts.values())
print(f'  global max/min = {ratio:.3f}')
assert ratio < 1.10, f'matched-param violation: {ratio:.3f}'
print('[v8 param audit] PASS')
'''

# Normalize cell — use the global S2_SLICE/S1_SLICE constants
CELL9_NORM = '''def fit_normalize_train(X_train, s2_idx=None, s1_idx=None):
    s2_idx = s2_idx if s2_idx is not None else S2_SLICE
    s1_idx = s1_idx if s1_idx is not None else S1_SLICE
    s2m = X_train[:, s2_idx].mean(axis=(0,2,3),keepdims=True)
    s2s = X_train[:, s2_idx].std (axis=(0,2,3),keepdims=True).clip(min=1e-6)
    s1m = X_train[:, s1_idx].mean(axis=(0,2,3),keepdims=True)
    s1s = X_train[:, s1_idx].std (axis=(0,2,3),keepdims=True).clip(min=1e-6)
    return s2m, s2s, s1m, s1s

def apply_norm(X, s2m,s2s,s1m,s1s, s2_idx=None, s1_idx=None):
    s2_idx = s2_idx if s2_idx is not None else S2_SLICE
    s1_idx = s1_idx if s1_idx is not None else S1_SLICE
    Xn = X.copy()
    Xn[:, s2_idx] = (Xn[:, s2_idx]-s2m)/s2s
    Xn[:, s1_idx] = (Xn[:, s1_idx]-s1m)/s1s
    return Xn
print(f'[v8] Normalization wired to S2_SLICE={S2_SLICE}, S1_SLICE={S1_SLICE}; fit per-fold inside training loop.')
'''

# Empty out the dead train_one cell
CELL13_DEAD = '# (cell-13 was dead train_one code from v5 era; removed in v8)\n'

# Training loop — F2 selection, warmup, patience, 5 seeds
CELL14_TRAIN = '''from sklearn.metrics import fbeta_score
from torch.optim.lr_scheduler import LambdaLR

MODEL_CTORS = {
    'qska_g5_with_sar':    lambda: QSKAHybridFlood(),
    'qska_g5_zero_sar':    lambda: QSKAHybridFlood(zero_sar=True),
    'qska_g5_no_spectral': lambda: QSKAHybridFlood(spectral='none'),
    'vit_l4_h2_e18':       lambda: ViTFlood(),
}
SEEDS    = [42, 1337, 2024, 7, 11]
SIZES    = [50, 100, 200]
EPOCHS   = 60
WARMUP   = 5
PATIENCE = 15
BATCH    = 64

class FloodDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32); self.y = y.astype(np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return torch.from_numpy(self.X[i]), int(self.y[i])

def stratified_subsample(y, n_per_class, seed):
    rng = np.random.default_rng(seed); keep = []
    for c in np.unique(y):
        idx = np.where(y==c)[0]; rng.shuffle(idx); keep.extend(idx[:n_per_class])
    return np.array(sorted(keep))

def group_aware_split(groups, y, seed, test_frac=0.15, val_frac=0.15):
    n = len(groups); idx = np.arange(n)
    g1 = GroupShuffleSplit(1, test_size=test_frac, random_state=seed)
    trv, te = next(g1.split(idx,y,groups))
    g2 = GroupShuffleSplit(1, test_size=val_frac/(1-test_frac), random_state=seed)
    sub_tr, sub_va = next(g2.split(trv, y[trv], groups[trv]))
    tr, va = trv[sub_tr], trv[sub_va]
    assert not (set(groups[tr]) & set(groups[te]))
    assert not (set(groups[tr]) & set(groups[va]))
    assert not (set(groups[va]) & set(groups[te]))
    return tr, va, te

def warmup_cosine(epoch):
    """Linear warmup for first WARMUP epochs, then cosine to 0 over EPOCHS-WARMUP."""
    if epoch < WARMUP:
        return (epoch + 1) / WARMUP
    p = (epoch - WARMUP) / max(1, EPOCHS - WARMUP)
    return 0.5 * (1 + np.cos(np.pi * p))

def train_eval(model, Xtr, ytr, Xva, yva, Xte, yte, lr=1e-3):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = LambdaLR(opt, warmup_cosine)
    tr_ld = DataLoader(FloodDataset(Xtr,ytr), batch_size=BATCH, shuffle=True)
    va_ld = DataLoader(FloodDataset(Xva,yva), batch_size=BATCH, shuffle=False)
    te_ld = DataLoader(FloodDataset(Xte,yte), batch_size=BATCH, shuffle=False)
    def eval_loader(ld):
        model.eval(); ps,probs,ls = [],[],[]
        with torch.no_grad():
            for xb,yb in ld:
                xb = xb.to(device); lo = model(xb)
                p = F.softmax(lo,dim=-1)[:,1].cpu().numpy()
                ps.append(lo.argmax(-1).cpu().numpy()); probs.append(p); ls.append(yb.numpy())
        return np.concatenate(ps), np.concatenate(probs), np.concatenate(ls)
    best_va_f2 = -1; best_state = None; bad = 0
    for ep in range(EPOCHS):
        model.train()
        for xb,yb in tr_ld:
            xb,yb = xb.to(device), yb.to(device)
            opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()
        sched.step()
        ps,_,ls = eval_loader(va_ld)
        if len(np.unique(ls))>1:
            f2v = fbeta_score(ls, ps, beta=2)
            if f2v > best_va_f2:
                best_va_f2 = f2v; bad = 0
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
    if best_state is not None: model.load_state_dict(best_state)
    ps,probs,ls = eval_loader(te_ld)
    f1 = f1_score(ls,ps); f2 = fbeta_score(ls,ps,beta=2)
    auc = roc_auc_score(ls,probs) if len(np.unique(ls))>1 else 0.5
    bacc = balanced_accuracy_score(ls,ps); cm = confusion_matrix(ls,ps)
    fnr = cm[1,0]/(cm[1,0]+cm[1,1]+1e-12) if cm.shape==(2,2) else float('nan')
    return {'f1':f1,'f2':f2,'auc':auc,'balanced_acc':bacc,'fnr':fnr,'best_val_f2':best_va_f2}

results = []
for size in SIZES:
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        idx_tr, idx_va, idx_te = group_aware_split(groups, y, seed=seed)
        sub = stratified_subsample(y[idx_tr], n_per_class=size, seed=seed)
        idx_tr_sub = idx_tr[sub]
        stats = fit_normalize_train(X[idx_tr_sub])
        Xn = apply_norm(X, *stats)
        print(f'[split] n_tr={len(idx_tr_sub)} n_va={len(idx_va)} n_te={len(idx_te)} '
              f'g_tr={len(set(groups[idx_tr_sub]))} g_te={len(set(groups[idx_te]))}')
        for mname, ctor in MODEL_CTORS.items():
            torch.manual_seed(seed); t0 = time.time()
            try:
                model = ctor()
                np_ = sum(p.numel() for p in model.parameters())
                m = train_eval(model,
                               Xn[idx_tr_sub], y[idx_tr_sub],
                               Xn[idx_va],     y[idx_va],
                               Xn[idx_te],     y[idx_te])
                wall = time.time()-t0
                print(f"  size={size} seed={seed} {mname:22s} p={np_:>6} "
                      f"F2={m['f2']:.3f} F1={m['f1']:.3f} AUC={m['auc']:.3f} "
                      f"FNR={m['fnr']:.3f} valF2={m['best_val_f2']:.3f} {wall:.0f}s")
                results.append({'size':size,'seed':seed,'model':mname,'n_params':np_,**m,'wall_s':wall})
            except Exception as e:
                print(f'  size={size} seed={seed} {mname}: FAIL {type(e).__name__}: {e}')
                results.append({'size':size,'seed':seed,'model':mname,'error':str(e)})

with open('/kaggle/working/sen12flood_results.json','w') as f:
    _json.dump(results, f, indent=2)
print(f'[v8] Saved {len(results)} runs to sen12flood_results.json')
'''

# Aggregate cell — fixed comparisons (g5_with_sar vs g5_zero_sar, vs vit)
CELL16_AGG = '''from collections import defaultdict
agg = defaultdict(list)
for r in results:
    if 'error' in r: continue
    agg[(r['size'], r['model'])].append((r['f2'], r['f1'], r['auc'], r['balanced_acc'], r['fnr']))

print(f'{"size":>5s} {"model":>22s} {"F2":>13s} {"F1":>13s} {"AUC":>13s} {"BAcc":>13s} {"FNR":>10s}')
for size in SIZES:
    for m in MODEL_CTORS:
        v = agg.get((size, m), [])
        if not v: continue
        v = np.array(v)
        means, stds = v.mean(axis=0), v.std(axis=0)
        print(f'{size:>5d} {m:>22s} '
              f'{means[0]:.3f}±{stds[0]:.3f}  {means[1]:.3f}±{stds[1]:.3f}  '
              f'{means[2]:.3f}±{stds[2]:.3f}  {means[3]:.3f}±{stds[3]:.3f}  '
              f'{means[4]:.3f}')

print()
print('=== Pre-registered comparisons (mean F2 across seeds) ===')
def mean_f2(model, size):
    vs = [r['f2'] for r in results if r.get('size')==size and r.get('model')==model and 'f2' in r]
    return float(np.mean(vs)) if vs else float('nan')

print('Criterion 1 (architecture survives extension):  g5_with_sar F2 >= vit F2 - 0.03')
print('Criterion 2 (SAR token is used):                g5_with_sar F2 >= g5_zero_sar F2 + 0.02')
print('Criterion 3 (model is non-trivial):             g5_with_sar AUC >= 0.65')
print()
for size in SIZES:
    g5    = mean_f2('qska_g5_with_sar',    size)
    g5z   = mean_f2('qska_g5_zero_sar',    size)
    g5ns  = mean_f2('qska_g5_no_spectral', size)
    vit   = mean_f2('vit_l4_h2_e18',       size)
    g5_auc = float(np.mean([r['auc'] for r in results if r.get('size')==size and r.get('model')=='qska_g5_with_sar' and 'auc' in r]))
    print(f'  n={size}:')
    print(f'    g5_with_sar={g5:.3f}  vit={vit:.3f}  delta={g5-vit:+.3f}  C1_pass={g5 >= vit - 0.03}')
    print(f'    g5_with_sar={g5:.3f}  g5_zero_sar={g5z:.3f}  delta={g5-g5z:+.3f}  C2_pass={g5 >= g5z + 0.02}')
    print(f'    g5_with_sar AUC={g5_auc:.3f}  C3_pass={g5_auc >= 0.65}')
    print(f'    quantum-spec ablation: g5_with_sar={g5:.3f}  g5_no_spectral={g5ns:.3f}  delta={g5-g5ns:+.3f}')
'''


def find_cell_by_marker(nb, marker):
    """Find cell index whose source contains the given marker substring."""
    for i, c in enumerate(nb['cells']):
        if c.get('cell_type') != 'code': continue
        s = ''.join(c.get('source', []))
        if marker in s: return i
    return None


def main():
    print(f'Loading {NB}')
    nb = json.load(open(NB, encoding='utf-8'))
    print(f'  {len(nb["cells"])} cells')

    # Cell 1 (markdown) — narrative
    # Find the markdown cell with the title (contains "QSKA-Hybrid")
    for i, c in enumerate(nb['cells']):
        if c.get('cell_type') == 'markdown' and 'QSKA-Hybrid' in ''.join(c.get('source', [])) and 'SEN12-FLOOD' in ''.join(c.get('source', [])):
            print(f'  patch cell[{i}] (markdown title) -> v8 narrative')
            c['source'] = CELL1_MD.splitlines(keepends=True)
            break

    # Loader cell (was probe in v7); replace with real-pattern loader
    li = find_cell_by_marker(nb, 'load_sen12flood_real') or find_cell_by_marker(nb, 'v7-probe')
    if li is None:
        raise SystemExit('Could not locate loader cell')
    src = (CELL7_LOADER
        .replace('__S2_PATTERN__',    repr(S2_FILENAME_PATTERN))
        .replace('__S1_VV_PATTERN__', repr(S1_VV_PATTERN))
        .replace('__S1_VH_PATTERN__', repr(S1_VH_PATTERN)))
    print(f'  patch cell[{li}] (loader)')
    nb['cells'][li]['source'] = src.splitlines(keepends=True)
    nb['cells'][li]['outputs'] = []
    nb['cells'][li]['execution_count'] = None

    # Normalize cell
    ni = find_cell_by_marker(nb, 'fit_normalize_train')
    if ni is not None:
        print(f'  patch cell[{ni}] (normalize)')
        nb['cells'][ni]['source'] = CELL9_NORM.splitlines(keepends=True)
        nb['cells'][ni]['outputs'] = []
        nb['cells'][ni]['execution_count'] = None

    # Models cell
    mi = find_cell_by_marker(nb, 'QSKAHybridFlood')
    print(f'  patch cell[{mi}] (models)')
    nb['cells'][mi]['source'] = CELL11_MODELS.splitlines(keepends=True)
    nb['cells'][mi]['outputs'] = []
    nb['cells'][mi]['execution_count'] = None

    # Dead train_one cell
    di = find_cell_by_marker(nb, 'def train_one(')
    if di is not None:
        print(f'  blank cell[{di}] (dead train_one)')
        nb['cells'][di]['source'] = [CELL13_DEAD]
        nb['cells'][di]['outputs'] = []
        nb['cells'][di]['execution_count'] = None

    # Training loop cell
    ti = find_cell_by_marker(nb, 'MODEL_CTORS')
    print(f'  patch cell[{ti}] (training)')
    nb['cells'][ti]['source'] = CELL14_TRAIN.splitlines(keepends=True)
    nb['cells'][ti]['outputs'] = []
    nb['cells'][ti]['execution_count'] = None

    # Aggregate cell
    ai = find_cell_by_marker(nb, 'C1 comparisons') or find_cell_by_marker(nb, 'agg = defaultdict')
    print(f'  patch cell[{ai}] (aggregate)')
    nb['cells'][ai]['source'] = CELL16_AGG.splitlines(keepends=True)
    nb['cells'][ai]['outputs'] = []
    nb['cells'][ai]['execution_count'] = None

    json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'Wrote: {NB}')


if __name__ == '__main__':
    main()
