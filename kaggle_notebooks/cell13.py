MODEL_CTORS = {
    'qska_g5_with_sar':       lambda: QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5),
    'qska_g4_on_15ch_concat': lambda: QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G4_CONCAT),
    'qska_g4_s2only':         lambda: QSKAHybridFlood(num_bands=13, band_groups=BAND_GROUPS_G4_S2ONLY),
    'qska_g5_no_spectral':    lambda: QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5, spectral='none'),
    'qska_g5_linear':         lambda: QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5, spectral='linear'),
    'vit_l4_h2_e18':          lambda: ViTFlood(num_bands=15, embed_dim=18, num_layers=4, num_heads=2),
}
SEEDS = [42, 1337, 2024]; SIZES = [50, 100, 200]; EPOCHS = 40; BATCH = 64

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

def train_eval(model, Xtr, ytr, Xva, yva, Xte, yte, epochs=EPOCHS, lr=1e-3):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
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
    best_va_f1 = -1; best_state = None
    for ep in range(epochs):
        model.train()
        for xb,yb in tr_ld:
            xb,yb = xb.to(device), yb.to(device)
            opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()
        sched.step()
        ps,_,ls = eval_loader(va_ld)
        if len(np.unique(ls))>1:
            f1v = f1_score(ls, ps)
            if f1v > best_va_f1:
                best_va_f1 = f1v
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is not None: model.load_state_dict(best_state)
    ps,probs,ls = eval_loader(te_ld)
    f1 = f1_score(ls,ps); auc = roc_auc_score(ls,probs) if len(np.unique(ls))>1 else 0.5
    bacc = balanced_accuracy_score(ls,ps); cm = confusion_matrix(ls,ps)
    fnr = cm[1,0]/(cm[1,0]+cm[1,1]+1e-12) if cm.shape==(2,2) else float('nan')
    return {'f1':f1,'auc':auc,'balanced_acc':bacc,'fnr':fnr,'best_val_f1':best_va_f1}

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
                X_in = Xn[:, :13] if 's2only' in mname else Xn
                model = ctor()
                np_ = sum(p.numel() for p in model.parameters())
                m = train_eval(model,
                               X_in[idx_tr_sub], y[idx_tr_sub],
                               X_in[idx_va],     y[idx_va],
                               X_in[idx_te],     y[idx_te])
                wall = time.time()-t0
                print(f"  size={size} seed={seed} {mname:24s} p={np_:>6} "
                      f"F1={m['f1']:.3f} AUC={m['auc']:.3f} BAcc={m['balanced_acc']:.3f} "
                      f"FNR={m['fnr']:.3f} valF1={m['best_val_f1']:.3f} {wall:.0f}s")
                results.append({'size':size,'seed':seed,'model':mname,'n_params':np_,**m,'wall_s':wall})
            except Exception as e:
                print(f'  size={size} seed={seed} {mname}: FAIL {type(e).__name__}: {e}')
                results.append({'size':size,'seed':seed,'model':mname,'error':str(e)})

with open('/kaggle/working/sen12flood_results.json','w') as f:
    _json.dump(results, f, indent=2)
print(f'[v6] Saved {len(results)} runs to sen12flood_results.json')
