def load_sen12flood_real(root, max_per_class=2000, seed=0,
                         require_full_coverage=True, chip_size=64):
    import rasterio
    from scipy.ndimage import zoom
    rng = np.random.default_rng(seed)
    s2_meta = _json.load(open(os.path.join(root,'S2list.json')))
    s1_meta = _json.load(open(os.path.join(root,'S1list.json')))
    BAND_ORDER = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12']
    pos, neg = [], []; sk = {'no_s1':0,'shape':0,'miss_band':0,'rio':0}
    def s1_nearest(ev, date):
        evt = s1_meta.get(ev, {})
        cands = [(abs(np.datetime64(v['date']) - np.datetime64(date)), v['filename'])
                 for k,v in evt.items() if k.isdigit()]
        return sorted(cands)[0][1] if cands else None
    for ev, meta in s2_meta.items():
        folder = os.path.join(root, meta.get('folder', ev))
        if not os.path.isdir(folder): continue
        for k, v in meta.items():
            if not k.isdigit(): continue
            if require_full_coverage and not v.get('FULL-DATA-COVERAGE', False): continue
            date = v['date']; label = bool(v['FLOODING'])
            band_paths = [os.path.join(folder, f'S2_{date}_{b}.tif') for b in BAND_ORDER]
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
            base = s1_nearest(ev, date)
            if base is None: sk['no_s1']+=1; continue
            vv_p = os.path.join(folder, base+'_corrected_VV.tif')
            vh_p = os.path.join(folder, base+'_corrected_VH.tif')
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
    print(f'[v6 loader] pos={len(pos)} neg={len(neg)} skipped={sk}')
    n = min(len(pos), len(neg), max_per_class)
    rng.shuffle(pos); rng.shuffle(neg)
    pos, neg = pos[:n], neg[:n]
    X = np.stack([c for c,_ in pos]+[c for c,_ in neg], axis=0)
    y = np.array([1]*n+[0]*n, dtype=np.int64)
    g = np.array([gid for _,gid in pos]+[gid for _,gid in neg], dtype=object)
    n_g_pos = len(set(gid for _,gid in pos)); n_g_neg = len(set(gid for _,gid in neg))
    print(f'[v6 loader] balanced n={n} per class; events: pos={n_g_pos} neg={n_g_neg}')
    assert n_g_pos>=4 and n_g_neg>=4
    return X, y, g

if SEN12_ROOT is not None:
    X, y, groups = load_sen12flood_real(SEN12_ROOT, seed=0)
else:
    raise RuntimeError('SEN12_ROOT not found in /kaggle/input')
print(f'[v6] X={X.shape}, pos={int(y.sum())}/{len(y)}, n_groups={len(np.unique(groups))}')
