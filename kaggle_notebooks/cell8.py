def fit_normalize_train(X_train, s2_idx=slice(0,13), s1_idx=slice(13,15)):
    s2m = X_train[:, s2_idx].mean(axis=(0,2,3),keepdims=True)
    s2s = X_train[:, s2_idx].std (axis=(0,2,3),keepdims=True).clip(min=1e-6)
    s1m = X_train[:, s1_idx].mean(axis=(0,2,3),keepdims=True)
    s1s = X_train[:, s1_idx].std (axis=(0,2,3),keepdims=True).clip(min=1e-6)
    return s2m, s2s, s1m, s1s

def apply_norm(X, s2m,s2s,s1m,s1s, s2_idx=slice(0,13), s1_idx=slice(13,15)):
    Xn = X.copy()
    Xn[:, s2_idx] = (Xn[:, s2_idx]-s2m)/s2s
    Xn[:, s1_idx] = (Xn[:, s1_idx]-s1m)/s1s
    return Xn
print('[v6] Normalization will be fit per-fold inside training loop.')
