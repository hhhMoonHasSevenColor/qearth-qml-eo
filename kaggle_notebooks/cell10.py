BAND_GROUPS_G5         = [[0,1,2],[3,4,5],[6,7],[8,9,10,11,12],[13,14]]
BAND_GROUPS_G4_CONCAT  = [[0,1,2],[3,4,5],[6,7],[8,9,10,11,12,13,14]]
BAND_GROUPS_G4_S2ONLY  = [[0,1,2],[3,4,5],[6,7],[8,9,10,11,12]]

class BandPreservingTokenizer(nn.Module):
    def __init__(self, num_bands=15, patch_size=8, image_size=64):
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
    def __init__(self, num_bands=15, band_groups=BAND_GROUPS_G5, d=4, L=4,
                 num_classes=2, num_heads=2, spectral='butterfly'):
        super().__init__()
        self.bg = band_groups; self.G = len(band_groups); self.d = d; self.embed_dim = self.G*d
        self.tokenizer = BandPreservingTokenizer(num_bands=num_bands)
        self.band_proj = nn.ModuleList([nn.Linear(len(g),d) for g in band_groups])
        self.pos_embed = nn.Parameter(torch.zeros(1,64,self.embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList([QSKAHybridLayer(d=d,G=self.G,num_heads=num_heads,spectral=spectral) for _ in range(L)])
        self.mlps = nn.ModuleList([PerBandGroupMLP(self.G,d) for _ in range(L)])
        self.classifier = nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim,32),
                                         nn.GELU(), nn.Linear(32,num_classes))
    def forward(self, x):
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
    def __init__(self, num_bands=15, embed_dim=18, num_layers=4, num_heads=2, num_classes=2):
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
    'qska_g5_with_sar':       QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5),
    'qska_g4_on_15ch_concat': QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G4_CONCAT),
    'qska_g4_s2only':         QSKAHybridFlood(num_bands=13, band_groups=BAND_GROUPS_G4_S2ONLY),
    'qska_g5_no_spectral':    QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5, spectral='none'),
    'qska_g5_linear':         QSKAHybridFlood(num_bands=15, band_groups=BAND_GROUPS_G5, spectral='linear'),
    'vit_l4_h2_e18':          ViTFlood(num_bands=15, embed_dim=18, num_layers=4, num_heads=2),
}
print('[v6 param audit]')
counts = {k: _n(m) for k,m in _audit.items()}
for k,v in counts.items(): print(f'  {k:28s} {v:>7,}')
arch_tier = ['qska_g5_with_sar','qska_g5_no_spectral','qska_g5_linear','vit_l4_h2_e18']
ratio = max(counts[k] for k in arch_tier)/min(counts[k] for k in arch_tier)
print(f'  arch-tier max/min = {ratio:.3f}')
assert ratio < 1.10, f'matched-param violation arch tier: {ratio:.3f}'
ratio2 = counts['qska_g4_on_15ch_concat']/counts['qska_g4_s2only']
print(f'  g4-tier ratio    = {ratio2:.3f}')
assert 0.90 < ratio2 < 1.10
print('[v6 param audit] PASS')
