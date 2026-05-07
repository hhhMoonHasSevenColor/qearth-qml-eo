"""Quick parameter-count verification for ScalingQViT vs QSKA-Hybrid."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from specqvit.scaling_qvit import ScalingQViTForEO
from specqvit.qska import QSKAHybrid, QSKA

print("=" * 70)
print("Parameter count comparison: ScalingQViT vs QSKA-Hybrid")
print("=" * 70)

# ScalingQViT with different embed_dim configs
for E in [8, 10, 12, 16]:
    model = ScalingQViTForEO(embed_dim=E, num_layers=4, num_bands=13, num_classes=10, image_size=64)
    n = sum(p.numel() for p in model.parameters())
    x = torch.randn(2, 13, 64, 64)
    y = model(x)
    print(f"ScalingQViT E={E:2d} L=4: {n:>8d} params  | output={y.shape}  | / QSKA-H = {n/8699:.2f}x")

print()

# Reference models
qska_h = QSKAHybrid(num_bands=13, num_classes=10, image_size=64)
n_h = sum(p.numel() for p in qska_h.parameters())
print(f"QSKA-Hybrid:              {n_h:>8d} params  | 1.00x (reference)")

qska = QSKA(num_bands=13, num_classes=10, image_size=64, fast_simulation=True)
n_q = sum(p.numel() for p in qska.parameters())
print(f"QSKA (spectral-only):     {n_q:>8d} params  | {n_q/8699:.2f}x")

print()
print("--- ScalingQViT E=10 L=4 component breakdown ---")
model = ScalingQViTForEO(embed_dim=10, num_layers=4, num_bands=13, num_classes=10)
quantum_params = 0
classical_params = 0
for name, p in model.named_parameters():
    is_q = "params_q" in name or "params_k" in name
    tag = " [Q]" if is_q else ""
    print(f"  {name:40s}  {str(tuple(p.shape)):20s}  {p.numel():>6d}{tag}")
    if is_q:
        quantum_params += p.numel()
    else:
        classical_params += p.numel()
total = quantum_params + classical_params
print(f"\n  Quantum params:   {quantum_params}")
print(f"  Classical params: {classical_params}")
print(f"  TOTAL:            {total}")
print(f"  In peer band [0.3x, 3.0x] of QSKA-Hybrid (8699)? ", end="")
print("YES" if 0.3 * 8699 <= total <= 3.0 * 8699 else "NO")
