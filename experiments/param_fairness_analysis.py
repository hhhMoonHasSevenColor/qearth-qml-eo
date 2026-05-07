"""Find parameter-matched configurations for ALL models at ~6,700 target."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from specqvit.qska import QSKAHybrid, QSKA
from specqvit.scaling_qvit import ScalingQViTForEO
from specqvit.baselines import CherratQViTSpec, ViTSmall

TARGET = 6743  # ViT-Tiny param count

print(f"TARGET: {TARGET} params (= ViT-Tiny)")
print()

# ViT-Tiny (reference)
m = ViTSmall(num_bands=13, num_classes=10, image_size=64)
print(f"ViT-Tiny (reference): {sum(p.numel() for p in m.parameters())} params")

print()
print("--- QSKA-Hybrid options (d, L, num_heads) ---")
for d in [3, 4]:
    for L in [2, 3, 4]:
        for nh in [1, 2]:
            try:
                m = QSKAHybrid(num_bands=13, num_classes=10, image_size=64,
                               d=d, L=L, num_heads=nh)
                n = sum(p.numel() for p in m.parameters())
                ratio = n / TARGET
                marker = " <<<" if 0.9 <= ratio <= 1.1 else ""
                print(f"  d={d} L={L} nh={nh}: {n:>7d}  ({ratio:.2f}x){marker}")
            except Exception as e:
                print(f"  d={d} L={L} nh={nh}: ERROR {e}")

print()
print("--- ScalingQViT options (embed_dim, num_layers) ---")
for E in [6, 7, 8]:
    for L in [1, 2, 3, 4]:
        m = ScalingQViTForEO(embed_dim=E, num_layers=L, num_bands=13)
        n = sum(p.numel() for p in m.parameters())
        ratio = n / TARGET
        marker = " <<<" if 0.9 <= ratio <= 1.1 else ""
        print(f"  E={E} L={L}: {n:>7d}  ({ratio:.2f}x){marker}")

print()
print("--- Cherrat-QViT options (d, L) ---")
for d in [8, 12, 16]:
    for L in [2, 3, 4]:
        try:
            m = CherratQViTSpec(num_bands=13, num_classes=10, image_size=64,
                                d=d, L=L)
            n = sum(p.numel() for p in m.parameters())
            ratio = n / TARGET
            marker = " <<<" if 0.9 <= ratio <= 1.1 else ""
            print(f"  d={d} L={L}: {n:>7d}  ({ratio:.2f}x){marker}")
        except Exception as e:
            print(f"  d={d} L={L}: ERROR {e}")
