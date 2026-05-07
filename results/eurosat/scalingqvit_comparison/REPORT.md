# ScalingQViT vs QSKA-Hybrid 对比实验报告

**日期**: 2026-04-30
**状态**: 2/3 seeds 完成 (seed 42, 1337)；seed 2024 仍在运行
**数据集**: m-EuroSAT 13 波段 Sentinel-2，500 样本/类，stratified 80/10/10 split

---

## 1. 实验动机

ScalingQViT 是一个来自医学影像领域的 QViT 实现，其核心思路是用 **Givens 旋转网络**参数化正交矩阵来替代标准 ViT 的 Q/K 线性投影。它与我们的 QSKA-Hybrid 共享同一个底层 primitive（Givens 旋转 ≡ RBS 门），但注意力施加在**空间补丁轴**上，而非光谱波段组轴。

这个比较直接回答了我们论文的核心问题：**同一类量子 primitive，放在空间轴上 vs 光谱轴上，哪个在多光谱 EO 数据上更有效？**

---

## 2. ScalingQViT 原始代码分析

### 2.1 代码来源

- 文件：`ScalingQViT-medical-data.zip`（~4GB，含数据）
- 核心代码：`QViT.py`（310 行）、`ViT.py`（268 行）、`train.py`（335 行）
- 原始应用场景：医学影像缩放定律研究（CMMD 乳腺造影、DDSM、WebVision-20）
- 发表状态：未找到对应的 arXiv 或期刊论文

### 2.2 架构核心

ScalingQViT 的 `QuantumSelfAttention` 类（`QViT.py` L49-148）实现了：

```
Q = O_q · x        （Givens 旋转网络，参数化 SO(E)）
K = O_k · x        （同结构，独立参数）
V = x              （无 V 投影——直接用原始输入）
scores = Q · K^T    （无 1/√d 缩放）
output = softmax(scores) · x
```

其中正交矩阵 O_q, O_k 各用 E(E-1)/2 个 Givens 旋转角度参数化。Givens 旋转按交替偶/奇分层排列（`_pair_layers`），默认深度 = E 层。

### 2.3 关键设计差异 vs QSKA-Hybrid

| 特性 | QSKA-Hybrid | ScalingQViT |
|---|---|---|
| 注意力轴 | 光谱波段组 (G=4) + 经典空间 (T=64) | 空间补丁 (N=65, 含 CLS) |
| 量子 primitive | Cherrat Q.O.L. butterfly (4 RBS 角/层) | Givens 旋转网络 (E(E-1)/2 角) |
| 注意力 score | Born 概率: \|φ^T M_W φ'\|² | 正交内积: (O_q x)(O_k x)^T |
| V 投影 | 有 (M_V 正交矩阵) | 无 (V = x) |
| 注意力缩放 | 无 (Born 概率已归一) | 无 (设计选择) |
| Patch embedding | Depthwise Conv2d (保留波段身份) | 标准 Conv2d (混合波段) |
| 分类方式 | Mean pool | CLS token |
| MLP 设计 | 逐波段组独立 (d→2d→d) | 标准 (E→4E→E) |

---

## 3. 实验设计与公平性

### 3.1 适配过程

ScalingQViT 原设计用于 RGB (3 通道) 224×224 医学影像。我们忠实移植了其架构到 `specqvit/scaling_qvit.py`，仅修改输入维度适配 EuroSAT：

- `num_channels`: 3 → 13 (m-EuroSAT 波段数)
- `patch_size`: 16 → 8 (适配 64×64 输入)
- `image_size`: 224 → 64
- `num_classes`: 2 → 10

**所有架构设计选择完全保留**：标准 Conv2d tokenizer（混合波段）、无 V 投影、无 1/√d 缩放、CLS token 分类、Pre-LN block。

### 3.2 参数匹配

| 模型 | embed_dim | num_layers | 参数量 | / QSKA-Hybrid | 在 peer band? |
|---|---|---|---|---|---|
| **QSKA-Hybrid** | G×d=4×4=16 | 4 | **8,699** | 1.00× | ✅ |
| **ScalingQViT** | **8** | **2** | **8,578** | **0.99×** | ✅ |
| ViT-Tiny* | 16 | 2 | 6,743 | 0.78× | ✅ |
| Cherrat-QViT-Spec | 16 | 4 | 7,095 | 0.82× | ✅ |

> ScalingQViT 与 QSKA-Hybrid 参数差仅 **121 个** (0.99×)。这是所有 peer 中最严格的参数匹配。

### 3.3 ScalingQViT 参数分解 (E=8, L=2)

```
patch_embeddings.weight    (8, 13, 8, 8)    = 6,656  ← Conv2d 占主导
patch_embeddings.bias      (8,)             =     8
cls_token                  (1, 1, 8)        =     8
pos_embedding              (1, 65, 8)       =   520
--- Layer 0 ---
  norm1                    (8,) × 2         =    16
  attn.params_q            (28,)            =    28  [量子]
  attn.params_k            (28,)            =    28  [量子]
  norm2                    (8,) × 2         =    16
  mlp.0 (Linear 8→32)     weight+bias       =   288
  mlp.3 (Linear 32→8)     weight+bias       =   264
--- Layer 1 ---
  (同上)                                     =   640
--- Head ---
  norm                     (8,) × 2         =    16
  head (Linear 8→10)      weight+bias       =    90
---------------------------------------------
量子参数: 112 (4 × 28 Givens 角度)
经典参数: 8,466
总计:     8,578
```

### 3.4 训练协议统一

所有模型使用完全相同的训练协议（`specqvit.train.TrainConfig`）：

| 项目 | 设置 |
|---|---|
| 优化器 | AdamW, weight_decay=1e-4 |
| 学习率 | 1e-3, cosine warmup (5 epochs) |
| 最大 epochs | 50 |
| Early stopping | patience=5 on val loss |
| Grad clip | 1.0 |
| Batch size | 64 |
| 增广 | H-flip + V-flip + Rot90 |
| 归一化 | Per-band z-score (train split 计算) |
| Data split | Stratified 80/10/10，**同一 seed 下所有模型共享同一 split** |
| 损失函数 | Cross-entropy |

### 3.5 公平性声明

- ✅ **参数匹配**: 0.99× (最严格 peer)
- ✅ **训练协议**: 完全统一 (optimizer, LR, schedule, early stop)
- ✅ **数据**: 同一 split, 同一增广, 同一归一化
- ✅ **配对比较**: 同一 seed 下同一 split → 支持配对统计检验
- ⚠️ **Tokenizer 不同**: ScalingQViT 用标准 Conv2d (混波段), QSKA 用 depthwise Conv2d (保留波段) — **这是各自架构设计的一部分，如实保留**
- ⚠️ **分类方式不同**: ScalingQViT 用 CLS token, QSKA 用 mean pool — **同上，如实保留**

---

## 4. 实验结果

### 4.1 逐 Seed 结果

#### Seed 42

| 模型 | Params | ACC | macro-F1 | AUC | Best epoch | Wall (s) |
|---|---|---|---|---|---|---|
| ViT-Tiny* | 6,743 | **0.906** | **0.906** | **0.991** | 44 | 1,343 |
| **QSKA-Hybrid** | **8,699** | **0.894** | **0.895** | **0.990** | 35 | 1,063 |
| Cherrat-QViT-Spec | 7,095 | 0.846 | 0.843 | 0.984 | 37 | 2,076 |
| **ScalingQViT** | **8,578** | **0.802** | **0.802** | **0.975** | 22 | 1,068 |

#### Seed 1337

| 模型 | Params | ACC | macro-F1 | AUC | Best epoch | Wall (s) |
|---|---|---|---|---|---|---|
| ViT-Tiny* | 6,743 | **0.918** | **0.918** | **0.994** | 39 | 1,219 |
| **QSKA-Hybrid** | **8,699** | **0.892** | **0.892** | **0.989** | 38 | 2,060 |
| **ScalingQViT** | **8,578** | **0.850** | **0.848** | **0.980** | 46 | 2,033 |
| Cherrat-QViT-Spec | 7,095 | 0.832 | 0.833 | 0.981 | 44 | 2,026 |

### 4.2 汇总 (2 seeds)

| 模型 | Params | Mean ACC | Mean F1 | Mean AUC | Δ ACC vs QSKA-H |
|---|---|---|---|---|---|
| ViT-Tiny* | 6,743 | 0.912 | 0.912 | 0.993 | +0.019 |
| **QSKA-Hybrid** | **8,699** | **0.893** | **0.893** | **0.990** | **—** |
| Cherrat-QViT-Spec | 7,095 | 0.839 | 0.838 | 0.982 | −0.054 |
| **ScalingQViT** | **8,578** | **0.826** | **0.825** | **0.977** | **−0.067** |

### 4.3 配对差异 (QSKA-Hybrid − ScalingQViT)

| Seed | QSKA-H ACC | ScalingQViT ACC | Δ |
|---|---|---|---|
| 42 | 0.894 | 0.802 | **+0.092** |
| 1337 | 0.892 | 0.850 | **+0.042** |
| **Mean** | **0.893** | **0.826** | **+0.067** |

两个 seed 上差距符号一致（均为正），量级 4.2–9.2 ACC 点。

---

## 5. 分析

### 5.1 排名与解读

```
排名:  ViT-Tiny* > QSKA-Hybrid > Cherrat-QViT-Spec ≈ ScalingQViT
       (经典空间)   (量子光谱      (量子空间         (量子空间
                    +经典空间)      Born概率)         Givens内积)
```

#### Finding 1: 光谱轴量子注意力 > 空间轴量子注意力

QSKA-Hybrid 在相同参数下一致地优于两种空间轴量子注意力方案：
- vs ScalingQViT: **+6.7 ACC** (mean), 参数比 0.99×
- vs Cherrat-QViT-Spec: **+5.4 ACC** (mean), 参数比 1.23×

#### Finding 2: 两种空间轴量子注意力都弱于经典 ViT

- ScalingQViT: −8.6 ACC vs ViT (mean)
- Cherrat-QViT-Spec: −7.3 ACC vs ViT (mean)

而 QSKA-Hybrid 与 ViT 的差距仅 −1.9 ACC (mean)。

#### Finding 3: ScalingQViT 的 "无 V, 无缩放" 设计是劣势

ScalingQViT 甚至略弱于 Cherrat-QViT-Spec (−1.3 ACC mean)，两者都做空间轴量子注意力，但 Cherrat 有 V 投影且用 Born 概率。这表明 V 投影和/或 Born 概率 score 是有益的。

#### Finding 4: ScalingQViT 收敛更早但精度更低

Seed 42 上 ScalingQViT 在 epoch 22 触发 early stop (val loss 不再改善)，而 QSKA-Hybrid 持续训练到 epoch 40。这暗示 ScalingQViT 的表达能力可能不足以继续从数据中学习。

### 5.2 参数效率分析

ScalingQViT 的参数分布存在显著不平衡：Conv2d patch embedding 占总参数的 **77.6%** (6,664/8,578)。相比之下，QSKA-Hybrid 的 depthwise tokenizer 只占很少参数（13 个 conv filter × patch²），更多参数分配给了注意力和 MLP。

这意味着 ScalingQViT 把大量参数"浪费"在 tokenizer 的波段混合上，留给注意力层的参数预算被挤压。但这是其设计的固有部分（标准 ViT 做法），不是实验不公平。

---

## 6. 代码实现记录

### 6.1 新建文件

- **`specqvit/scaling_qvit.py`** — 忠实移植的 ScalingQViT 模型 (288 行)
  - `ScalingQViTAttention`: Givens 旋转 Q/K 注意力
  - `ScalingQViTBlock`: Pre-LN transformer block
  - `ScalingQViTForEO`: 完整模型，适配 13 波段 64×64

### 6.2 修改文件

- **`experiments/run_meurosat_13b.py`** — 注册 ScalingQViT 到 MODEL_FACTORIES
  - `scaling_qvit`: E=8, L=2, 8,578 params (参数匹配配置)
  - `scaling_qvit_large`: E=10, L=4, 13,040 params (容量参考)

### 6.3 辅助文件

- **`experiments/verify_scalingqvit_params.py`** — 参数计数验证脚本

### 6.4 复现命令

```bash
# 验证参数计数
python experiments/verify_scalingqvit_params.py

# 运行完整对比实验 (CPU, ~12h for 3 seeds × 4 models × 50 epochs)
python experiments/run_meurosat_13b.py \
    --models qska_hybrid scaling_qvit vit cherrat_qvit \
    --seeds 42 1337 2024 \
    --epochs 50 --batch_size 64 --device cpu \
    --subsample 500 \
    --output_dir experiments/results/scalingqvit_comparison

# 恢复中断的运行 (跳过已完成的 seed/model)
python experiments/run_meurosat_13b.py \
    --models qska_hybrid scaling_qvit vit cherrat_qvit \
    --seeds 42 1337 2024 \
    --epochs 50 --batch_size 64 --device cpu \
    --subsample 500 \
    --output_dir experiments/results/scalingqvit_comparison \
    --resume
```

---

## 7. 待完成项

- [ ] Seed 2024 完成后更新结果 (当前仍在运行)
- [ ] 3-seed 完成后计算 bootstrap 95% CI + paired permutation test p 值 + Cohen's d
- [ ] 考虑跑 `scaling_qvit_large` (E=10, L=4, 13k params) 验证容量效应
- [ ] 确认 ScalingQViT 是否有发表的论文，以确定正确引用
- [ ] 将结果纳入论文 §2.1 + §4.1 (待讨论 framing)
