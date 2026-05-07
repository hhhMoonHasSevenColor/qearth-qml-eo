# Cherrat 2024 RetinaMNIST 复现实验（P1 第一步，R6 实现正确性 gate）

## 目的

在投入任何 EO 实验之前，**先复现 Cherrat 2024 的 RetinaMNIST 硬件结果**（其 Table 4），以验证我们对 RBS 门、quantum orthogonal layers (Pyramid/X/Butterfly)、vector loader、matrix loader 的实现是 bug-free 的。

这是 §10 R6 风险的预承诺 gate：QSKA 和 Compound 共享 `specqvit/rbs.py` —— 一个 RBS bug 同时破坏两个架构。复现 Cherrat 数字是端到端实现正确性测试。

**口号：** "如果连 Cherrat 自己的 MedMNIST 数字都复现不出来，我们没资格在 EuroSAT 上谈 quantum advantage 或缺。"

---

## Pass criteria（pre-registered）

四个量子架构在 RetinaMNIST 上的 **AUC（JAX simulation 列）必须在 Cherrat 2024 Table 4 报告值的 ±0.02 内**：

| 模型 | Cherrat Table 4 JAX AUC | 我们 Pass 区间 |
|---|---|---|
| OrthoPatchWise (Pyramid) | 0.738 | [0.718, 0.758] |
| Ortho Transformer (Pyramid) | 0.729 | [0.709, 0.749] |
| Ortho Transformer with Quantum Attention | 0.749 | [0.729, 0.769] |
| CompoundTransformer (X-circuit) | 0.729 | [0.709, 0.749] |

如果至少 **3/4 模型通过**，R6 gate 通过 → 可进入 P2 EO pilot。
如果 **≤ 2/4 通过**，停下来 debug，不进入 EO 实验。

---

## Cherrat 2024 RetinaMNIST 实验设置（精确复制）

### 数据集

- **RetinaMNIST**（MedMNIST v2 中的 5 类视网膜疾病分类）
- 图像：28×28 grayscale
- 训练样本：~1,080；验证 ~120；测试 ~400
- 度量：AUC + ACC（Cherrat 论文 §4.1 用的就是这两个）

### 通用预处理（所有模型一致）

按 Cherrat 论文 §4.1 第 2 段：

1. 输入图像 28×28 → 提取 16 个 7×7 patches（**n=16**）
2. 每个 patch 通过 fully connected NN layer 映射到 16 维特征空间（**d=16**）
3. 这个 FC 层与其余架构一起训练（不预训练）
4. 4 个 attention layer（**L=4**），每层维度保持
5. 最后经典线性头投影到 5 类输出

### 各架构的具体配置

#### 模型 1: Orthogonal Patchwise (Pyramid Circuit)

- 量子电路：每个 patch x_i 通过 vector loader 加载到 16 qubit 上（unary 基, Hamming weight 1）
- 应用 **Pyramid Q.O.L.** 实现 V (matrix multiplication)
- 通过 tomography 取 V x_i
- **每 patch 独立处理**（trivial attention：每 patch 只关注自己）
- 资源（Cherrat Table 5）：16 qubits、15 fixed loader gates、32 trainable params、depth 9、16 distinct circuits

#### 模型 2: Orthogonal Transformer (Pyramid Circuit)

- Attention coefficient：用 Cherrat Fig 11 电路：load |x_j⟩ → W (Pyramid Q.O.L.) → load^{-1}(x_i) → 测第一 qubit
  - P(|1⟩) = |x_i^T W x_j|^2 = A_{ij}^2
- Value transform：用 Cherrat Fig 10 电路：load |x_j⟩ → V (Pyramid Q.O.L.) → tomograph → V x_j
- 经典 softmax: α_ij = softmax_j(A_ij)
- 经典聚合: y_i = Σ_j α_ij V x_j
- 资源（Cherrat Table 5）：16 qubits、45 fixed loader gates、64 trainable params、depth 9 & 13、272 distinct circuits

#### 模型 3: Orthogonal Transformer with Quantum Attention (Direct Quantum Attention)

- 推理时使用：A 矩阵已学好后，用 Cherrat Fig 12 直接量子电路一次算 y_i = Σ A_ij V x_j
- 双 register: top n=16 qubits (load A_i 行)，bottom d=16 qubits (load X 矩阵)
- 总 32 qubits（**n+d**）
- 资源：n+d=32 qubits、n-1+(2n-1)(d-1)=15+465=480 fixed gates（在 X 矩阵 loader 上）、O(d log d)=64 trainable、depth O(log n + n log d + log d)、n=16 distinct circuits

#### 模型 4: Compound Transformer (X-circuit, 在 Cherrat 用 X 替代 Pyramid 用于硬件)

- Matrix loader 把整个 X 加载入 superposition（Hamming-weight 2 基）
- 单个 trainable Q.O.L. V_c 应用在 32 qubits 上
- 输出 |Y⟩ = |V_c^(2) X⟩，其中 V_c^(2) 是 V_c 的 2 阶 compound matrix
- Tomography 在 Hamming-weight-2 子空间内做后选择，得到 (y_1, ..., y_n)
- 资源（Cherrat Table 5）：32 qubits、480 fixed loader gates、80 trainable params、depth 150、1 distinct circuit

### 训练超参数（按 Cherrat 论文）

Cherrat 没有明确写，但常见 QML 实验配置：

```python
optimizer = Adam(lr=1e-3, beta1=0.9, beta2=0.999)
batch_size = 32       # 比 Papa 2024 的 batch=1 更实用
epochs = 50           # 训到收敛
loss = CrossEntropyLoss
seeds = [42, 1337, 2024]  # 3 seeds 足够 sanity check
```

如果初始结果偏离 Cherrat 数字 > 0.05 AUC，先尝试：
- 调小 lr 到 5e-4 或 1e-4
- 增加 epochs 到 100
- 检查 Adam → SGD 等优化器变体

---

## 实施任务分解（subtasks，约 2 周）

### Task 1：实现 `specqvit/rbs.py`（共享原语）—— 3 天

按 §8 plan 详述，实现：

1. **RBS 门**（PennyLane custom op，分解为 4 H + 2 R_y + 2 CZ，匹配 Cherrat Eq.1 的矩阵）
2. **Vector loader**（unary 基，输入 x ∈ ℝ^d，输出归一化态 (1/||x||) Σ_i x_i |e_i⟩，Cherrat §B.1 公式：θ_i = arctan(...)）
3. **Matrix loader**（Hamming-weight 2 基，按 Cherrat Fig 5）
4. **Pyramid Q.O.L.**（Cherrat Fig 7：nearest-neighbour，depth 2N-3，gates N(N-1)/2）
5. **X-circuit Q.O.L.**（Cherrat Fig 9：nearest-neighbour，depth N-1，gates 2N-3）
6. **Butterfly Q.O.L.**（Cherrat Fig 8：all-to-all within block，depth log(N)，gates (N/2) log(N)）

### Task 2：单元测试 `specqvit/tests/test_rbs.py` —— 1 天

- `test_rbs_matrix`: RBS(θ) 矩阵在 1e-10 内匹配 Cherrat Eq.1
- `test_vector_loader`: 输入 x，loader 输出态 |x⟩/||x||，重构在 1e-8 内
- `test_pyramid_qol_orthogonal`: Pyramid Q.O.L. 在 unary 基上 trace 出来的 d×d 矩阵正交（M^T M = I 在 1e-8 内）
- `test_x_circuit_qol_orthogonal`: 同上对 X-circuit
- `test_butterfly_qol_orthogonal`: 同上对 Butterfly
- `test_matrix_loader`: matrix X 加载后状态在 Hamming-weight-2 投影后重构在 1e-6 内

### Task 3：实现 4 个 Cherrat 架构 —— 5 天

文件：`experiments/cherrat_models/`
- `ortho_patchwise.py`：模型 1
- `ortho_transformer.py`：模型 2
- `direct_quantum_attention.py`：模型 3
- `compound_transformer.py`：模型 4

每个继承 `torch.nn.Module`，前向通过 PennyLane `qml.QNode` 调用。

### Task 4：训练 + 验证 —— 3 天

文件：`experiments/run_cherrat_reproduction.py`

```bash
python experiments/run_cherrat_reproduction.py \
    --models ortho_patchwise ortho_transformer direct_quantum compound \
    --seeds 42 1337 2024 \
    --epochs 50 \
    --batch_size 32
```

输出：
- `results/cherrat_reproduction.json` —— 每个模型每个 seed 的 final test AUC + ACC
- `results/cherrat_reproduction_summary.md` —— mean ± std 表格 + Cherrat Table 4 对比 + Pass/Fail 标记

### Task 5：调试（如未通过）—— 缓冲 3 天

如果某些模型未通过 ±0.02 AUC：
1. 检查 RBS 矩阵和 Cherrat 实现（可能 GitHub 上有他们的代码）—— 不一致就修
2. 试用作者公开的 hyperparameters（如能找到）
3. 验证数据预处理和我们一致（28×28 → 16 patches 的具体方式）
4. 检查 tomography 在 unary 基上的正确性

---

## 验证矩阵

| 测试 | 通过条件 | 阻塞下游？ |
|---|---|---|
| `test_rbs_matrix` | 1e-10 误差 | YES（RBS 错则什么都错）|
| `test_vector_loader` | 1e-8 重构误差 | YES（QSKA & Compound 都用） |
| `test_pyramid_qol_orthogonal` | 1e-8 正交误差 | YES（用于 Cherrat 复现 + Exp 6d）|
| `test_x_circuit_qol_orthogonal` | 1e-8 正交误差 | YES（硬件用 X-circuit）|
| `test_butterfly_qol_orthogonal` | 1e-8 正交误差 | YES（仿真主用）|
| `test_matrix_loader` | 1e-6 投影后重构 | YES（Compound 用）|
| OrthoPatchWise AUC ≥ 0.718 | 在 Cherrat ±0.02 内 | NO（其他 3 个还能跑）|
| OrthoTransformer AUC ≥ 0.709 | 同上 | NO |
| Direct QA AUC ≥ 0.729 | 同上 | NO |
| Compound AUC ≥ 0.709 | 同上 | NO |
| **3/4 + 全部单元测试通过** | **R6 gate 整体通过** | **进入 P2 EO pilot** |

---

## 时间线（P1 内 ~2 周）

```
Week 1 (May 5–11, 2026):
  Day 1–3: Task 1 实现 specqvit/rbs.py（含 RBS 门、3 个 Q.O.L.、2 个 loader）
  Day 4   : Task 2 单元测试
  Day 5–7: Task 3 实现 4 个 Cherrat 架构

Week 2 (May 12–18, 2026):
  Day 8–10: Task 4 训练 + 收集 RetinaMNIST 数字
  Day 11–13: Task 5 调试（如有需要）
  Day 14   : Task 6 写 reproduction summary + 决定是否进 P2

Week 3+ (May 19+, 2026): R6 通过 → 开始 EO 实验代码（P1 主体工作）
```

---

## 输出 deliverables

实验完成后，工作目录下应有：

- `specqvit/rbs.py` —— 通过单元测试的共享 RBS 模块
- `specqvit/tests/test_rbs.py` —— 6+ 单元测试
- `experiments/cherrat_models/` —— 4 个 Cherrat 模型实现
- `experiments/run_cherrat_reproduction.py` —— 主复现脚本
- `results/cherrat_reproduction.json` —— 数值结果
- `results/cherrat_reproduction_summary.md` —— Pass/Fail 报告 + Cherrat Table 4 对比

---

## 网络结构图（用 Cherrat 的 retinaMNIST 设定，方便你 cross-check）

### 通用 pre/post 处理

```
Input image (B, 1, 28, 28) [grayscale]
    │
    ▼
[Patch Extraction]
    Unfold 28×28 → 4×4 grid of 7×7 patches → (B, 16, 49)
    │
    ▼
[Per-patch FC layer (classical)]
    Linear: 49 → 16
    Output: (B, 16, 16)  ← 16 patches × 16-dim features = "n=16, d=16"
    │
    ▼
[4 quantum attention layers]  ← here's where models differ
    │
    ▼
[Class embedding readout]
    Take token x_0 (class embedding, learned)
    Or global avg pool over 16 tokens
    Linear: 16 → 5
    │
    ▼
Output logits (B, 5)
```

### 模型 2 (Orthogonal Transformer) 内部细节

```
For each transformer layer ℓ ∈ {1, 2, 3, 4}:
    
    Input: 16 patches {x_i ∈ ℝ^16}
    
    Compute attention matrix A ∈ ℝ^{16 × 16}:
        For each pair (i, j) ∈ {0..15}^2:  ← 256 pairs total
            Quantum circuit on 16 qubits:
                Load |x_j⟩         ← vector loader, unary basis, depth log(16)=4
                Apply W_ℓ          ← Pyramid Q.O.L., depth 2*16-3=29, 16*15/2=120 RBS
                Load⁻¹(x_i)        ← inverse vector loader, depth 4
                Measure first qubit
            P(|1⟩) = |x_i^T W_ℓ x_j|^2 = A_ij^2
    
    Compute V x_j for each j:  ← 16 circuits total
        Quantum circuit on 16 qubits:
            Load |x_j⟩
            Apply V_ℓ              ← Pyramid Q.O.L., 120 RBS gates trainable
            Tomograph (linear-size, ~16 measurements)
        Output: V_ℓ x_j ∈ ℝ^16
    
    Classical post-processing:
        α_ij = softmax_j(A_ij)
        y_i = Σ_j α_ij · (V_ℓ x_j)
    
    LayerNorm + residual + MLP (standard transformer block)

Total 距离 4 层后：4 layers × (256 + 16) = 1088 distinct circuits per forward
```

### Pyramid / X-circuit / Butterfly 电路结构（我们要在 `rbs.py` 实现）

#### Pyramid (Cherrat Fig 7) for N=16:

```
qubit 0:  ─────────●─────────────●─────────────●─────────
                   │             │             │
qubit 1:  ─────●───•───●─────────•───●─────────•───●─────
               │       │             │             │
qubit 2:  ─●───•───●───•───●─────────•───●─────────•───●─
           │       │       │             │             │
qubit 3:  ─•───●───•───●───•───●─────────•───●─────────•─
               │       │       │
qubit 4:  ─────•───●───•───●───•───●───
                   │       │       │
...
qubit 15: ─────────────●───•───●─────●─────●─────●─────●─

每个 ●─• 是一个 RBS(θ) 门
Total RBS gates = N(N-1)/2 = 120 for N=16
Depth = 2N - 3 = 29
```

#### X-circuit (Cherrat Fig 9) for N=16:

```
左下三角 + 右下三角 = "X" 形

qubit 0:  ─●─────────────────────────────────────────────
           │
qubit 1:  ─•───●─────────────────────────────────────────
               │
qubit 2:  ─────•───●─────────────────────────────────────
                   │
...                            └─→ 一直到中间
qubit 8:  ─────────────────●───────●─────────────────────
                                   │
qubit 9:  ─────────────────────────•───●─────────────────
                                       │
...
qubit 15: ─────────────────────────────────────────●─────

Total RBS gates = 2N - 3 = 29 for N=16
Depth = N - 1 = 15
最适合 NISQ hardware
```

#### Butterfly (Cherrat Fig 8) for N=16:

```
基于 Cooley-Tukey FFT 蝶形结构

Layer 1 (depth 1):
  RBS(0,8), RBS(1,9), RBS(2,10), ..., RBS(7,15)   ← 8 RBS gates, span 8

Layer 2 (depth 2):
  RBS(0,4), RBS(1,5), ..., RBS(11,15)             ← 8 RBS gates, span 4
  
Layer 3 (depth 3):
  RBS(0,2), RBS(1,3), ..., RBS(13,15)             ← 8 RBS gates, span 2
  
Layer 4 (depth 4):
  RBS(0,1), RBS(2,3), ..., RBS(14,15)             ← 8 RBS gates, span 1

Total RBS gates = (N/2) * log(N) = 32 for N=16
Depth = log(N) = 4
需要 all-to-all qubit connectivity
```

---

## 这个复现实验通过后我们获得了什么？

1. **R6 gate 通过** —— `specqvit/rbs.py` 验证 bug-free
2. **可以信任** QSKA 和 Compound 的实现 —— 它们都用同一个 `rbs.py`
3. **三电路族基线** —— 我们已实现 Pyramid / X / Butterfly，可直接用于 §5 Exp 6d
4. **Cherrat 经典 baseline 备份** —— 万一我们 SpecQViT 跑不过 EuroSAT，至少我们的 OrthoTransformer baseline (即 Cherrat 直接搬过来的版本) 已经验证了
5. **可发表的副产物** —— 复现表本身可以放进论文 appendix B 作为"我们实现正确性的独立证据"
