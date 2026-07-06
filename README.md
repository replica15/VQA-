# VQA 视觉问答系统

> 基于深度学习的视觉问答（Visual Question Answering）实现
> 课程：人工智能基础 | 学期：2025-2026 春季

---

## 📋 项目简介

本项目是一个**视觉问答（VQA）系统**，实现让计算机同时理解图像内容和自然语言问题，并生成准确答案。项目使用 **VQA v2.0 数据集**，对比实现了 **Baseline（特征拼接）** 和 **Attention（堆叠注意力网络 SAN）** 两种融合模型。

由于 VQA v2.0 数据集体积过大（约 25GB+），未上传至本仓库。实验受限于数据集规模和本地算力（RTX 3050 Laptop，4GB 显存），采用了数据子集和较小的 batch size 进行训练。

---

## 📁 项目结构

```
VQA-Project/
├── code/                              # 核心代码目录
│   ├── checkpoints/                   # 模型权重保存目录
│   ├── baseline/                      # Baseline 模型相关
│   ├── attention/                     # Attention 模型相关
│   ├── data_utils.py                  # 数据预处理模块
│   ├── model.py                       # 模型定义模块
│   ├── train.py                       # 训练脚本
│   ├── main.py                        # 主入口脚本
│   ├── eval.py                        # 通用评估脚本
│   ├── eval_attention.py              # Attention 模型评估
│   ├── quick_eval.py                  # 快速评估脚本
│   ├── check_file.py                  # 检查数据路径
│   ├── check_attention.py             # 检查 Attention 模块
│   ├── check_baseline_checkpoint.py   # 检查 Baseline checkpoint
│   ├── plot_baseline_curves.py        # 绘制 Baseline 曲线
│   ├── plot_attention_12epoch.py      # 绘制 Attention 曲线
│   └── plot_comparison_12epoch.py     # 绘制对比图表
├── data/                              # 数据集目录（需自行下载）
├── results/                           # 实验结果输出目录
├── contribution.txt                   # 团队成员分工
├── requirements.txt                   # Python 依赖
├── VQA_Report.pdf                     # 完整实验报告
└── README.md                          # 本文件
```

---

## 📂 各文件功能说明

### 核心代码（`code/` 目录）

| 文件 | 作用 |
|------|------|
| `data_utils.py` | 数据预处理模块：加载 VQA 数据、生成 PyTorch Dataset 等 |
| `model.py` | 模型定义模块：ImageEncoder、LSTM、AttentionFusion 等 |
| `train.py` | 训练脚本：VQAtrainer（ReduceLROnPlateau 学习率调度） |
| `eval.py` | 通用评估脚本：计算 Overall 准确率、Top-5 预测、错误样例分析 |
| `main.py` | 主入口脚本：解析命令行参数，启动训练或评估 |

### 功能脚本（训练/评估/调试）

| 文件 | 作用 |
|------|------|
| `eval_attention.py` | 评估 Attention（SAN）模型性能 |
| `quick_eval.py` | 快速评估 Baseline 模型 |
| `check_file.py` | 检查数据文件路径是否正确 |
| `check_attention.py` | 检查 Attention 模块运行状态 |
| `check_baseline_checkpoint.py` | 检查 Baseline 模型 checkpoint 完整性 |

### 画图脚本（生成报告图表，输出到 `results/`）

| 文件 | 作用 |
|------|------|
| `plot_baseline_curves.py` | 绘制 Baseline 训练曲线 |
| `plot_attention_12epoch.py` | 绘制 Attention 训练曲线（12 epoch 版本） |
| `plot_comparison_12epoch.py` | 绘制 Baseline vs Attention 对比图 |

> **注意**：`plot_attention_curves.py` 为 7 epoch 早期版本，已被 `plot_attention_12epoch.py` 替代。`check_*.py` 为调试工具，非核心代码，但有助于排查环境问题。

---

## 🛠 环境要求

- **Python** 3.8+
- **PyTorch** 2.7.1+cu118
- **CUDA** 11.8+
- **显存** 4GB+（实验使用 RTX 3050 Laptop）
- 依赖包见 `requirements.txt`

### 安装依赖

```bash
pip install -r requirements.txt
```

### 主要依赖

```
torch>=2.7.1
torchvision>=0.18.1
numpy>=1.26.0
Pillow>=10.0.0
matplotlib>=3.8.0
tqdm>=4.66.0
pycocotools>=2.0.7
```

---

## 📊 数据集

本项目使用 **VQA v2.0** 数据集：

- **来源**: [Visual Question Answering Dataset v2.0](https://visualqa.org/download.html)
- **内容**: 基于 COCO 图像的人工标注问答对
- **规模**:
  - 训练集：约 82,000 张图像，443,000 问答对
  - 验证集：约 41,000 张图像，214,000 问答对
  - 测试集：约 81,000 张图像，447,000 问答对
- **答案类型**: Yes/No、Number、Other

> ⚠️ **注意**: 数据集体积约 25GB+，未包含在本仓库中。请前往 [VQA 官网](https://visualqa.org/download.html) 下载，并按以下结构放置：

```
data/
├── train2014/                          # COCO 训练图像
├── val2014/                            # COCO 验证图像
├── v2_OpenEnded_mscoco_train2014_questions.json
├── v2_mscoco_train2014_annotations.json
├── v2_OpenEnded_mscoco_val2014_questions.json
└── v2_mscoco_val2014_annotations.json
```

检查数据完整性：

```bash
cd code
python check_file.py
```

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/replica15/VQA-.git
cd VQA-
```

### 2. 准备数据

下载 VQA v2.0 数据集并按上方目录结构放置到 `data/` 文件夹。

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 训练模型

本项目对比实验共四组：**7 epoch Baseline**、**7 epoch Attention**、**12 epoch Baseline**、**12 epoch Attention**。

#### 训练 Baseline（Concatenation 融合）

```bash
cd code
python main.py --fusion concat --epochs 12 --batch_size 32
```

#### 训练 Attention（SAN 堆叠注意力网络）

```bash
cd code
python main.py --fusion attention --epochs 12 --batch_size 8
```

> ⚠️ 受 4GB 显存限制，Attention 模型 batch size 只能设为 8，否则显存溢出。模型权重自动保存到 `code/checkpoints/` 目录。

**可选参数**:
- `--fusion`: 融合方式（`concat` 或 `attention`）
- `--epochs`: 训练轮数
- `--batch_size`: 批次大小（Attention 建议 8，Baseline 建议 32）
- `--lr`: 学习率（默认: 0.001）
- `--embed_size`: 词嵌入维度
- `--hidden_size`: LSTM 隐藏层维度

### 5. 评估模型

#### 评估 Baseline

```bash
cd code
python quick_eval.py
```

#### 评估 Attention

```bash
cd code
python eval_attention.py
```

评估结果包括：
- Overall / Per-type（yes/no/number/other）准确率
- Top-5 预测与置信度
- 10 个典型错误案例分析

### 6. 绘制图表

```bash
cd code
python plot_baseline_curves.py
python plot_attention_12epoch.py
python plot_comparison_12epoch.py
```

图表默认输出到 `results/` 目录。

---

## 📈 实验结果

在 **20% 数据子集**条件下训练：

### 7 epoch 对比

| 模型 | 趋势特点 |
|------|----------|
| Baseline | 训练稳定，最终验证准确率优于 Attention |
| Attention | 前期上升慢，后期急速上升；有望可能超过 Baseline |

### 12 epoch 对比

| 模型 | Val Accuracy | Train Accuracy |
|------|-------------|----------------|
| Baseline | 41.96% | 44.59% |
| Attention | 40.82% | 45.18% |

### 按问题类型分析（7 epoch）

| 问题类型 | Baseline | Attention | 特点 |
|----------|----------|-----------|------|
| Yes/No | ~53.76% | ~52.75% | 表现最好 |
| Number | ~32.61% | ~30.53% | 表现最差 |
| Other | ~33.42% | ~32.47% | 开放性问题 |

### 关键发现

- **Yes/No** 问题表现最好（53-54%），**Number** 问题最差（31-32%），计数需要精确定位数对象，且数字答案常被过滤为 `<unk>`
- **Attention** 在训练集上表现更优（45.18% > 44.59%），但因数据量不足，验证集存在过拟合，最终略低于 Baseline
- 两种模型的 Top-10 错误均为大量预测为 `<unk>`，根源在于答案词表被硬截断（仅 Top-1000），而非融合方式的选择
- 在完整数据集和更多 epoch 下，Attention 预期会超过 Baseline（参考：Yang et al. 在完整数据上 100 epoch 达 54.82%）

---

## 🔍 错误分析

### Baseline 模型 Top-10 错误（12 epoch）

- 全部为 **other** 类型
- 全部预测为 `<unk>`，置信度接近 1.0
- 说明模型对开放式问题处理能力较弱，倾向于用 `<unk>` 作为"万能答案"

### Attention 模型 Top-10 错误（12 epoch）

- 出现 1 个计数错误（真实答案为"3"），而 Baseline 的 Top-10 全是 other 类型
- 所有错误置信度均为 1.0，比 Baseline 更"自信"地犯错
- 注意力机制在有限训练数据下对错误区域分配了过高权重

### 总结论

`<unk>` 是两个模型共同的"万能答案"，根源在于答案词表的硬截断（仅 1000 类）。Attention 机制虽然增加了模型复杂度，但未能解决词表覆盖问题，反而因参数更多、训练数据相对不足，更强烈地学到输出 `<unk>` 的捷径策略。

---

## 👥 团队成员

详见 `contribution.txt`，或以下简表：

| 成员 | 主要负责内容 |
|------|-------------|
| **张博钰（组长）** | 模型架构、Attention 实现、实验对比 |
| **陶冶** | 数据预处理、训练脚本、超参调优、Baseline 搭建 |
| **王立涛** | 融合对比实验、答案预测、硬件配置 |
| **赵子烨** | 模型评估、可视化、数据整理 |
| **陈锦瀚** | 错误分析、报告撰写 |

---

## 📄 实验报告

完整实验报告见 `VQA_Report.pdf`，内容包括：

1. 视觉问答任务背景与意义
2. 相关技术综述（CNN、LSTM、Attention Mechanism）
3. Baseline 与 Attention（SAN）模型架构设计
4. 实验环境与参数配置
5. 训练过程与结果分析
6. 错误分析与可视化案例
7. 总结与展望

---

## 📚 参考文献

1. Yang Z, He X, Gao J, et al. **Stacked Attention Networks for Image Question Answering**. CVPR 2016.
2. Antol S, Agrawal A, Lu J, et al. **VQA: Visual Question Answering**. ICCV 2015.
3. Chen T, et al. **A Simple Framework for Contrastive Learning of Visual Representations**. ICML 2020.
4. [vqa-model](https://github.com/)
5. [VQA-SAN](https://github.com/)

---

## 📝 备注

- `.idea/` 和 `__pycache__/` 为 PyCharm / Python 自动生成，提交前建议加入 `.gitignore`
- `plot_attention_curves.py` 为 7 epoch 早期版本，已被 `plot_attention_12epoch.py` 替代
- `check_*.py` 为调试工具，非核心代码，但有助于排查环境问题
- 完整实验报告见 `VQA_Report.pdf`
- 课程：人工智能基础
- 学期：2025-2026 春季
- 日期：2026 年 6 月

---

## 📜 许可证

本项目仅供学习和研究使用。
