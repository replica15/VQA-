```markdown

\# 🧠 Visual Question Answering (VQA) System



> 人工智能基础 · 期中 Team Project  

> 基于 CNN + LSTM 的视觉问答系统，对比 Concatenation 与 Stacked Attention 两种多模态融合方案。



\---



\## 📌 项目简介



本项目实现了一个视觉问答（VQA）系统：输入一张图片和一个自然语言问题，模型输出文字答案。



\- \*\*Baseline\*\*：ResNet-50 图像特征 + LSTM 问题特征 → 直接拼接 → MLP 分类

\- \*\*Attention\*\*：ResNet-50 空间特征 + LSTM 问题特征 → Stacked Attention 机制 → 加权融合分类



在 \*\*VQA v2.0 数据集 20% 训练子集\*\*上训练，对比两种方案的性能与错误模式。



\---



\## ⚠️ 重要说明



\### 数据集未上传

本仓库 \*\*不包含 VQA v2.0 数据集\*\*。原始数据集体积过大（图像 + 标注约 \*\*25GB+\*\*），无法上传至 GitHub。请自行下载并放置到 `data/` 目录，详见下方【数据准备】。



\### 算力限制说明

受限于本地硬件条件，实验存在以下限制：



| 项目 | 设置 |

|------|------|

| \*\*硬件\*\* | NVIDIA GeForce RTX 3050 Laptop GPU (4GB 显存) |

| \*\*软件\*\* | PyTorch 2.7.1+cu118, Python 3.13 |

| \*\*数据量\*\* | 仅使用 20% 训练子集（\~88K 问题，完整集为 443K） |

| \*\*Batch Size\*\* | Baseline 16 / Attention 8（受 4GB 显存限制，Attention 模型更大，只能减半） |

| \*\*Epochs\*\* | 7 / 12（两组对照） |

| \*\*学习率\*\* | 1e-4，Adam 优化器 |

| \*\*学习率调度\*\* | ReduceLROnPlateau，patience=3 |



\*\*因上述限制带来的问题：\*\*

\- 数据量不足（仅 20%），模型精细度不够，易过拟合，尤其是 Attention 模型

\- Attention 模型验证准确率（40.62%）略低于 Baseline（41.96%），但在训练集上表现更优（45.18% vs 44.59%），符合"数据量小导致 Attention 无法有效学习注意力分配"的预期

\- 计数问题（Number）和低频答案处理是共同难点，Top-1000 答案词表硬截断导致大量 `<unk>` 预测



以上分析在 `VQA\_Report.pdf` 中有详细讨论。



\---



\## 🛠️ 环境要求



\- Python 3.13

\- PyTorch 2.7.1+cu118

\- 4GB+ 显存（实验使用 RTX 3050 Laptop）

\- 依赖包见 `requirements.txt`



```bash

pip install -r requirements.txt

```



\---



\## 📁 项目结构



```

VQA-Project/

├── code/                           # 核心代码目录

│   ├── .idea/                      # PyCharm 配置（自动生成，无需提交）

│   ├── \_\_pycache\_\_/                # Python 缓存（自动生成，无需提交）

│   ├── checkpoints/                # 模型权重保存目录

│   │   ├── baseline/best\_model.pth

│   │   └── attention/best\_model.pth

│   │

│   ├── data\_utils.py               # 数据处理：加载 VQA JSON、构建词表、图像预处理、DataLoader

│   ├── model.py                    # 模型定义：ImageEncoder、QuestionEncoder、AttentionFusion、VQAModel

│   ├── train.py                    # 训练器：VQATrainer 类，训练循环、验证、保存、绘图

│   ├── eval.py                     # 通用评估：Overall/Per-type 准确率、Top-5 预测、错误分析

│   ├── main.py                     # 主入口：解析参数、加载数据、创建模型、启动训练

│   │

│   ├── eval\_attention.py           # 评估 Attention 模型并输出错误分析

│   ├── quick\_eval.py               # 快速评估 Baseline 模型

│   ├── check\_file.py               # 检查数据路径完整性

│   ├── check\_attention.py          # 查看 Attention checkpoint 训练历史

│   ├── check\_baseline\_checkpoint.py # 查看 Baseline checkpoint 训练历史

│   │

│   ├── plot\_baseline\_curves.py     # 绘制 Baseline 训练曲线

│   ├── plot\_attention\_curves.py    # 绘制 Attention 曲线（7 epoch 版本）

│   ├── plot\_attention\_12epoch.py  # 绘制 Attention 12 epoch 曲线（跳过异常 epoch）

│   ├── plot\_comparison.py          # 绘制对比图（通用版本）

│   └── plot\_comparison\_12epoch.py  # 绘制 12 epoch 最终对比图（报告用）

│

├── data/                           # VQA v2.0 数据集（需自行下载，未上传）

├── results/                        # 实验结果与图表输出目录

├── contribution.txt                # 团队成员分工说明

├── requirements.txt                # Python 依赖包列表

├── VQA\_Report.pdf                  # 完整实验报告（含摘要、方法、实验、错误分析）

└── README.md                       # 本文件

```



\---



\## 📋 各文件功能说明



\### 🔧 核心代码（`code/` 目录）



| 文件 | 作用 |

|------|------|

| `data\_utils.py` | 数据处理模块：加载 VQA JSON 标注、构建问题/答案词表、图像预处理、生成 PyTorch DataLoader |

| `model.py` | 模型定义模块：ImageEncoder(ResNet-50)、QuestionEncoder(LSTM)、AttentionFusion、VQAModel |

| `train.py` | 训练器模块：VQATrainer 类，封装训练循环、验证、学习率调度（ReduceLROnPlateau, patience=3）、模型保存、曲线绘制 |

| `eval.py` | 通用评估模块：计算 Overall / Per-type（yes/no/number/other）准确率、Top-5 预测、错误案例分析 |

| `main.py` | 主入口脚本：解析命令行参数、加载数据、创建模型、启动训练流程 |



\### 🚀 功能脚本（训练/评估/调试）



| 文件 | 作用 |

|------|------|

| `main.py` | 启动训练：`python main.py --fusion concat/attention --epochs 12 --batch\_size 16/8 ...` |

| `eval\_attention.py` | 评估 Attention 模型：加载 `checkpoints/attention/best\_model.pth`，在验证集上跑推理，输出准确率和 10 个错误案例 |

| `quick\_eval.py` | 快速评估 Baseline 模型：加载 `checkpoints/baseline/best\_model.pth`，做评估和错误分析 |

| `check\_file.py` | 检查数据完整性：验证 `data/` 下的 images、questions、annotations 路径是否存在 |

| `check\_attention.py` | 查看 Attention 训练历史：打印 checkpoint 中保存的 epoch、best\_acc、loss/acc 曲线数据 |

| `check\_baseline\_checkpoint.py` | 查看 Baseline 训练历史：同上，查看 baseline 的训练记录 |



\### 📊 画图脚本（生成报告图表，输出到 `results/`）



| 文件 | 作用 |

|------|------|

| `plot\_baseline\_curves.py` | 画 Baseline 的 Loss/Accuracy 曲线 |

| `plot\_attention\_curves.py` | 画 Attention 训练曲线（7 epoch 版本） |

| `plot\_attention\_12epoch.py` | 画 Attention 12 epoch 完整曲线（跳过异常 epoch） |

| `plot\_comparison.py` | 画 Baseline vs Attention 对比图（通用版本） |

| `plot\_comparison\_12epoch.py` | 画 12 epoch 最终对比图（报告用） |



\---



\## 🚀 快速开始



\### 1. 数据准备



下载 \[VQA v2.0 数据集](https://visualqa.org/download.html)，按以下结构放置到 `data/` 目录：



```

data/

├── train2014/                      # MS COCO 训练图像（\~13GB）

├── val2014/                        # MS COCO 验证图像（\~6GB）

├── v2\_OpenEnded\_mscoco\_train2014\_questions.json

├── v2\_mscoco\_train2014\_annotations.json

├── v2\_OpenEnded\_mscoco\_val2014\_questions.json

└── v2\_mscoco\_val2014\_annotations.json

```



> ⚠️ \*\*注意\*\*：数据集总大小约 25GB+，本仓库未上传，请务必自行下载。



检查数据完整性：

```bash

cd code

python check\_file.py

```



\### 2. 训练模型



\*\*对比实验共四组\*\*：7 epoch Baseline、7 epoch Attention、12 epoch Baseline、12 epoch Attention。



\*\*训练 Baseline（Concatenation）：\*\*

```bash

cd code

python main.py --fusion concat --epochs 12 --batch\_size 16 --lr 1e-4

```



\*\*训练 Attention（SAN）：\*\*

```bash

cd code

python main.py --fusion attention --epochs 12 --batch\_size 8 --lr 1e-4

```



> 受 \*\*4GB 显存限制\*\*，Attention 模型 batch size 只能设为 8，否则显存溢出。



模型权重自动保存到 `code/checkpoints/` 目录。



\### 3. 评估模型



\*\*评估 Baseline：\*\*

```bash

cd code

python quick\_eval.py

```



\*\*评估 Attention：\*\*

```bash

cd code

python eval\_attention.py

```



评估结果包括：

\- Overall / Per-type（yes/no/number/other）准确率

\- Top-5 预测与置信度

\- 10 个典型错误案例分析



\### 4. 绘制图表



```bash

cd code

python plot\_baseline\_curves.py

python plot\_attention\_12epoch.py

python plot\_comparison\_12epoch.py

```



图表默认输出到 `results/` 目录（或根据脚本内路径调整）。



\---



\## 📊 实验结果



在 \*\*20% 数据子集\*\*条件下：



\### 7 epoch 对比



| 模型 | 趋势特点 |

|------|----------|

| Baseline | 训练稳定，最终验证准确率优于 Attention |

| Attention | 前期上升慢，后期急速上升；若忽略第 6 epoch 异常，拟合趋势显示后续可能超过 Baseline |



\### 12 epoch 对比



| 模型 | Val Accuracy | Train Accuracy | 趋势 |

|------|-------------|----------------|------|

| Baseline | \*\*41.96%\*\* | 44.59% | 后期 val loss 轻微发散，过拟合较轻 |

| Attention | \*\*40.62%\*\* | 45.18% | 训练集表现更优，但 val loss 发散更明显，过拟合更严重 |



\### 关键发现

\- \*\*Yes/No 问题\*\*表现最好（53-54%），\*\*Number 问题\*\*最差（31-32%）

\- Attention 在训练集上表现更优（45.18% > 44.59%），但因数据量不足，验证集上存在过拟合，最终略低于 Baseline

\- 两种模型的 Top-10 错误均大量预测为 `<unk>`，根源在于答案词表硬截断（仅 Top-1000）

\- 在完整数据集和更多 epoch 下，Attention 预期会超过 Baseline（参考 Yang et al. 2016，SAN 在完整数据上 100 epoch 达 54.82%）



\---



\## 👥 团队成员



详见 `contribution.txt`，或以下简表：



| 姓名 | 负责内容 |

|------|----------|

| \*\*张博钰（组长）\*\* | 整体统筹、模型架构设计、Attention 机制实现、实验对比分析 |

| \*\*陶冶\*\* | 数据预处理、训练脚本、超参数调优、Baseline 搭建、图像/问题编码模块、训练监控 |

| \*\*王立涛\*\* | 多模态融合对比实验、答案预测模块、硬件环境配置 |

| \*\*赵子烨\*\* | 模型评估、可视化图表、实验数据整理 |

| \*\*陈锦瀚\*\* | 错误分析、报告撰写、参考文献整理 |



\---



\## 📚 参考文献



1\. Yang Z, et al. \*\*Stacked Attention Networks for Image Question Answering\*\*. CVPR 2016.

2\. Antol S, et al. \*\*VQA: Visual Question Answering\*\*. ICCV 2015.

3\. \[vqa-model](https://github.com/adrianb92/vqa-model)

4\. \[VQA-SAN](https://github.com/williamcfrancis/Visual-Question-Answering-using-Stacked-Attention-Networks)



\---



\## 📝 备注



\- `.idea/` 和 `\_\_pycache\_\_/` 为 PyCharm / Python 自动生成，提交前建议加入 `.gitignore`

\- `plot\_attention\_curves.py` 为 7 epoch 早期版本，已被 `plot\_attention\_12epoch.py` 替代

\- `check\_\*.py` 为调试工具，非核心代码，但有助于排查环境问题

\- 完整实验报告见 `VQA\_Report.pdf`



\---



> 课程：人工智能基础  

> 学期：2025-2026 春季  

> 日期：2026 年 6 月

```

