# VQA 视觉问答系统

> 基于深度学习的视觉问答（Visual Question Answering）实现

---

## 📋 项目简介

本项目是一个**视觉问答（VQA）系统**，旨在让计算机能够同时理解图像内容和自然语言问题，并生成准确的答案。项目使用 **VQA v2.0 数据集**，采用深度学习模型进行训练和推理。

由于 VQA v2.0 数据集体积过大（约 25GB+），未上传至本仓库。实验受限于数据集规模和本地算力（RTX 3050 Laptop，4GB 显存），训练时进行了相应的降采样和参数调整。

---

## 📁 项目结构

```
VQA/
├── code/                  # 核心代码
│   ├── data_loader.py     # 数据加载与预处理
│   ├── model.py           # VQA 模型定义
│   ├── train.py           # 训练脚本
│   ├── evaluate.py        # 评估脚本
│   └── utils.py           # 工具函数
├── results/               # 实验结果与可视化
│   ├── accuracy_curves.png
│   ├── loss_curves.png
│   └── sample_results.png
├── VQA_Report.pdf         # 实验报告
├── contribution.txt       # 成员分工说明
├── requirements.txt       # Python 依赖
├── .gitignore
└── README.md              # 本文件
```

### 按功能分类

| 文件夹/文件 | 作用 |
|------------|------|
| `code/` | 项目核心代码，包含数据加载、模型定义、训练与评估 |
| `results/` | 存放训练过程中的结果图表和可视化输出 |
| `VQA_Report.pdf` | 完整实验报告（含原理说明、实验设计、结果分析） |
| `contribution.txt` | 团队成员及分工详情 |
| `requirements.txt` | Python 环境依赖列表 |

---

## 🛠 环境要求

- **Python** 3.13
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
- **内容**: 包含 COCO 图像及对应的人工标注问答对
- **规模**: 
  - 训练集：约 82,000 张图像，443,000 问答对
  - 验证集：约 41,000 张图像，214,000 问答对
  - 测试集：约 81,000 张图像，447,000 问答对
- **答案类型**: 是/否、数字、其他

> ⚠️ **注意**: 由于数据集体积过大（约 25GB+），未包含在本仓库中。请前往 [VQA 官网](https://visualqa.org/download.html) 自行下载，并按以下目录结构放置：

```
data/
├── train2014/             # COCO 训练图像
├── val2014/               # COCO 验证图像
├── test2015/              # COCO 测试图像
├── v2_Annotations_Train_mscoco/
├── v2_Annotations_Val_mscoco/
├── v2_Complementary_Pairs_Train_mscoco/
├── v2_Complementary_Pairs_Val_mscoco/
├── v2_Questions_Train_mscoco/
├── v2_Questions_Val_mscoco/
└── v2_Questions_Test_mscoco/
```

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/replica15/VQA-.git
cd VQA-
```

### 2. 准备数据

下载 VQA v2.0 数据集并放置到 `data/` 目录（见上文数据集说明）。

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 训练模型

```bash
cd code
python train.py --data_dir ../data --epochs 10 --batch_size 32 --lr 0.001
```

**可选参数**:
- `--data_dir`: 数据集路径（默认: `../data`）
- `--epochs`: 训练轮数（默认: 10）
- `--batch_size`: 批次大小（默认: 32，显存不足可调小）
- `--lr`: 学习率（默认: 0.001）
- `--embed_size`: 词嵌入维度（默认: 300）
- `--hidden_size`: LSTM 隐藏层维度（默认: 512）

### 5. 评估模型

```bash
python evaluate.py --data_dir ../data --model_path ../results/best_model.pth
```

---

## ⚠️ 已知限制

受限于数据集规模和本地硬件条件，本项目存在以下限制：

| 限制项 | 说明 |
|--------|------|
| **显存限制** | RTX 3050 Laptop 仅 4GB 显存，batch size 需设置为较小值（如 16-32） |
| **训练时间** | 完整训练需要较长时间，建议启用混合精度训练（AMP）加速 |
| **数据集大小** | VQA v2.0 约 25GB+，需预留足够磁盘空间 |
| **图像分辨率** | 受算力限制，输入图像进行了适当降采样处理 |
| **模型复杂度** | 为适配显存，模型参数量经过裁剪优化 |

---

## 📈 实验结果

实验结果保存在 `results/` 目录下，包括：

- 训练/验证损失曲线
- 准确率变化曲线
- 样本预测可视化

详细分析请参阅 `VQA_Report.pdf`。

---

## 👥 团队成员与分工

| 成员 | 主要负责内容 |
|------|-------------|
| **陶冶** | 项目架构设计、模型搭建、核心代码编写、实验调参 |
| 成员A | 数据预处理、数据加载模块编写 |
| 成员B | 模型训练脚本、评估指标计算 |
| 成员C | 实验报告撰写、结果可视化 |
| 成员D | 文档整理、README 编写、代码测试 |

> 详细分工说明见 `contribution.txt`

---

## 📄 实验报告

完整的实验报告见 `VQA_Report.pdf`，内容包括：

1. 视觉问答任务背景与意义
2. 相关技术综述（CNN、LSTM、注意力机制）
3. 模型架构设计说明
4. 实验环境与参数配置
5. 训练过程与结果分析
6. 可视化案例分析
7. 总结与展望

---

## 📝 引用

若使用本项目代码或数据，请引用 VQA 官方论文：

```bibtex
@InProceedings{Goyal_2017_CVPR,
  author = {Goyal, Yash and Khot, Tejas and Summers-Stay, Douglas and Batra, Dhruv and Parikh, Devi},
  title = {Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering},
  booktitle = {CVPR},
  year = {2017}
}
```

---

## 📜 许可证

本项目仅供学习和研究使用。

---

> **提示**: 如遇数据集下载或环境配置问题，请参考 [VQA 官网](https://visualqa.org/) 或提交 Issue。
