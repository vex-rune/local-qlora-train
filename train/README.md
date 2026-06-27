# 训练

本目录包含多种训练方式的脚本。

## 目录结构

```
train/
├── qlora/                  # QLoRA 训练
│   └── train.py
├── lora/                   # LoRA 训练（预留）
├── full-finetune/          # 全量微调（预留）
├── requirements.txt        # Python 依赖
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
cd train
pip install -r requirements.txt
```

### 2. GPU 支持（可选）

如需 GPU 加速，请安装 CUDA 对应的 PyTorch：
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### 3. 运行训练

```bash
cd train/qlora
python train.py
```

## QLoRA 训练

### 配置说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| MODEL_NAME | Qwen/Qwen2-0.5B | 基础模型 |
| OUTPUT_DIR | ../../output/qlora | 输出目录 |
| NUM_TRAIN_EPOCHS | 3 | 训练轮数 |
| BATCH_SIZE | 1 | 批次大小 |
| MAX_SEQ_LENGTH | 512 | 最大序列长度 |

### 使用自定义数据

训练数据格式为 JSON 数组，每条数据包含：
- `instruction`: 指令/问题
- `input`: 输入（可为空）
- `output`: 期望回答

示例：
```json
[
  {
    "instruction": "解释什么是 Python",
    "input": "",
    "output": "Python 是一种高级编程语言..."
  }
]
```

## 训练完成后

1. 模型保存在 `output/qlora/final/`
2. 可使用 transformers 加载微调后的模型进行推理
3. 如需部署到 Ollama，需转换模型格式