# local-qlora-train

本地 QLoRA 微调训练项目。

> https://github.com/ollama/ollama

## Ollama 安装

### Windows
```
irm https://ollama.com/install.ps1 | iex
```

### Linux
```
curl -fsSL https://ollama.com/install.sh | sh
```

## Ollama 使用

### 启动服务
```
ollama serve
```

### 下载模型
```
ollama pull qwen:0.5b
```

### 运行模型
```
ollama run qwen:0.5b
```

### 管理模型
```bash
# 查看已下载的模型
ollama list

# 删除模型释放空间
ollama rm qwen:0.5b
```

## 训练

训练脚本位于 [train/](train/) 目录，支持多种训练方式。

详见 [train/README.md](train/README.md)

# 微调
7B的模型需要 16GB 显存, 所以我们用 `Qwen3-0.6B` 模型进行微调。

下载模型 [Qwen3-0.6B](https://modelscope.cn/models/Qwen/Qwen3-0.6B/summary?gad_source=1&gad_campaignid=23130013561&gbraid=0AAAAA-G-q9tC7DlkPc2h7ehI71ryyZIgl&gclid=CjwKCAjw6f3RBhApEiwAMaCqWWBO8fPP2fKJP4Yfb7R5tP0yb0muc8cWoaNC5329J7NaquUE8d7-rRoCLfQQAvD_BwE)


```bash
git lfs install
git clone https://www.modelscope.cn/Qwen/Qwen3-0.6B.git
```        

为了防止调坏模型, 训练好的模型我们不动，只训练参数。


LoRA 微调训练的原理
```
输入Token → 原始大模型Transformer层
    ┌─────────────────────────────────────┐
    │      原有权重 W (冻结，不更新)       │
    │  X ────→ W ───→ 原输出 H_main       │
    └─────────────────────────────────────┘
                ↓ 并行分支（LoRA支路）
    ┌─────────────────────────────────────┐
    │ LoRA分支（仅训练这两个小矩阵）       │
    │ X → A (随机初始化低秩矩阵) → B       │
    │  ΔW = B × A （低秩增量权重）         │
    └─────────────────────────────────────┘
                ↓ 相加融合
H_final = H_main + α * (X × ΔW)
α：缩放超参 lora_alpha
```

# LLaMA Factory 安装
Welcome to LLaMA Factory - 用的人很多, 但是不建议使用Windows系统。 [安装](https://github.com/hiyouga/LlamaFactory/blob/main/README_zh.md#%E5%AE%89%E8%A3%85-llama-factory)

```
git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
pip install -e .
pip install -r requirements/metrics.txt
```

# 目录
1. data 训练集
2. eval 验证集
