"""
QLoRA 微调训练脚本
基于 transformers + peft + trl

什么是微调？
- 预训练模型（如 Qwen）已经学会了语言能力
- 但我们想让模型回答特定领域的问题（如 Python 编程）
- 微调就是在预训练模型基础上，用特定数据继续训练，让模型学会新知识

什么是 QLoRA？
- Q = Quantized（量化）- 把模型从高精度（如 32 位）压缩到低精度（如 4 位），减少显存占用
- LoRA = Low-Rank Adaptation（低秩适配）- 只训练少量参数，其他参数保持不变
- 优点：显存占用小，训练快，效果好
"""

# ============================================================
# 1. 导入必要的库
# ============================================================
# 这些库就像工具箱，提供了各种现成的功能

import os
import torch                      # PyTorch，深度学习框架，用来运行模型
from datasets import load_dataset # datasets 库，用来加载和处理训练数据
from transformers import (        # transformers 库，Hugging Face 出品
    AutoModelForCausalLM,         # 自动加载因果语言模型（如 Qwen、Llama）
    AutoTokenizer,                # 自动加载分词器，把文字转成数字
    BitsAndBytesConfig,           # 4bit 量化配置，减小模型体积
    pipeline,                     # 推理管道，用来生成文本
)
from peft import (                # PEFT 库，参数高效微调
    LoraConfig,                   # LoRA 配置
    get_peft_model,               # 把 LoRA 应用到模型上
    prepare_model_for_kbit_training # 准备模型进行 kbit 训练
)
from trl import SFTTrainer, SFTConfig  # TRL 库，监督微调训练器


# ============================================================
# 2. 配置参数（修改这些可以改变训练行为）
# ============================================================

# 模型名称，从 Hugging Face 下载
# Qwen/Qwen2-0.5B 是一个 5 亿参数的小模型，适合测试
# 换成更大的模型如 "Qwen/Qwen2-1.5B" 或 "Qwen/Qwen2-7B" 可以获得更好的效果
MODEL_NAME = "Qwen/Qwen2-0.5B"

# 训练完成后，模型保存在这个目录
OUTPUT_DIR = "../../output/qlora"

# 训练数据文件路径
DATA_PATH = "../../data/demo_data.json"

# 训练轮数，每一轮都会把所有数据过一遍
# 轮数越多，模型学习越充分，但也会越慢
NUM_TRAIN_EPOCHS = 3

# 批次大小，每次更新参数时看多少条数据
# 越大越快，但需要更多显存
BATCH_SIZE = 1

# 梯度累积步数，用来模拟更大的批次
# effective_batch_size = BATCH_SIZE * GRADIENT_ACCUMULATION
GRADIENT_ACCUMULATION = 4

# 最大序列长度，超过这个长度的文本会被截断
MAX_SEQ_LENGTH = 512


# ============================================================
# 3. 辅助函数
# ============================================================

def format_instruction_sample(sample):
    """
    把原始数据格式化成模型能理解的格式
    
    为什么要格式化？
    - 模型只认识数字，不认识文字
    - 我们需要把 "问题" 和 "答案" 包装成特定的格式
    - Qwen 模型使用 <|im_start|> 和 <|im_end|> 作为特殊标记
    
    输入示例：
        {"instruction": "什么是 Python?", "input": "", "output": "Python 是..."}
    
    输出格式：
        <|im_start|>user
        什么是 Python?<|im_end|>
        <|im_start|>assistant
        Python 是...<|im_end|>
    """
    text = f"<|im_start|>user\n{sample['instruction']}{sample['input']}<|im_end|>\n<|im_start|>assistant\n{sample['output']}<|im_end|>"
    return {"text": text}


# ============================================================
# 4. 加载模型和分词器
# ============================================================

def load_model_and_tokenizer(has_gpu=False):
    """
    加载预训练模型和对应的分词器
    
    为什么要加载预训练模型？
    - 从头训练一个模型需要海量数据和计算资源
    - 使用别人已经训练好的模型作为起点，效率更高
    - 这就是所谓的 "迁移学习"
    
    分词器（Tokenizer）的作用：
    - 把文字转换成数字 ID
    - 例如："你" -> 1234, "好" -> 5678
    """
    print(f"加载模型: {MODEL_NAME}")
    
    # ---------------------------------------------------------
    # 4bit 量化配置
    # ---------------------------------------------------------
    # 正常情况下，模型参数用 float32（32 位浮点数）存储
    # 量化后用 int4（4 位整数）存储，体积缩小 8 倍
    # 精度会有一定损失，但速度更快，显存更省
    
    if has_gpu:
        # 有 GPU，使用量化配置
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,           # 开启 4bit 量化
            bnb_4bit_quant_type="nf4",   # 使用 NF4 量化类型，效果较好
            bnb_4bit_compute_dtype=torch.float16,  # 计算时用 float16
            bnb_4bit_use_double_quant=True,  # 额外再量化一次参数，节省更多显存
        )
    else:
        # 无 GPU，不使用量化
        bnb_config = None
    
    # ---------------------------------------------------------
    # 加载模型
    # ---------------------------------------------------------
    # AutoModelForCausalLM 会自动根据模型名称下载并加载对应架构的模型
    # device_map="auto" 会自动把模型放到可用的 GPU 上
    # trust_remote_code=True 允许执行模型自定义的代码（某些模型需要）
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,  # 应用量化配置（如果有 GPU）
        device_map="auto" if has_gpu else "cpu",  # 自动设备分配
        trust_remote_code=True,
    )
    model.config.use_cache = False  # 训练时禁用缓存，节省显存
    
    # ---------------------------------------------------------
    # 准备模型进行 kbit 训练
    # ---------------------------------------------------------
    # 这步会修改模型的内部结构，为 LoRA 训练做准备
    model = prepare_model_for_kbit_training(model)
    
    # ---------------------------------------------------------
    # 加载分词器
    # ---------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token  # 设置填充 token
    
    return model, tokenizer


# ============================================================
# 5. 主训练函数
# ============================================================

def train():
    """
    执行完整的训练流程
    
    训练流程概述：
    1. 加载数据
    2. 加载模型
    3. 配置 LoRA
    4. 开始训练
    5. 保存模型
    """
    print("=" * 50)
    print("QLoRA 训练开始")
    print("=" * 50)
    
    # 检查 GPU
    has_gpu = torch.cuda.is_available()
    print(f"\nGPU 可用: {has_gpu}")
    
    # ---------------------------------------------------------
    # 步骤 1: 加载数据集
    # ---------------------------------------------------------
    print("\n1. 加载数据集...")
    
    # 从 JSON 文件加载数据
    # load_dataset 会自动解析 JSON，返回一个 Dataset 对象
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    
    # 把每条数据格式化成模型需要的格式
    dataset = dataset.map(format_instruction_sample)
    print(f"   数据量: {len(dataset)}")
    
    # ---------------------------------------------------------
    # 步骤 2: 加载模型和分词器
    # ---------------------------------------------------------
    print("\n2. 加载模型...")
    model, tokenizer = load_model_and_tokenizer(has_gpu)
    
    # ---------------------------------------------------------
    # 步骤 3: 配置 LoRA
    # ---------------------------------------------------------
    print("\n3. 配置 LoRA...")
    
    # LoRA 的核心思想：在原始模型旁边添加一些"适配器"
    # 训练时只更新适配器的参数，原始模型保持不变
    # 这样可以用很少的参数达到微调的效果
    
    lora_config = LoraConfig(
        r=16,              # LoRA 秩，越大效果越好，但参数量也越多
        lora_alpha=32,     # LoRA 缩放因子
        target_modules=[   # 要应用 LoRA 的层
            "q_proj",      # Query 投影层
            "k_proj",      # Key 投影层
            "v_proj",      # Value 投影层
            "o_proj",      # Output 投影层
        ],
        lora_dropout=0.05, # Dropout 概率，防止过拟合
        bias="none",       # 不训练偏置项
        task_type="CAUSAL_LM",  # 因果语言模型任务
    )
    
    # ---------------------------------------------------------
    # 步骤 4: 配置训练参数
    # ---------------------------------------------------------
    
    # CPU 和 GPU 训练参数不同
    if has_gpu:
        optim = "paged_adamw_8bit"          # GPU 用 8bit 优化器省显存
        fp16 = True                         # GPU 用半精度加速
        use_cpu = False
    else:
        optim = "adamw_torch"               # CPU 用标准优化器
        fp16 = False                        # CPU 不用半精度
        use_cpu = True                      # CPU 训练
    
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,              # 模型保存路径
        num_train_epochs=NUM_TRAIN_EPOCHS,  # 训练轮数
        per_device_train_batch_size=BATCH_SIZE,  # 每 GPU 批次大小
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,  # 梯度累积
        optim=optim,                        # 优化器
        learning_rate=2e-4,                 # 学习率，越大训练越快但可能不稳定
        weight_decay=0.001,                 # 权重衰减，防止过拟合
        fp16=fp16,                          # 使用半精度浮点数，加快训练
        bf16=False,                         # 关闭 bf16
        use_cpu=use_cpu,                    # 使用 CPU
        logging_steps=10,                   # 每 10 步打印一次日志
        save_steps=50,                      # 每 50 步保存一次模型
        warmup_steps=2,                     # 预热步数
        report_to="none",                   # 不连接 WandB 等监控工具
        max_length=MAX_SEQ_LENGTH,          # 最大序列长度
    )
    
    # ---------------------------------------------------------
    # 步骤 5: 创建训练器
    # ---------------------------------------------------------
    print("\n4. 开始训练...")
    
    # 把 LoRA 配置应用到模型上
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # 打印可训练参数统计
    
    trainer = SFTTrainer(
        model=model,                        # 要训练的模型
        args=training_args,                 # 训练参数
        train_dataset=dataset,              # 训练数据
        processing_class=tokenizer,         # 分词器（新 API）
    )
    
    # ---------------------------------------------------------
    # 步骤 6: 开始训练
    # ---------------------------------------------------------
    # 这是最耗时的步骤，会自动进行前向传播、计算损失、反向传播
    trainer.train()
    
    # ---------------------------------------------------------
    # 步骤 7: 保存模型
    # ---------------------------------------------------------
    print("\n5. 保存模型...")
    trainer.model.save_pretrained(f"{OUTPUT_DIR}/final")
    print(f"   模型已保存到: {OUTPUT_DIR}/final")
    
    print("\n" + "=" * 50)
    print("训练完成!")
    print("=" * 50)


# ============================================================
# 6. 程序入口
# ============================================================

if __name__ == "__main__":
    """
    这行代码的意思是：当直接运行这个脚本时才执行 train() 函数
    导入这个模块时不会自动开始训练
    """
    train()