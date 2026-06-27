"""
测试微调后的模型
"""

import torch
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

# 配置
BASE_MODEL = "Qwen/Qwen2-0.5B"  # 基础模型
ADAPTER_PATH = "../../output/qlora/final"  # 微调后的 LoRA 权重

def test_model():
    print("=" * 50)
    print("加载模型...")
    print("=" * 50)
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 加载基础模型
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # 加载 LoRA 权重
    print("\n加载 LoRA 权重...")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model.eval()
    
    print("\n模型加载完成！输入你的问题，按回车发送，输入 q 退出")
    print("-" * 50)
    
    # 对话循环
    while True:
        user_input = input("\n你: ").strip()
        
        if user_input.lower() == 'q':
            print("再见！")
            break
        
        if not user_input:
            continue
        
        # 构建提示
        prompt = f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        
        # 编码
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        
        # 解码
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取回答部分
        if "<|im_start|>assistant\n" in response:
            response = response.split("<|im_start|>assistant\n")[-1]
        response = response.strip()
        
        print(f"\n模型: {response}")

if __name__ == "__main__":
    test_model()