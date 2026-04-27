"""共享超参数配置"""

batch_size = 4          # 批次
context_length = 512     # 文本长度
d_model = 512            # 模型维度
num_blocks = 6          # transformer 块
num_heads = 8           # 多头头数
learning_rate = 3e-4    # 学习率
dropout = 0.2           # 丢弃率
max_iters = 20000         # 整体循环次数
eval_interval = 200      # 每50批次验证一次
eval_iters = 10         # 抽取20个批次做验证
import torch
if torch.cuda.is_available():
    device = 'cuda'
elif hasattr(torch, 'xpu') and torch.xpu.is_available():
    device = 'xpu'
else:
    device = 'cpu'
TORCH_SEED = 1337       # 固定随机种子

gradient_accumulation_steps = 2  # 变相扩大batch，训练更稳
gradient_checkpointing = True    # 省50%显存，必开