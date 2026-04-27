import torch
import tiktoken

from config import *
from model import Model
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from datasets import load_from_disk

def main():
    # ===================== 加载数据（仅用于获取 vocab size）=====================
    # with open('salse_taxtbook,txt', 'r') as f:
    #     text = f.read()
    # print("正在加载本地数据集...")
    # dataset_path = "./novel-filtered"  # 你下载好的路径
    # ds = load_from_disk(dataset_path)
    # 
    # # 拼接所有文本（和训练时完全一致）
    # text = "\n".join([item["text"] for item in ds["train"]])

    with open('Chinese_poetry.txt', 'r', encoding='utf-8') as f:
        text = f.read()


    encoding = tiktoken.get_encoding("cl100k_base")
    tokenized_text = encoding.encode(text)
    max_token_value = max(tokenized_text) + 1

    # ===================== 初始化模型并加载权重 =====================
    model = Model(
        max_token_value=max_token_value,
        d_model=d_model,
        num_blocks=num_blocks,
        num_heads=num_heads,
        context_length=context_length,
        dropout=dropout,
        use_gradient_checkpointing=gradient_checkpointing
    ).to(device)

    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    model.eval()
    print("模型加载成功！")

    # ===================== 文本生成 =====================
    start = '夜晚,'
    start_idx = encoding.encode(start)
    x = torch.tensor(start_idx, dtype=torch.long, device=device)[None, ...]
    y = model.generate(
    x,
    max_new_tokens=200,
    )

    print('---------------')
    print(encoding.decode(y[0].tolist()))
    print('---------------')


if __name__ == '__main__':
    main()
