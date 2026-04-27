import torch
import tiktoken
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import *
from model import Model
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from datasets import load_from_disk

def main():
    torch.manual_seed(TORCH_SEED)

    # ===================== 加载数据 =====================
    # with open('salse_taxtbook,txt', 'r') as f:
    #     text = f.read()
    # print("正在从本地加载数据集...")
    # dataset_path = "./novel-filtered" 
    # 
    # # 直接从本地文件夹加载！
    # ds = load_from_disk(dataset_path)
    # 
    # # 确保有 train 分割
    # if "train" not in ds:
    #     raise ValueError("数据集里没有找到 'train' 分割！")
    # 
    # text = "\n".join([item["text"] for item in ds["train"]])
    # print(f"✅ 数据集加载完成！总文本长度：{len(text):,} 字符")

    with open('Chinese_poetry.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    print(f"✅ 数据集加载完成！总文本长度：{len(text):,} 字符")


    encoding = tiktoken.get_encoding("cl100k_base")
    tokenized_text = encoding.encode(text)
    max_token_value = max(tokenized_text) + 1

    train_size = int(len(tokenized_text) * 0.9)
    train_data = tokenized_text[:train_size]
    valid_data = tokenized_text[train_size:]

    # ===================== 初始化模型 =====================
    model = Model(
        max_token_value=max_token_value,
        d_model=d_model,
        num_blocks=num_blocks,
        num_heads=num_heads,
        context_length=context_length,
        dropout=dropout,
        use_gradient_checkpointing=gradient_checkpointing
    ).to(device)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    # ===================== 获取批次函数 =====================
    def get_batch(split: str):
        data = train_data if split == 'train' else valid_data
        idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))
        x = torch.stack([torch.tensor(data[idx:idx + context_length]) for idx in idxs]).to(device)
        y = torch.stack([torch.tensor(data[idx + 1:idx + context_length + 1]) for idx in idxs]).to(device)
        return x, y

    # ===================== 评估损失函数 =====================
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'valid']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x_batch, y_batch = get_batch(split)
                logits, loss = model(x_batch, y_batch)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    # ===================== 训练循环 =====================
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tracked_losses = []
    best_val_loss = float('inf')
    best_model_path = 'best_model.pt'

    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss()
            tracked_losses.append(losses)
            print(f"step: {step}, Training loss: {losses['train'].item():.4f}, Validation loss: {losses['valid'].item():.4f}")
            current_val_loss = losses['valid'].item()
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                torch.save(model.state_dict(), best_model_path)
                print(f"  已保存最优模型！最优验证损失: {best_val_loss:.4f}")

        # ===================== 梯度累积 =====================
        accumulated_loss = 0
        for micro_step in range(gradient_accumulation_steps):
            xb, yb = get_batch('train')
            logits, loss = model(xb, yb)
            # 缩放损失，保持等效学习率
            loss = loss / gradient_accumulation_steps
            loss.backward()
            accumulated_loss += loss.item()

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    # ===================== 绘制 LOSS 曲线 =====================
    def plot_loss_curve(tracked_losses, eval_interval):
        train_losses = [loss['train'].item() for loss in tracked_losses]
        val_losses = [loss['valid'].item() for loss in tracked_losses]
        steps = [i * eval_interval for i in range(len(train_losses))]

        plt.figure(figsize=(10, 5))
        plt.plot(steps, train_losses, label='Training Loss', color='blue')
        plt.plot(steps, val_losses, label='Validation Loss', color='red')
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.title('Training & Validation Loss Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('loss_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('已保存损失曲线图：loss_curve.png')

    plot_loss_curve(tracked_losses, eval_interval)
    print(f"训练完成，最优模型已保存至: {best_model_path}")


if __name__ == '__main__':
    main()
