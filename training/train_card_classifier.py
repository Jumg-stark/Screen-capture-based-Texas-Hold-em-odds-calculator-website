#!/usr/bin/env python3
"""
德州扑克卡牌识别模型训练 + 导出 ONNX
=====================================
功能：
1. 自动生成合成扑克牌图片（可替换成真实截图数据）
2. 训练轻量 CNN，同时输出点数(13类) + 花色(4类)
3. 导出 ONNX 模型，供网页 onnxruntime-web 使用

使用方法：
    pip install torch torchvision pillow onnx onnxruntime
    python train_card_classifier.py

生成的文件（自动放到 ../models/）：
    card_classifier.onnx
    labels.json
"""

import os
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np

# ======================== 配置 ========================
IMG_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 12
LR = 1e-3
NUM_SYNTHETIC = 8000          # 合成图片数量（可调大）
OUTPUT_DIR = Path(__file__).parent.parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = OUTPUT_DIR / "card_classifier.onnx"
LABELS_PATH = OUTPUT_DIR / "labels.json"

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["s", "h", "d", "c"]          # spades hearts diamonds clubs
SUIT_SYMBOLS = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_COLORS = {"s": (20, 20, 20), "h": (200, 30, 30), "d": (200, 30, 30), "c": (20, 20, 20)}

# ======================== 合成数据生成 ========================
def generate_card_image(rank: str, suit: str, size=IMG_SIZE) -> Image.Image:
    """生成一张带随机扰动的扑克牌角标图片（模拟屏幕截图风格）"""
    # 背景颜色随机（模拟不同主题）
    bg_colors = [(245, 245, 245), (30, 30, 40), (20, 80, 40), (15, 15, 25), (240, 230, 210)]
    bg = random.choice(bg_colors)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # 尝试加载字体，失败则用默认
    try:
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font_large = ImageFont.load_default()
        font_small = font_large

    color = SUIT_COLORS[suit]
    symbol = SUIT_SYMBOLS[suit]

    # 点数 + 花色
    text = f"{rank}\n{symbol}"
    # 简单居中
    draw.multiline_text((6, 4), text, fill=color, font=font_large, spacing=2)

    # 随机旋转、噪声、模糊、亮度对比度（模拟真实屏幕）
    if random.random() < 0.7:
        angle = random.uniform(-8, 8)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=bg)

    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.75, 1.25))
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.8, 1.3))

    # 轻微噪点
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, random.uniform(3, 12), arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    return img


class SyntheticCardDataset(Dataset):
    def __init__(self, num_samples=NUM_SYNTHETIC, transform=None):
        self.samples = []
        self.transform = transform
        for _ in range(num_samples):
            rank = random.choice(RANKS)
            suit = random.choice(SUITS)
            self.samples.append((rank, suit))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rank, suit = self.samples[idx]
        img = generate_card_image(rank, suit)
        if self.transform:
            img = self.transform(img)
        rank_idx = RANKS.index(rank)
        suit_idx = SUITS.index(suit)
        return img, rank_idx, suit_idx


# ======================== 模型 ========================
class CardClassifier(nn.Module):
    """轻量共享骨干 + 双头（点数 + 花色）"""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.rank_head = nn.Linear(128, 13)
        self.suit_head = nn.Linear(128, 4)

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        return self.rank_head(feat), self.suit_head(feat)


# ======================== 训练 ========================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    dataset = SyntheticCardDataset(NUM_SYNTHETIC, transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = CardClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        correct_rank = 0
        correct_suit = 0
        total = 0
        for imgs, ranks, suits in loader:
            imgs = imgs.to(device)
            ranks = ranks.to(device)
            suits = suits.to(device)

            optimizer.zero_grad()
            rank_logits, suit_logits = model(imgs)
            loss = criterion(rank_logits, ranks) + criterion(suit_logits, suits)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct_rank += (rank_logits.argmax(1) == ranks).sum().item()
            correct_suit += (suit_logits.argmax(1) == suits).sum().item()
            total += imgs.size(0)

        print(f"Epoch {epoch+1}/{EPOCHS}  loss={total_loss/total:.4f}  "
              f"rank_acc={correct_rank/total:.3f}  suit_acc={correct_suit/total:.3f}")

    # 保存标签
    labels = {"ranks": RANKS, "suits": SUITS}
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"标签已保存: {LABELS_PATH}")

    # 导出 ONNX
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    export_kwargs = dict(
        input_names=["images"],
        output_names=["rank_logits", "suit_logits"],
        dynamic_axes={
            "images": {0: "batch"},
            "rank_logits": {0: "batch"},
            "suit_logits": {0: "batch"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(ONNX_PATH), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(ONNX_PATH), **export_kwargs)
    print(f"ONNX 模型已导出: {ONNX_PATH}")
    print("请把 card_classifier.onnx 和 labels.json 复制到网站目录使用。")


if __name__ == "__main__":
    train()
