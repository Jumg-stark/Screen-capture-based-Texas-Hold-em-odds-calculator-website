#!/usr/bin/env python3
"""
基于屏幕截图像素的卡牌点数 + 花色精细识别训练
================================================

数据目录结构（必须按此组织）：

    dataset/
      train/
        As/   img001.png  img002.png ...
        Ah/
        Ad/
        Ac/
        2s/  2h/  2d/  2c/
        ...
        Ks/  Kh/  Kd/  Kc/
      val/          # 可选，没有则自动从 train 划分
        ...

标签 = 文件夹名 = 点数(A,2-10,J,Q,K) + 花色(s,h,d,c)
例如：Ah = 红桃 A，10s = 黑桃 10，Kd = 方块 K

使用方法：
    1. 用网页「导出训练裁剪」收集图片，或自己截图裁剪
    2. 按上面结构放进 dataset/train/<标签>/
    3. pip install -r requirements.txt
    4. python train_from_screenshots.py --data ../dataset --epochs 30

输出：
    ../models/card_pixel_classifier.onnx
    ../models/labels.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageFilter

# -------------------- 标签 --------------------
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["s", "h", "d", "c"]
ALL_LABELS = [r + s for r in RANKS for s in SUITS]  # 52 类


def parse_label(name: str) -> tuple[str, str] | None:
    name = name.strip()
    if len(name) < 2:
        return None
    suit = name[-1].lower()
    rank = name[:-1].upper().replace("T", "10")
    if rank == "1":
        rank = "10"
    if rank not in RANKS or suit not in SUITS:
        return None
    return rank, suit


# -------------------- 数据集 --------------------
class CardCropDataset(Dataset):
    def __init__(self, root: Path, transform=None, img_size=64):
        self.samples: list[tuple[Path, int, int]] = []  # path, rank_idx, suit_idx
        self.transform = transform
        self.img_size = img_size

        if not root.exists():
            raise FileNotFoundError(f"数据目录不存在: {root}")

        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            parsed = parse_label(folder.name)
            if not parsed:
                print(f"[跳过] 无法解析标签文件夹: {folder.name}")
                continue
            rank, suit = parsed
            ri, si = RANKS.index(rank), SUITS.index(suit)
            for img_path in folder.glob("*"):
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                    self.samples.append((img_path, ri, si))

        if not self.samples:
            raise RuntimeError(
                f"{root} 下没有有效样本。请按 As/Ah/.../Kc 建立子文件夹并放入裁剪图。"
            )
        print(f"加载 {len(self.samples)} 张图，来自 {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, ri, si = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, ri, si


def build_transforms(img_size=64, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size + 8, img_size + 8)),
            transforms.RandomCrop(img_size),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


# -------------------- 模型：52 类 或 双头 --------------------
class PixelCardNet(nn.Module):
    """共享骨干 + 点数头 + 花色头（比 52 类 softmax 更稳）"""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.rank_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 13))
        self.suit_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, 4))

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.rank_head(f), self.suit_head(f)


# -------------------- 训练 --------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    data_root = Path(args.data)
    train_dir = data_root / "train"
    val_dir = data_root / "val"

    train_ds = CardCropDataset(train_dir, transform=build_transforms(args.img_size, train=True), img_size=args.img_size)

    if val_dir.exists() and any(val_dir.iterdir()):
        val_ds = CardCropDataset(val_dir, transform=build_transforms(args.img_size, train=False), img_size=args.img_size)
    else:
        # 自动划分 15% 验证
        n_val = max(1, int(len(train_ds) * 0.15))
        n_train = len(train_ds) - n_val
        # 需要两套 transform，简化：用同一套无训练增强仅在 train loader
        full = CardCropDataset(train_dir, transform=build_transforms(args.img_size, train=False), img_size=args.img_size)
        train_ds, val_ds = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(42))
        # 给 train 子集换增强
        train_ds.dataset.transform = build_transforms(args.img_size, train=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = PixelCardNet().to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct_r, correct_s, loss_sum = 0, 0, 0, 0.0
        for imgs, ranks, suits in train_loader:
            imgs = imgs.to(device)
            ranks = ranks.to(device)
            suits = suits.to(device)
            opt.zero_grad()
            pr, ps = model(imgs)
            loss = crit(pr, ranks) + crit(ps, suits)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * imgs.size(0)
            correct_r += (pr.argmax(1) == ranks).sum().item()
            correct_s += (ps.argmax(1) == suits).sum().item()
            total += imgs.size(0)
        sched.step()

        # 验证
        model.eval()
        vt, vr, vs = 0, 0, 0
        with torch.no_grad():
            for imgs, ranks, suits in val_loader:
                imgs = imgs.to(device)
                ranks, suits = ranks.to(device), suits.to(device)
                pr, ps = model(imgs)
                vr += (pr.argmax(1) == ranks).sum().item()
                vs += (ps.argmax(1) == suits).sum().item()
                vt += imgs.size(0)

        train_acc = (correct_r + correct_s) / (2 * max(total, 1))
        val_acc = (vr + vs) / (2 * max(vt, 1))
        print(
            f"Epoch {epoch:3d}/{args.epochs}  loss={loss_sum/max(total,1):.4f}  "
            f"train_acc={train_acc:.3f}  val_rank={vr/max(vt,1):.3f}  val_suit={vs/max(vt,1):.3f}  val_avg={val_acc:.3f}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), out_dir / "card_pixel_best.pt")

    # 导出 ONNX
    model.load_state_dict(torch.load(out_dir / "card_pixel_best.pt", map_location=device))
    model.eval()
    dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    onnx_path = out_dir / "card_pixel_classifier.onnx"
    export_kwargs = dict(
        input_names=["images"],
        output_names=["rank_logits", "suit_logits"],
        dynamic_axes={"images": {0: "batch"}, "rank_logits": {0: "batch"}, "suit_logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
    labels = {"ranks": RANKS, "suits": SUITS, "img_size": args.img_size}
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    print(f"\n完成。最佳 val_avg={best_acc:.3f}")
    print(f"ONNX: {onnx_path}")
    print(f"标签: {out_dir / 'labels.json'}")
    print("请在网页中加载 card_pixel_classifier.onnx 使用精细识别。")


def main():
    here = Path(__file__).resolve().parent
    project = here.parent
    p = argparse.ArgumentParser(description="屏幕像素卡牌识别训练")
    p.add_argument("--data", type=str, default=str(project / "dataset"), help="数据集根目录（含 train/）")
    p.add_argument("--out", type=str, default=str(project / "models"), help="输出目录")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img_size", type=int, default=64)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
