# 德州扑克 · 屏幕识别 + 实时胜率助手

一套完整的可导出项目，包含：

1. **屏幕像素训练**：从客户端截图裁剪 → 标注 → 训练精细 52 类识别 → 导出 ONNX
2. **网页助手**：屏幕捕捉 + OCR / 像素模型识别 + 胜率 + 行动建议
3. **Deep CFR 示例**（Kuhn Poker）

适用于学习、本地练习与研究。**请勿用于正规线上扑克平台的实时辅助**（多数平台明确禁止）。

---

## 项目结构

```
texas-holdem-assistant/
├── README.md
├── requirements.txt
├── dataset/train/            # 52 个标签文件夹 As Ah ... Kc（放屏幕裁剪图）
├── training/
│   ├── train_card_classifier.py    # 合成数据快速试跑
│   └── train_from_screenshots.py   # ★ 基于真实屏幕像素训练
├── examples/
│   └── deep_cfr_kuhn.py
├── models/                   # 输出 card_pixel_classifier.onnx
└── web/
    └── index.html
```

---

## 精细识别：屏幕像素训练流程（推荐）

### 步骤 A — 收集像素样本

1. 打开 `web/index.html`，捕捉扑克窗口
2. 标记 7 个牌位后点 **「导出裁剪图（训练用）」**
3. 浏览器会下载 7 张 PNG
4. 把每张图**移动/重命名**到对应文件夹，例如：
   - 红桃 A → `dataset/train/Ah/`
   - 黑桃 10 → `dataset/train/10s/`
   - 方块 K → `dataset/train/Kd/`
5. 多收集不同主题、缩放、光照下的样本（每类建议 ≥ 20 张）

### 步骤 B — 训练

```bash
pip install -r requirements.txt
cd training
python train_from_screenshots.py --data ../dataset --epochs 30
```

输出：
- `models/card_pixel_classifier.onnx`
- `models/labels.json`

### 步骤 C — 网页使用

在网页中加载 `card_pixel_classifier.onnx`，点 **「像素模型识别」** 即可精细识别点数 + 花色。

### 快速试跑（合成数据，精度有限）

```bash
cd training
python train_card_classifier.py
```

### 2. 使用网页助手

直接用浏览器打开：

```
web/index.html
```

功能说明：

| 功能 | 说明 |
|------|------|
| 屏幕捕捉 | 点击「开始捕捉屏幕/窗口」，选择扑克客户端窗口 |
| 牌位标记 | 按顺序点击 7 张牌（建议点左上角点数区域） |
| **纯视觉 OCR** | Tesseract.js 识别点数 + 像素颜色判断红黑花色（无需训练） |
| ONNX 识别 | 可选，加载自训练的深度学习模型 |
| 手动输入 | 支持格式：`Ah`、`Kd`、`10s`、`Qc` 等 |
| 胜率计算 | 纯 JavaScript Monte Carlo，支持 1~8 个对手 |
| 行动建议 | 根据胜率 vs 底池赔率，给出 弃牌 / 让牌 / 跟注·加注 |

### 3. 运行最小 Deep CFR 示例

```bash
cd examples
python deep_cfr_kuhn.py
```

这是一个真正可运行的 **Deep Counterfactual Regret Minimization** 教学实现，基于经典的 Kuhn Poker（只有 J/Q/K 三张牌的极简扑克）。它展示了：

- 如何用神经网络近似 regret / advantage
- External Sampling MCCFR 的基本流程
- 训练后得到的近似纳什均衡策略

适合作为理解 DeepStack / Libratus / Pluribus 背后思想的入门代码。

---

## 使用流程建议

1. 打开 `web/index.html`
2. 先用**手动输入**几组牌测试胜率和行动建议是否正常
3. 运行训练脚本生成 ONNX
4. 在网页中加载 `card_classifier.onnx`
5. （进阶）根据真实客户端截图收集数据，替换合成数据继续微调模型

---

## 模型说明

- 输入：`float32[batch, 3, 64, 64]`（归一化到 [-1, 1]）
- 输出：
  - `rank_logits`：13 类（A,2,3,4,5,6,7,8,9,10,J,Q,K）
  - `suit_logits`：4 类（s,h,d,c）
- 当前使用合成数据训练，真实客户端需要额外采集截图微调才能达到高准确率。

---

## 注意事项

- 屏幕捕捉仅支持**桌面浏览器**（Chrome / Edge / Firefox / Safari macOS）。
- 真实扑克客户端 UI 差异很大，自动识别需要针对具体客户端收集标注数据。
- 本项目仅供学习与研究，使用实时辅助工具可能违反平台服务条款并导致封号。

---

## 后续可扩展方向

- 手动画框选择 7 个卡牌区域
- 加入位置、筹码深度、简单范围的决策逻辑
- 使用真实客户端截图继续训练
- 打包成 Electron / Tauri 桌面应用

有问题直接提即可。
