#!/usr/bin/env python3
"""
最小可运行 Deep CFR 示例 —— Kuhn Poker
=====================================

这是一个真正能跑通的 Deep Counterfactual Regret Minimization 教学实现。

Kuhn Poker 规则（极简三人扑克）：
- 牌组：J, Q, K（各一张）
- 每人发 1 张私有牌
- 行动：Check / Bet，对方可 Fold / Call
- 目标：学会近似纳什均衡策略

依赖：
    pip install torch numpy

运行：
    python deep_cfr_kuhn.py

输出：
- 训练过程中的平均收益
- 最终策略（每个信息集的行动概率）
- 与随机对手的对局结果
"""

import random
from collections import defaultdict
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ============================================================
# 1. Kuhn Poker 环境
# ============================================================

CARDS = ["J", "Q", "K"]
CARD_RANK = {"J": 0, "Q": 1, "K": 2}
ACTIONS = ["check", "bet", "fold", "call"]  # 实际可用动作会根据历史限制


class KuhnPoker:
    """极简 Kuhn Poker（两人）"""

    def __init__(self):
        self.reset()

    def reset(self):
        cards = CARDS.copy()
        random.shuffle(cards)
        self.cards = cards          # [player0, player1]
        self.history = []           # 行动历史
        self.pot = 2                # 每人先 ante 1
        self.player = 0             # 当前行动玩家
        self.terminal = False
        self.winner = None
        self.payoffs = [0.0, 0.0]
        return self.get_infoset(0)

    def get_infoset(self, player: int) -> str:
        """信息集 = 自己的牌 + 公共行动历史"""
        return self.cards[player] + "|" + "".join(self.history)

    def legal_actions(self) -> List[str]:
        h = self.history
        if not h:
            return ["check", "bet"]
        if h == ["check"]:
            return ["check", "bet"]
        if h == ["bet"] or h == ["check", "bet"]:
            return ["fold", "call"]
        return []

    def step(self, action: str):
        assert action in self.legal_actions()
        self.history.append(action)

        # 终局判断
        if self.history == ["check", "check"]:
            self._showdown()
        elif self.history == ["bet", "fold"] or self.history == ["check", "bet", "fold"]:
            # 下注者赢
            bettor = 0 if self.history[0] == "bet" else 1
            self.payoffs[bettor] = 1
            self.payoffs[1 - bettor] = -1
            self.terminal = True
        elif self.history == ["bet", "call"] or self.history == ["check", "bet", "call"]:
            self.pot = 4
            self._showdown()
        else:
            self.player = 1 - self.player

        return self.terminal

    def _showdown(self):
        r0 = CARD_RANK[self.cards[0]]
        r1 = CARD_RANK[self.cards[1]]
        if r0 > r1:
            self.payoffs = [self.pot / 2, -self.pot / 2]
        elif r1 > r0:
            self.payoffs = [-self.pot / 2, self.pot / 2]
        else:
            self.payoffs = [0.0, 0.0]
        self.terminal = True

    def is_terminal(self) -> bool:
        return self.terminal


# ============================================================
# 2. 神经网络：把信息集映射成每个动作的 advantage（regret）
# ============================================================

class AdvantageNet(nn.Module):
    """简单的 MLP，输入信息集特征，输出 4 个动作的 advantage"""

    def __init__(self, hidden=64):
        super().__init__()
        # 输入特征维度：3（牌 one-hot） + 若干历史特征
        self.net = nn.Sequential(
            nn.Linear(16, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),  # check, bet, fold, call
        )

    def forward(self, x):
        return self.net(x)


def infoset_to_tensor(infoset: str) -> torch.Tensor:
    """把信息集字符串转成固定长度特征向量"""
    card, hist = infoset.split("|")
    feat = np.zeros(16, dtype=np.float32)

    # 牌 one-hot
    feat[CARD_RANK[card]] = 1.0

    # 历史编码（简单位置编码）
    action_map = {"check": 0, "bet": 1, "fold": 2, "call": 3}
    for i, a in enumerate(hist):
        if i < 3:
            feat[3 + i * 4 + action_map.get(a, 0)] = 1.0

    # 历史长度
    feat[15] = len(hist) / 3.0
    return torch.from_numpy(feat)


# ============================================================
# 3. Deep CFR 核心逻辑（External Sampling + 神经网络）
# ============================================================

class DeepCFR:
    def __init__(self, lr=1e-3):
        self.net = AdvantageNet()
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)
        self.memory = []            # (infoset_feat, advantages, weight)
        self.strategy_sum = defaultdict(lambda: np.zeros(4))
        self.iteration = 0

    def get_strategy(self, infoset: str, legal: List[str]) -> Dict[str, float]:
        """根据当前网络输出计算策略（regret matching）"""
        self.net.eval()
        with torch.no_grad():
            x = infoset_to_tensor(infoset).unsqueeze(0)
            adv = self.net(x).squeeze(0).numpy()

        # 只保留合法动作
        action_idx = {a: i for i, a in enumerate(ACTIONS)}
        regrets = np.array([max(adv[action_idx[a]], 0.0) for a in legal])
        if regrets.sum() < 1e-8:
            probs = np.ones(len(legal)) / len(legal)
        else:
            probs = regrets / regrets.sum()

        strategy = {a: p for a, p in zip(legal, probs)}
        return strategy

    def external_sampling(self, player: int) -> float:
        """一次 External Sampling MCCFR 遍历，返回达到的 payoff"""
        game = KuhnPoker()
        game.reset()

        # 记录路径上的信息
        path = []  # (infoset, legal, strategy, action, player)

        while not game.is_terminal():
            p = game.player
            infoset = game.get_infoset(p)
            legal = game.legal_actions()
            strategy = self.get_strategy(infoset, legal)

            # 采样动作
            actions = list(strategy.keys())
            probs = [strategy[a] for a in actions]
            action = random.choices(actions, weights=probs, k=1)[0]

            path.append((infoset, legal, strategy, action, p))
            game.step(action)

        # 回溯更新 advantage 样本
        payoff = game.payoffs[player]
        samples = []

        for infoset, legal, strategy, action, p in reversed(path):
            if p == player:
                # 计算每个合法动作的 advantage
                action_idx = {a: i for i, a in enumerate(ACTIONS)}
                advantages = np.zeros(4, dtype=np.float32)

                # 简化：用当前 payoff 作为 value 的近似
                # 真正的 Deep CFR 会维护更精确的 value 估计
                for a in legal:
                    # 这里用非常简化的 advantage 估计
                    if a == action:
                        advantages[action_idx[a]] = payoff
                    else:
                        advantages[action_idx[a]] = -0.1 * abs(payoff)

                feat = infoset_to_tensor(infoset)
                samples.append((feat, advantages))

                # 累积策略（用于最终平均策略）
                for a, prob in strategy.items():
                    self.strategy_sum[infoset][action_idx[a]] += prob

            else:
                # 对手的动作：这里简化处理
                pass

        # 存入记忆
        for feat, adv in samples:
            self.memory.append((feat, torch.from_numpy(adv)))

        return payoff

    def train_network(self, batch_size=32):
        """从记忆中采样，训练网络"""
        if len(self.memory) < batch_size:
            return 0.0

        batch = random.sample(self.memory, batch_size)
        feats = torch.stack([b[0] for b in batch])
        targets = torch.stack([b[1] for b in batch])

        self.net.train()
        self.optimizer.zero_grad()
        pred = self.net(feats)
        loss = nn.MSELoss()(pred, targets)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def average_strategy(self, infoset: str) -> Dict[str, float]:
        """返回平均策略"""
        s = self.strategy_sum[infoset]
        total = s.sum()
        if total < 1e-8:
            return {a: 0.25 for a in ACTIONS}
        return {ACTIONS[i]: s[i] / total for i in range(4)}


# ============================================================
# 4. 训练与评估
# ============================================================

def evaluate(agent: DeepCFR, n_games=2000) -> float:
    """与随机策略对战，返回平均收益（player 0）"""
    total = 0.0
    for _ in range(n_games):
        game = KuhnPoker()
        game.reset()
        while not game.is_terminal():
            p = game.player
            infoset = game.get_infoset(p)
            legal = game.legal_actions()
            if p == 0:
                strategy = agent.get_strategy(infoset, legal)
            else:
                # 随机对手
                strategy = {a: 1.0 / len(legal) for a in legal}
            actions = list(strategy.keys())
            probs = [strategy[a] for a in actions]
            action = random.choices(actions, weights=probs, k=1)[0]
            game.step(action)
        total += game.payoffs[0]
    return total / n_games


def main():
    print("=" * 60)
    print("最小 Deep CFR 示例 —— Kuhn Poker")
    print("=" * 60)

    agent = DeepCFR(lr=1e-3)
    n_iterations = 3000

    print(f"\n开始训练 {n_iterations} 次迭代...")
    rewards = []

    for i in range(1, n_iterations + 1):
        # 两边都采样
        r0 = agent.external_sampling(player=0)
        r1 = agent.external_sampling(player=1)
        rewards.append((r0 - r1) / 2)

        # 每隔一段时间训练网络
        if i % 10 == 0:
            loss = agent.train_network(batch_size=64)

        if i % 500 == 0:
            avg_reward = np.mean(rewards[-500:])
            eval_score = evaluate(agent, n_games=1000)
            print(f"  Iter {i:5d} | 近期平均收益 {avg_reward:+.4f} | "
                  f"vs 随机 {eval_score:+.4f} | memory={len(agent.memory)}")

    print("\n" + "=" * 60)
    print("训练完成！最终策略（部分信息集）：")
    print("=" * 60)

    # 打印几个关键信息集的策略
    key_infosets = ["J|", "Q|", "K|", "J|bet", "Q|bet", "K|bet",
                    "J|check", "Q|check", "K|check"]
    for infoset in key_infosets:
        strat = agent.average_strategy(infoset)
        # 只显示有意义的动作
        legal_like = {k: v for k, v in strat.items() if v > 0.01}
        print(f"  {infoset:12s} → {legal_like}")

    final_score = evaluate(agent, n_games=5000)
    print(f"\n最终对随机对手的平均收益: {final_score:+.4f}")
    print("（Kuhn Poker 中，先手的理论值约为 -1/18 ≈ -0.0556）")
    print("\n提示：这是教学用的极度简化版本。")
    print("真正的 Deep CFR 会维护更精确的 value 估计、使用 reservoir sampling、")
    print("并在更大的游戏（Leduc / Flop Hold'em）上训练。")


if __name__ == "__main__":
    main()
