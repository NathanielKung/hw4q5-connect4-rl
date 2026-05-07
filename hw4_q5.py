"""
hw4_q5.py  —  Connect 4 RL Agents: DQN and PPO
INDENG 1/242B  Homework 4, Question 5

Everything in one file: Connect4 environment, random opponent,
evaluation helper, DQN agent, PPO agent, training loops.

Usage
-----
    python hw4_q5.py --mode dqn              # train DQN only
    python hw4_q5.py --mode ppo              # train PPO only
    python hw4_q5.py --mode both             # train both (default)
    python hw4_q5.py --dqn-episodes 8000     # override episode count
    python hw4_q5.py --ppo-steps 1000000     # override step count

Outputs
-------
    dqn_training.png   connect4_dqn.pt
    ppo_training.png   connect4_ppo.pt
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════
# Connect 4 Environment
#   Matches the connect4.env.Connect4Env API described in the
#   homework Code Reference Appendix.
# ═══════════════════════════════════════════════════════════════════

class Connect4Env:
    """
    Standard 6×7 Connect 4 environment.

    Observation shape : (2, rows, cols), float32
      channel 0 – current player's pieces
      channel 1 – opponent's pieces
    Action space      : int in [0, cols)  (column index)
    Rewards           : shaped (connect-2/3) + terminal (win / draw)
    """

    def __init__(
        self,
        rows: int = 6,
        cols: int = 7,
        connect2_reward: float = 0.05,
        connect3_reward: float = 0.10,
        win_reward: float = 1.0,
        loss_reward: float = -1.0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.connect2_reward = connect2_reward
        self.connect3_reward = connect3_reward
        self.win_reward = win_reward
        self.loss_reward = loss_reward

        self.board: np.ndarray = None         # +1 = player 1, −1 = player 2
        self.current_player: int = None
        self._mask: np.ndarray = None
        self.reset()

    # ── public API (mirrors connect4.env) ──────────────────────────

    def reset(self):
        self.board = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.current_player = 1
        self._refresh_mask()
        return self._obs(), {}

    def step(self, action: int):
        assert self._mask[action], f"Illegal action {action}"
        row = self._drop_row(action)
        self.board[row, action] = self.current_player

        win = self._is_win(row, action)
        full = bool(np.all(self.board != 0))
        done = win or full

        reward = self._shaped_reward(row, action)   # uses win check internally
        if full and not win:
            reward = 0.0                            # draw overrides shaped reward

        self.current_player = -self.current_player
        self._refresh_mask()
        return self._obs(), reward, done, {}

    def legal_actions(self) -> list[int]:
        return list(np.where(self._mask)[0])

    def legal_actions_mask(self) -> np.ndarray:
        return self._mask.copy()

    # ── internal helpers ────────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        obs = np.zeros((2, self.rows, self.cols), dtype=np.float32)
        obs[0] = (self.board == self.current_player)
        obs[1] = (self.board == -self.current_player)
        return obs

    def _refresh_mask(self) -> None:
        self._mask = np.array([self.board[0, c] == 0 for c in range(self.cols)], dtype=bool)

    def _drop_row(self, col: int) -> int:
        for r in range(self.rows - 1, -1, -1):
            if self.board[r, col] == 0:
                return r
        raise ValueError(f"Column {col} is full")

    def _run(self, row: int, col: int, dr: int, dc: int, player: int) -> int:
        cnt, r, c = 0, row + dr, col + dc
        while 0 <= r < self.rows and 0 <= c < self.cols and self.board[r, c] == player:
            cnt += 1; r += dr; c += dc
        return cnt

    def _is_win(self, row: int, col: int) -> bool:
        p = self.board[row, col]
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            if 1 + self._run(row, col, dr, dc, p) + self._run(row, col, -dr, -dc, p) >= 4:
                return True
        return False

    def _shaped_reward(self, row: int, col: int) -> float:
        if self._is_win(row, col):
            return self.win_reward
        p = self.board[row, col]
        best = max(
            1 + self._run(row, col, dr, dc, p) + self._run(row, col, -dr, -dc, p)
            for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]
        )
        if best >= 3:
            return self.connect3_reward
        if best >= 2:
            return self.connect2_reward
        return 0.0


# ═══════════════════════════════════════════════════════════════════
# Opponents  (mirrors connect4.opponents)
# ═══════════════════════════════════════════════════════════════════

class RandomAgent:
    """Selects a uniformly random legal column."""

    def __init__(self, seed=None) -> None:
        self._rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, legal_mask: np.ndarray) -> int:
        return int(self._rng.choice(np.where(legal_mask)[0]))


# ═══════════════════════════════════════════════════════════════════
# Evaluation helper  (mirrors connect4.evaluate)
# ═══════════════════════════════════════════════════════════════════

def evaluate_agent_pair(player_one, player_two, games: int = 100) -> dict:
    """
    player_one always moves first.
    Both agents must expose  select_action(obs, legal_mask) -> int | tuple.
    """
    env = Connect4Env()
    p1_wins = p2_wins = draws = 0

    for _ in range(games):
        obs, _ = env.reset()
        done = False
        turn = 0  # 0 = player_one, 1 = player_two

        while not done:
            legal_mask = env.legal_actions_mask()
            player = player_one if turn == 0 else player_two
            result = player.select_action(obs, legal_mask)
            action = result[0] if isinstance(result, tuple) else result
            obs, reward, done, _ = env.step(action)

            if done:
                if reward > 0.5:
                    if turn == 0:
                        p1_wins += 1
                    else:
                        p2_wins += 1
                else:
                    draws += 1

            turn ^= 1

    return {
        "player_one_wins": p1_wins,
        "player_two_wins": p2_wins,
        "draws": draws,
        "player_one_win_rate": p1_wins / games,
        "player_two_win_rate": p2_wins / games,
        "draw_rate": draws / games,
    }


# ═══════════════════════════════════════════════════════════════════
# Shared CNN backbone
# ═══════════════════════════════════════════════════════════════════

class ConvBackbone(nn.Module):
    """Three-layer CNN that consumes a (2, rows, cols) board observation."""

    def __init__(self, rows: int = 6, cols: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2,   64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        )
        self.out_dim = 128 * rows * cols

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


# ═══════════════════════════════════════════════════════════════════
# DQN
# ═══════════════════════════════════════════════════════════════════

class QNet(nn.Module):
    def __init__(self, rows: int = 6, cols: int = 7, hidden: int = 256) -> None:
        super().__init__()
        self.backbone = ConvBackbone(rows, cols)
        self.head = nn.Sequential(
            nn.Linear(self.backbone.out_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, cols),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000) -> None:
        self._buf: deque = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, next_mask, done) -> None:
        self._buf.append((obs, action, reward, next_obs, next_mask, done))

    def sample(self, n: int):
        batch = random.sample(self._buf, n)
        obs, acts, rews, nobs, nmasks, dones = map(np.array, zip(*batch))
        return obs, acts, rews.astype(np.float32), nobs, nmasks, dones.astype(np.float32)

    def __len__(self) -> int:
        return len(self._buf)


class DQNAgent:
    """
    DQN agent.

    Design choices
    --------------
    Network      : 3-layer CNN backbone → 2 FC layers → Q-values per column
    Optimizer    : Adam, lr = 1e-4
    Batch size   : 128
    Replay buffer: 100 000 transitions
    Target net   : hard-copy every 1 000 gradient steps
    ε-schedule   : 1.0 → 0.05, multiplicative decay 0.9997 per gradient step
    Loss         : Huber (smooth L1)
    Grad clip    : 10.0
    """

    def __init__(
        self,
        rows: int = 6,
        cols: int = 7,
        hidden: int = 256,
        lr: float = 1e-4,
        gamma: float = 0.99,
        buffer_cap: int = 100_000,
        batch_size: int = 128,
        target_freq: int = 1_000,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.9997,
    ) -> None:
        self.cols = cols
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_freq = target_freq
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

        self.q = QNet(rows, cols, hidden).to(DEVICE)
        self.q_tgt = QNet(rows, cols, hidden).to(DEVICE)
        self.q_tgt.load_state_dict(self.q.state_dict())
        self.q_tgt.eval()

        self.opt = optim.Adam(self.q.parameters(), lr=lr)
        self.buf = ReplayBuffer(buffer_cap)
        self._steps = 0

    # ── agent API ──────────────────────────────────────────────────

    def select_action(self, obs: np.ndarray, legal_mask: np.ndarray) -> int:
        if random.random() < self.eps:
            return int(np.random.choice(np.where(legal_mask)[0]))
        t = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
        m = torch.BoolTensor(legal_mask).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            q = self.q(t).masked_fill(~m, -1e9)
        return int(q.argmax(1).item())

    def store(self, obs, action, reward, next_obs, next_mask, done) -> None:
        self.buf.push(obs, action, reward, next_obs, next_mask, done)

    def update(self) -> float | None:
        if len(self.buf) < self.batch_size:
            return None
        obs, acts, rews, nobs, nmasks, dones = self.buf.sample(self.batch_size)

        obs_t    = torch.FloatTensor(obs).to(DEVICE)
        acts_t   = torch.LongTensor(acts).to(DEVICE)
        rews_t   = torch.FloatTensor(rews).to(DEVICE)
        nobs_t   = torch.FloatTensor(nobs).to(DEVICE)
        nmasks_t = torch.BoolTensor(nmasks).to(DEVICE)
        dones_t  = torch.FloatTensor(dones).to(DEVICE)

        q_cur = self.q(obs_t).gather(1, acts_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nq     = self.q_tgt(nobs_t).masked_fill(~nmasks_t, -1e9).max(1)[0]
            q_tgt  = rews_t + self.gamma * nq * (1.0 - dones_t)

        loss = F.smooth_l1_loss(q_cur, q_tgt)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        self._steps += 1
        if self._steps % self.target_freq == 0:
            self.q_tgt.load_state_dict(self.q.state_dict())
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        return loss.item()

    def save(self, path: str = "connect4_dqn.pt") -> None:
        torch.save(
            {"model_state_dict": self.q.state_dict(),
             "hidden_dim": 256,
             "env_config": {"rows": 6, "cols": 7}},
            path,
        )


def _dqn_episode(env: Connect4Env, agent: DQNAgent, opponent) -> float:
    """
    Run one two-player episode; return shaped reward from agent's perspective.

    Agent always moves first (player 1).  After each agent step the opponent
    immediately responds so the transition stored for the agent spans two
    half-moves: the agent's move + the opponent's reply.  This keeps the
    Markov property intact (next-obs is always from the agent's viewpoint).
    """
    obs, _ = env.reset()
    ep_r = 0.0

    while True:
        legal = env.legal_actions_mask()
        action = agent.select_action(obs, legal)
        next_obs, reward, done, _ = env.step(action)

        if done:
            agent.store(obs, action, reward, next_obs, np.zeros(env.cols, bool), True)
            ep_r += reward
            break

        # Opponent's half-move
        opp_legal  = env.legal_actions_mask()
        opp_action = opponent.select_action(next_obs, opp_legal)
        next_obs2, opp_reward, opp_done, _ = env.step(opp_action)
        next_mask2 = env.legal_actions_mask()

        if opp_done:
            # Give agent a loss penalty if opponent won; else keep shaped reward
            agent_r = env.loss_reward if opp_reward > 0.5 else reward
            agent.store(obs, action, agent_r, next_obs2, np.zeros(env.cols, bool), True)
            ep_r += agent_r
            break

        agent.store(obs, action, reward, next_obs2, next_mask2, False)
        ep_r += reward
        obs = next_obs2

    agent.update()
    return ep_r


def train_dqn(episodes: int = 5_000, eval_every: int = 500) -> tuple:
    env  = Connect4Env()
    opp  = RandomAgent(seed=0)
    agent = DQNAgent()

    ep_rewards:    list[float] = []
    eval_winrates: list[float] = []
    eval_eps:      list[int]   = []
    t0 = time.time()

    for ep in range(1, episodes + 1):
        ep_rewards.append(_dqn_episode(env, agent, opp))

        if ep % eval_every == 0:
            res = evaluate_agent_pair(agent, opp, games=200)
            wr  = res["player_one_win_rate"]
            eval_winrates.append(wr)
            eval_eps.append(ep)
            elapsed = time.time() - t0
            print(f"  [DQN] ep {ep:5d}/{episodes}  wr={wr:.2f}  ε={agent.eps:.3f}  {elapsed:.0f}s")

    training_time = time.time() - t0
    final_wr = evaluate_agent_pair(agent, opp, games=500)["player_one_win_rate"]
    print(f"\nDQN final win rate : {final_wr:.3f}  (training time {training_time:.0f}s)")

    # ── training plots ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    w = min(100, len(ep_rewards) // 4 or 1)
    ax1.plot(np.convolve(ep_rewards, np.ones(w) / w, mode="valid"))
    ax1.set(xlabel="Episode", ylabel=f"Moving-avg reward (w={w})",
            title="DQN — episode reward")
    ax2.plot(eval_eps, eval_winrates, "o-")
    ax2.axhline(0.8, color="red", ls="--", label="80% target")
    ax2.set(xlabel="Episode", ylabel="Win rate vs Random",
            title="DQN — evaluation", ylim=(0, 1))
    ax2.legend()
    plt.tight_layout()
    plt.savefig("dqn_training.png", dpi=110)
    plt.close()
    print("  Saved dqn_training.png")

    agent.save("connect4_dqn.pt")
    print("  Saved connect4_dqn.pt")
    return agent, final_wr, training_time


# ═══════════════════════════════════════════════════════════════════
# PPO
# ═══════════════════════════════════════════════════════════════════

class ActorCritic(nn.Module):
    """Shared-trunk actor-critic: one CNN → separate policy & value heads."""

    def __init__(self, rows: int = 6, cols: int = 7, hidden: int = 256) -> None:
        super().__init__()
        self.backbone = ConvBackbone(rows, cols)
        self.policy = nn.Sequential(
            nn.Linear(self.backbone.out_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, cols),
        )
        self.value = nn.Sequential(
            nn.Linear(self.backbone.out_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        return self.policy(feat), self.value(feat).squeeze(-1)


class PPOAgent:
    """
    PPO agent.

    Design choices
    --------------
    Network       : shared CNN backbone, separate policy + value heads
    Optimizer     : Adam, lr = 3e-4
    Rollout length: 1 024 agent steps per update
    Minibatch size: 256
    Epochs / update: 4
    Clip ε        : 0.2
    GAE λ         : 0.95,  γ = 0.99
    Entropy coef  : 0.01
    Value coef    : 0.5
    Grad clip     : 0.5
    """

    def __init__(
        self,
        rows: int = 6,
        cols: int = 7,
        hidden: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        n_epochs: int = 4,
        minibatch: int = 256,
        rollout_len: int = 1_024,
    ) -> None:
        self.gamma       = gamma
        self.lam         = lam
        self.clip        = clip
        self.vf_coef     = vf_coef
        self.ent_coef    = ent_coef
        self.n_epochs    = n_epochs
        self.minibatch   = minibatch
        self.rollout_len = rollout_len

        self.net = ActorCritic(rows, cols, hidden).to(DEVICE)
        self.opt = optim.Adam(self.net.parameters(), lr=lr)
        self._buf: list = []

    # ── agent API ──────────────────────────────────────────────────

    def select_action(self, obs: np.ndarray, legal_mask: np.ndarray):
        """Returns (action, log_prob, value)."""
        t = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
        m = torch.BoolTensor(legal_mask).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits, value = self.net(t)
            dist   = torch.distributions.Categorical(logits=logits.masked_fill(~m, -1e9))
            action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

    def store(self, obs, action, log_prob, reward, value, done, mask) -> None:
        self._buf.append((obs, action, log_prob, reward, value, done, mask))

    def _flush(self, last_value: float) -> float | None:
        if not self._buf:
            return None
        obs, acts, lps, rews, vals, dones, masks = map(list, zip(*self._buf))
        self._buf.clear()

        rews  = np.array(rews,  dtype=np.float32)
        vals  = np.array(vals,  dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)

        # Generalised Advantage Estimation
        adv = np.zeros_like(rews)
        g   = 0.0
        for t in reversed(range(len(rews))):
            nv    = last_value if t == len(rews) - 1 else vals[t + 1]
            delta = rews[t] + self.gamma * nv * (1 - dones[t]) - vals[t]
            g     = delta + self.gamma * self.lam * (1 - dones[t]) * g
            adv[t] = g
        ret = adv + vals

        obs_t   = torch.FloatTensor(np.array(obs)).to(DEVICE)
        acts_t  = torch.LongTensor(acts).to(DEVICE)
        lps_t   = torch.FloatTensor(lps).to(DEVICE)
        adv_t   = torch.FloatTensor(adv).to(DEVICE)
        ret_t   = torch.FloatTensor(ret).to(DEVICE)
        masks_t = torch.BoolTensor(np.array(masks)).to(DEVICE)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(obs_t)
        total_loss = 0.0
        n_updates  = 0

        for _ in range(self.n_epochs):
            idx = torch.randperm(n)
            for s in range(0, n, self.minibatch):
                i  = idx[s: s + self.minibatch]
                lg, v = self.net(obs_t[i])
                d  = torch.distributions.Categorical(logits=lg.masked_fill(~masks_t[i], -1e9))
                lp = d.log_prob(acts_t[i])
                r  = (lp - lps_t[i]).exp()
                loss = (
                    -torch.min(r * adv_t[i], r.clamp(1 - self.clip, 1 + self.clip) * adv_t[i]).mean()
                    + self.vf_coef * F.mse_loss(v, ret_t[i])
                    - self.ent_coef * d.entropy().mean()
                )
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                total_loss += loss.item()
                n_updates  += 1

        return total_loss / max(n_updates, 1)

    def save(self, path: str = "connect4_ppo.pt") -> None:
        torch.save(
            {"model_state_dict": self.net.state_dict(),
             "hidden_dim": 256,
             "env_config": {"rows": 6, "cols": 7}},
            path,
        )


def train_ppo(total_steps: int = 800_000, eval_every: int = 80_000) -> tuple:
    env   = Connect4Env()
    opp   = RandomAgent(seed=0)
    agent = PPOAgent()

    obs, _ = env.reset()
    step   = 0
    ep_r   = 0.0
    ep_rewards:    list[float] = []
    eval_winrates: list[float] = []
    eval_steps_list: list[int] = []
    last_eval_step = -eval_every
    t0 = time.time()

    while step < total_steps:

        # ── collect one rollout ────────────────────────────────────
        collected = 0
        while collected < agent.rollout_len and step < total_steps:
            legal  = env.legal_actions_mask()
            action, lp, value = agent.select_action(obs, legal)
            next_obs, reward, done, _ = env.step(action)

            if done:
                agent.store(obs, action, lp, reward, value, True, legal)
                ep_r += reward
                ep_rewards.append(ep_r); ep_r = 0.0
                obs, _ = env.reset()
                collected += 1; step += 1
                continue

            # Opponent half-move
            opp_legal  = env.legal_actions_mask()
            opp_action = opp.select_action(next_obs, opp_legal)
            next_obs2, opp_reward, opp_done, _ = env.step(opp_action)

            if opp_done:
                agent_r = env.loss_reward if opp_reward > 0.5 else reward
                agent.store(obs, action, lp, agent_r, value, True, legal)
                ep_r += agent_r
                ep_rewards.append(ep_r); ep_r = 0.0
                obs, _ = env.reset()
            else:
                agent.store(obs, action, lp, reward, value, False, legal)
                ep_r  += reward
                obs    = next_obs2

            collected += 1; step += 1

        # ── update ────────────────────────────────────────────────
        with torch.no_grad():
            t   = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            _, lv = agent.net(t)
            last_v = lv.item()
        agent._flush(last_v)

        # ── evaluate ──────────────────────────────────────────────
        if step - last_eval_step >= eval_every:
            res = evaluate_agent_pair(agent, opp, games=200)
            wr  = res["player_one_win_rate"]
            eval_winrates.append(wr)
            eval_steps_list.append(step)
            last_eval_step = step
            elapsed = time.time() - t0
            print(f"  [PPO] step {step:7d}/{total_steps}  wr={wr:.2f}  {elapsed:.0f}s")

    training_time = time.time() - t0
    final_wr = evaluate_agent_pair(agent, opp, games=500)["player_one_win_rate"]
    print(f"\nPPO final win rate : {final_wr:.3f}  (training time {training_time:.0f}s)")

    # ── training plots ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    if len(ep_rewards) > 10:
        w = min(50, len(ep_rewards) // 4 or 1)
        ax1.plot(np.convolve(ep_rewards, np.ones(w) / w, mode="valid"))
    ax1.set(xlabel="Episode", ylabel="Moving-avg reward", title="PPO — episode reward")
    ax2.plot(eval_steps_list, eval_winrates, "o-")
    ax2.axhline(0.8, color="red", ls="--", label="80% target")
    ax2.set(xlabel="Step", ylabel="Win rate vs Random",
            title="PPO — evaluation", ylim=(0, 1))
    ax2.legend()
    plt.tight_layout()
    plt.savefig("ppo_training.png", dpi=110)
    plt.close()
    print("  Saved ppo_training.png")

    agent.save("connect4_ppo.pt")
    print("  Saved connect4_ppo.pt")
    return agent, final_wr, training_time


# ═══════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description="HW4 Q5 — Connect 4 DQN & PPO")
    parser.add_argument("--mode", choices=["dqn", "ppo", "both"], default="both",
                        help="Which agent(s) to train (default: both)")
    parser.add_argument("--dqn-episodes", type=int, default=5_000,
                        help="Training episodes for DQN (default: 5000)")
    parser.add_argument("--ppo-steps", type=int, default=800_000,
                        help="Environment steps for PPO (default: 800 000)")
    args = parser.parse_args()

    print(f"Device : {DEVICE}\n")

    results: dict[str, tuple[float, float]] = {}

    if args.mode in ("dqn", "both"):
        print("=== Training DQN ===")
        _, wr, t = train_dqn(episodes=args.dqn_episodes)
        results["DQN"] = (wr, t)

    if args.mode in ("ppo", "both"):
        print("\n=== Training PPO ===")
        _, wr, t = train_ppo(total_steps=args.ppo_steps)
        results["PPO"] = (wr, t)

    if len(results) > 1:
        print("\n=== Comparison (DQN vs PPO) ===")
        for name, (wr, t) in results.items():
            print(f"  {name:4s}  win-rate = {wr:.3f}   training-time = {t:.0f}s")


if __name__ == "__main__":
    main()
