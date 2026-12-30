"""Asymmetric actor-critic PPO for gate racing (plan §4).

Key design choices (all traceable to the plan / Swift / SimpleFlight):
  - Asymmetric actor-critic: the ACTOR sees only the delayed, noisy 23-dim
    estimate (obs from GateRacingEnv); the CRITIC additionally sees the true
    state + identified dynamics params (privileged_state()), which is only
    available in simulation. This makes value estimation far less noisy without
    leaking privileged info to the deployable policy.
  - Action space: 4-dim squashed Gaussian -> CTBR [throttle, roll, pitch, yaw].
    tanh squash guarantees bounded commands; throttle is remapped to [0,1].
  - GAE + clipped surrogate + value loss + small entropy bonus + gradient clip.
  - Action-difference regularization is already inside the env reward
    (SimpleFlight); domain randomization and observation-delay injection are
    controlled by EnvConfig (dr_strength, delay_range_ms).
  - Pure CPU-friendly torch MLP (2x128), inference <1ms.

This module is transport-agnostic: GateRacingEnv is the reference contract;
the same PPO class can wrap a Flightmare vectorized env later (§4, §7).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from autoflight.sim.gate_env import EnvConfig, GateRacingEnv
from autoflight.track import Gate


def _mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...],
         activation=nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), activation()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, priv_dim: int, action_dim: int = 4,
                 hidden: tuple[int, ...] = (128, 128),
                 init_log_std: float = -1.5,
                 init_throttle: float = 0.175):
        super().__init__()
        self.actor_mean = _mlp(obs_dim, action_dim, hidden)
        self.critic = _mlp(priv_dim, 1, hidden)
        # Per-action learnable log std, clamped at forward to stay sane
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std))
        self.apply(self._init_weights)
        # Curriculum warm-start: initialize the throttle head bias so the
        # initial policy hovers (u0 = atanh(2*throttle - 1)), rather than
        # starting at 0.5 throttle which instantly crashes a 1S whoop.
        u0 = 0.5 * math.log((init_throttle + 1e-6) / (1.0 - init_throttle + 1e-6))
        with torch.no_grad():
            self.actor_mean[-1].bias[0].fill_(u0)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            nn.init.zeros_(m.bias)

    def actor(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs)
        log_std = self.log_std.clamp(-2.0, 0.3).expand_as(mean)
        return mean, log_std

    def value(self, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(priv).squeeze(-1)


def action_to_ctbr(squashed: np.ndarray) -> np.ndarray:
    """Map tanh-squashed [-1,1]^4 latent action -> CTBR [thr, roll, pitch, yaw]."""
    a = np.asarray(squashed, dtype=float).reshape(4)
    thr = 0.5 * (a[0] + 1.0)
    return np.array([thr, a[1], a[2], a[3]], dtype=float)


def log_prob_tanh_gaussian(mean: torch.Tensor, log_std: torch.Tensor,
                           action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob of tanh-squashed Gaussian, with tanh Jacobian correction.

    ``action`` is the squashed value a = tanh(u), u ~ N(mean, std).
    log p(a) = log N(u; mean, std) - log(1 - a^2).
    Also returns approximate (pre-squash) Gaussian entropy for the bonus.
    """
    a = action.clamp(-0.999, 0.999)
    u = torch.atanh(a)
    std = log_std.exp()
    logp = Normal(mean, std).log_prob(u) - torch.log1p(-a * a)
    entropy = Normal(mean, std).entropy().sum(dim=-1)
    return logp.sum(dim=-1), entropy


def compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
                gamma: float = 0.99, lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation for a single rollout of length T.

    ``values`` has length T+1 (includes bootstrap value after the last step).
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nonterminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    returns = adv + values[:-1]
    return adv, returns


@dataclass
class PPOConfig:
    total_steps: int = 200_000
    n_steps: int = 256                 # rollout horizon per env
    n_envs: int = 8                    # vectorized (sequential step) envs
    epochs: int = 4
    minibatch_size: int = 512
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = (128, 128)
    eval_every: int = 20_000
    eval_episodes: int = 8
    seed: int = 0
    log_every_updates: int = 1
    out_dir: str = "data/logs/rl"


def make_env(gates: list[Gate], cfg: EnvConfig, seed: int) -> GateRacingEnv:
    return GateRacingEnv(gates, cfg, seed=seed)


class PPO:
    def __init__(self, gates: list[Gate], env_cfg: EnvConfig,
                 cfg: PPOConfig | None = None):
        self.cfg = cfg or PPOConfig()
        self.env_cfg = env_cfg
        self.gates = gates
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

        self.envs = [make_env(gates, env_cfg, self.cfg.seed + 1000 + i)
                     for i in range(self.cfg.n_envs)]
        self.obss = np.stack([e.reset() for e in self.envs])
        obs_dim = self.envs[0].observation_dim()
        priv_dim = self.envs[0].privileged_state().shape[0]
        self.model = ActorCritic(obs_dim, priv_dim, action_dim=4,
                                 hidden=self.cfg.hidden)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.global_step = 0
        self.update_idx = 0
        self.history: list[dict] = []

    @torch.no_grad()
    def _act(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(obs, dtype=torch.float32)
        mean, log_std = self.model.actor(o)
        if deterministic:
            u = mean
        else:
            u = mean + log_std.exp() * torch.randn_like(mean)
        a = torch.tanh(u).numpy()
        v = self.model.value(torch.as_tensor(
            np.stack([e.privileged_state() for e in self.envs]), dtype=torch.float32)).numpy()
        logp, _ = log_prob_tanh_gaussian(mean, log_std, torch.as_tensor(a, dtype=torch.float32))
        return a, logp.numpy(), v

    def _collect(self) -> dict[str, np.ndarray]:
        n, T = self.cfg.n_envs, self.cfg.n_steps
        obs_dim = self.envs[0].observation_dim()
        priv_dim = self.envs[0].privileged_state().shape[0]
        b_obs = np.zeros((T, n, obs_dim), dtype=np.float32)
        b_priv = np.zeros((T, n, priv_dim), dtype=np.float32)
        b_act = np.zeros((T, n, 4), dtype=np.float32)
        b_logp = np.zeros((T, n), dtype=np.float32)
        b_rew = np.zeros((T, n), dtype=np.float32)
        b_done = np.zeros((T, n), dtype=np.bool_)
        b_val = np.zeros((T + 1, n), dtype=np.float32)

        for t in range(T):
            b_obs[t] = self.obss
            b_priv[t] = np.stack([e.privileged_state() for e in self.envs])
            a, logp, val = self._act(self.obss)
            b_act[t], b_logp[t], b_val[t] = a, logp, val
            next_obs = np.zeros_like(self.obss)
            for i, e in enumerate(self.envs):
                o, r, done, _ = e.step(action_to_ctbr(a[i]))
                b_rew[t, i], b_done[t, i], next_obs[i] = r, done, o
                if done:
                    next_obs[i] = e.reset()
            self.obss = next_obs
            self.global_step += n
        b_val[T] = self._act(self.obss)[2]

        # flatten across envs + time -> advantage per env stream
        adv = np.zeros((T, n), dtype=np.float32)
        ret = np.zeros((T, n), dtype=np.float32)
        for i in range(n):
            a_i, r_i = compute_gae(b_rew[:, i], b_val[:, i], b_done[:, i],
                                   self.cfg.gamma, self.cfg.lam)
            adv[:, i], ret[:, i] = a_i, r_i
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return {
            "obs": b_obs.reshape(T * n, obs_dim),
            "priv": b_priv.reshape(T * n, priv_dim),
            "act": b_act.reshape(T * n, 4),
            "logp": b_logp.reshape(T * n),
            "adv": adv.reshape(T * n),
            "ret": ret.reshape(T * n),
            "rew": b_rew.reshape(T * n),
            "done": b_done.reshape(T * n),
        }

    def _update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
        priv = torch.as_tensor(batch["priv"], dtype=torch.float32)
        act = torch.as_tensor(batch["act"], dtype=torch.float32)
        old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32)
        adv = torch.as_tensor(batch["adv"], dtype=torch.float32)
        ret = torch.as_tensor(batch["ret"], dtype=torch.float32)
        N = obs.shape[0]
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0,
                 "approx_kl": 0.0, "clip_frac": 0.0}
        n_batches = 0

        for _ in range(self.cfg.epochs):
            perm = torch.randperm(N)
            for s in range(0, N, self.cfg.minibatch_size):
                idx = perm[s:s + self.cfg.minibatch_size]
                mean, log_std = self.model.actor(obs[idx])
                logp, ent = log_prob_tanh_gaussian(mean, log_std, act[idx])
                ratio = (logp - old_logp[idx]).exp()
                surr1 = ratio * adv[idx]
                surr2 = ratio.clamp(1 - self.cfg.clip_eps,
                                    1 + self.cfg.clip_eps) * adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                v_pred = self.model.value(priv[idx])
                v_loss = ((v_pred - ret[idx]) ** 2).mean()
                loss = (pg_loss + self.cfg.value_coef * v_loss
                        - self.cfg.entropy_coef * ent.mean())
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = (old_logp[idx] - logp).mean().item()
                    stats["approx_kl"] += kl
                    stats["clip_frac"] += ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item()
                stats["pg_loss"] += pg_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent.mean().item()
                n_batches += 1
        for k in stats:
            stats[k] /= max(n_batches, 1)
        return stats

    @torch.no_grad()
    def evaluate(self, episodes: int = 8, deterministic: bool = True) -> dict[str, float]:
        """Evaluate current policy on freshly seeded envs; no privileged leak."""
        ev = GateRacingEnv(self.gates, self.env_cfg, seed=self.cfg.seed + 99_999)
        finishes, crashes, rewards, times = 0, 0, [], []
        for ep in range(episodes):
            obs = ev.reset(seed=self.cfg.seed + 50_000 + ep)
            total_r = 0.0
            for _ in range(int(self.env_cfg.max_episode_s / self.env_cfg.dt)):
                o = torch.as_tensor(obs[None], dtype=torch.float32)
                mean, _ = self.model.actor(o)
                if deterministic:
                    u = mean
                else:
                    u = mean + self.model.log_std.clamp(-2.0, 0.3).exp() * torch.randn_like(mean)
                a = torch.tanh(u).numpy()[0]
                obs, r, done, info = ev.step(action_to_ctbr(a))
                total_r += r
                if done:
                    finishes += int(info["finished"])
                    crashes += int(info["crashed"])
                    times.append(info["time_s"])
                    break
            rewards.append(total_r)
        return {
            "finish_rate": finishes / max(episodes, 1),
            "crash_rate": crashes / max(episodes, 1),
            "mean_reward": float(np.mean(rewards)),
            "mean_time_s": float(np.mean(times)) if times else float("nan"),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "cfg": asdict(self.cfg),
                    "global_step": self.global_step}, p)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.global_step = ckpt["global_step"]

    def train(self, log_path: str | Path | None = None) -> list[dict]:
        out = Path(log_path) if log_path else Path(self.cfg.out_dir) / "train_log.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        next_eval = self.cfg.eval_every
        while self.global_step < self.cfg.total_steps:
            batch = self._collect()
            stats = self._update(batch)
            self.update_idx += 1
            if (self.update_idx % self.cfg.log_every_updates == 0
                    or self.global_step >= self.cfg.total_steps):
                rec = {"step": self.global_step, "update": self.update_idx,
                       "mean_reward": float(batch["rew"].mean()),
                       "episodes_done": int(batch["done"].sum()),
                       **stats,
                       "elapsed_s": round(time.perf_counter() - t0, 1)}
                if self.global_step >= next_eval or self.global_step >= self.cfg.total_steps:
                    rec["eval"] = self.evaluate(self.cfg.eval_episodes)
                    next_eval += self.cfg.eval_every
                self.history.append(rec)
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[step {rec['step']:>8d}] R={rec['mean_reward']:>7.2f} "
                      f"pg={rec['pg_loss']:>7.3f} v={rec['v_loss']:>7.3f} "
                      f"kl={rec['approx_kl']:>7.4f} "
                      + (f"finish={rec['eval']['finish_rate']:.2f} "
                         f"crash={rec['eval']['crash_rate']:.2f} " if "eval" in rec else "")
                      + f"t={rec['elapsed_s']:.1f}s", flush=True)
        self.save(Path(self.cfg.out_dir) / "last.pt")
        return self.history
