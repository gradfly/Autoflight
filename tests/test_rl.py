"""Unit tests for the PPO pipeline (plan §4) — CPU only, no hardware."""

import numpy as np
import torch

from autoflight.rl.ppo import (
    ActorCritic, PPO, PPOConfig, action_to_ctbr, compute_gae,
    log_prob_tanh_gaussian,
)
from autoflight.sim.gate_env import EnvConfig
from autoflight.track import Gate


def test_action_to_ctbr_bounds():
    a = action_to_ctbr(np.array([-1.0, 1.0, -1.0, 0.5]))
    assert np.allclose(a, [0.0, 1.0, -1.0, 0.5])
    a2 = action_to_ctbr(np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(a2, [1.0, 0.0, 0.0, 0.0])


def test_tanh_gaussian_logprob_finite():
    mean = torch.zeros(4, requires_grad=True)
    log_std = torch.full((4,), -1.0, requires_grad=True)
    act = torch.tanh(torch.tensor([0.0, 0.2, -0.3, 0.5]))
    logp, ent = log_prob_tanh_gaussian(mean, log_std, act)
    assert logp.shape == () and ent.shape == ()
    assert torch.isfinite(logp) and ent.item() > 0
    logp.backward()
    assert mean.grad is not None and torch.isfinite(mean.grad).all()


def test_gae_shapes_and_simple_case():
    r = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    v = np.zeros(4, dtype=np.float32)  # T+1
    d = np.array([False, False, True])
    adv, ret = compute_gae(r, v, d, gamma=1.0, lam=1.0)
    assert adv.shape == (3,) and ret.shape == (3,)
    # gamma=lam=1, zero values -> GAE = Monte-Carlo return-to-go
    assert np.allclose(adv, [1.0, 1.0, 1.0])
    assert np.allclose(ret, [1.0, 1.0, 1.0])


def test_actor_critic_asymmetry():
    ac = ActorCritic(23, 18, 4)
    mean, log_std = ac.actor(torch.zeros(2, 23))
    val = ac.value(torch.zeros(2, 18))
    assert mean.shape == (2, 4) and log_std.shape == (2, 4) and val.shape == (2,)
    # warm-start throttle bias -> initial hover ~0.175
    assert 0.10 < 0.5 * (torch.tanh(mean[0, 0]).item() + 1) < 0.25


def test_ppo_collect_update_save_load(tmp_path=None):
    import tempfile
    from pathlib import Path

    gates = [Gate(0, (0.0, 2.0, 0.6), (0.0, 1.0, 0.0))]
    env_cfg = EnvConfig(dr_strength=0.0, delay_range_ms=(0, 0))
    cfg = PPOConfig(total_steps=128, n_envs=2, n_steps=16, epochs=1,
                    minibatch_size=16, eval_every=128, eval_episodes=2,
                    out_dir=str(tmp_path or tempfile.mkdtemp()))
    agent = PPO(gates, env_cfg, cfg)
    batch = agent._collect()
    assert batch["obs"].shape == (32, 23)
    assert batch["act"].shape == (32, 4)
    assert np.isfinite(batch["adv"]).all() and np.isfinite(batch["ret"]).all()
    stats = agent._update(batch)
    assert all(np.isfinite(v) for v in stats.values())
    ev = agent.evaluate(episodes=2)
    assert 0.0 <= ev["finish_rate"] <= 1.0
    p = Path(cfg.out_dir) / "ckpt.pt"
    agent.save(p)
    agent2 = PPO(gates, env_cfg, cfg)
    agent2.load(p)
    with torch.no_grad():
        o = torch.as_tensor(batch["obs"][:1])
        m1, _ = agent.model.actor(o)
        m2, _ = agent2.model.actor(o)
    assert torch.allclose(m1, m2, atol=1e-6)


if __name__ == "__main__":
    for name in sorted(n for n in dir() if n.startswith("test_")):
        globals()[name]()
        print("PASS", name)
    print("ALL RL TESTS PASSED")
