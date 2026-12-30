"""Ablation evaluation for the P3 policy (plan §4 mandatory ablations).

Evaluates one trained checkpoint across controlled environment variations:
  1. delay:     none (0ms) / fixed (100ms) / random (60-150ms) / high (150-250ms)
  2. dynamics:  zero randomization / nominal (dr=1.0) / out-of-range (dr=1.5)
  3. residual:  hook for injecting real-flight perception/dynamics residuals (P4/P5)

This is a *diagnostic* on an existing policy (fast). The complementary
training-time ablation (train with dr_strength=0 and confirm it fails under
real randomization) is run via train_rl.py --dr-strength 0.

Usage:
  python tools/eval_ablations.py --ckpt data/logs/rl/single_full/last.pt \
      --stage single --episodes 12 --out data/logs/rl/ablation_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoflight.rl.ppo import PPO, PPOConfig
from autoflight.sim.gate_env import EnvConfig
from autoflight.track import min_time_profile
from tools.train_rl import build_gates


def run_case(agent: PPO, cfg: EnvConfig, episodes: int, seed: int = 777) -> dict:
    """Swap env config on a fresh eval env and run deterministic episodes."""
    from autoflight.sim.gate_env import GateRacingEnv

    ev = GateRacingEnv(agent.gates, cfg, seed=seed)
    finishes, crashes, rewards, times, gates_passed = 0, 0, [], [], []
    import torch
    from autoflight.rl.ppo import action_to_ctbr

    for ep in range(episodes):
        obs = ev.reset(seed=seed + ep * 37)
        r_sum = 0.0
        for _ in range(int(cfg.max_episode_s / cfg.dt)):
            with torch.no_grad():
                mean, _ = agent.model.actor(torch.as_tensor(obs[None], dtype=torch.float32))
            a = torch.tanh(mean).numpy()[0]
            obs, r, done, info = ev.step(action_to_ctbr(a))
            r_sum += r
            if done:
                finishes += int(info["finished"])
                crashes += int(info["crashed"])
                gates_passed.append(info["gate_idx"])
                times.append(info["time_s"])
                break
        rewards.append(r_sum)
    return {
        "finish_rate": finishes / episodes,
        "crash_rate": crashes / episodes,
        "mean_reward": round(float(sum(rewards) / episodes), 3),
        "mean_time_s": round(float(sum(times) / len(times)), 3) if times else None,
        "mean_gates": round(float(sum(gates_passed) / episodes), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage", choices=["single", "multi", "full"], default="single")
    ap.add_argument("--track-yaml", default=None)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--out", default="data/logs/rl/ablation_report.json")
    args = ap.parse_args()

    gates = build_gates(args.stage, args.track_yaml)
    base = EnvConfig()
    agent = PPO(gates, base, PPOConfig(n_envs=1, n_steps=8))
    agent.load(args.ckpt)

    cases = {
        "delay_none_0ms": EnvConfig(delay_range_ms=(0, 0)),
        "delay_fixed_100ms": EnvConfig(delay_range_ms=(100, 100)),
        "delay_random_60_150ms": EnvConfig(delay_range_ms=(60, 150)),
        "delay_high_150_250ms": EnvConfig(delay_range_ms=(150, 250)),
        "dr_zero": EnvConfig(dr_strength=0.0),
        "dr_nominal": EnvConfig(dr_strength=1.0),
        "dr_out_of_range_1.5": EnvConfig(dr_strength=1.5),
    }
    try:
        prof = min_time_profile(gates)
        baseline = {"total_time_s": round(prof.total_time_s, 3),
                    "target_1_2x_s": round(1.2 * prof.total_time_s, 3)}
    except ValueError:
        baseline = None  # single-gate stage has no inter-gate lap
    report = {"ckpt": args.ckpt, "stage": args.stage,
              "episodes_per_case": args.episodes, "baseline": baseline,
              "results": {}}
    for name, cfg in cases.items():
        res = run_case(agent, cfg, args.episodes)
        if baseline and res["finish_rate"] > 0 and res["mean_time_s"]:
            res["lap_ratio_vs_baseline"] = round(
                res["mean_time_s"] / baseline["total_time_s"], 3)
        report["results"][name] = res
        print(f"{name:26s} finish={res['finish_rate']:.2f} "
              f"crash={res['crash_rate']:.2f} R={res['mean_reward']:>7.2f} "
              f"gates={res['mean_gates']:.2f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
