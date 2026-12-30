"""PPO training / evaluation CLI for Air65 gate racing (plan §4).

Examples:
  # quick offline smoke (CPU, seconds)
  python tools/train_rl.py --stage single --total-steps 20000 --n-envs 4 --n-steps 128

  # ablation: 0% domain randomization (should fail to generalize / learn poorly)
  python tools/train_rl.py --stage single --dr-strength 0 --total-steps 20000

  # ablation: fixed vs randomized observation delay
  python tools/train_rl.py --stage single --delay-mode fixed --total-steps 20000

  # evaluate a saved checkpoint deterministically over N episodes
  python tools/train_rl.py --eval-only data/logs/rl/single/last.pt --stage single --eval-episodes 20

NOTE: This uses the reference GateRacingEnv contract (fast numpy). Final
training at Swift scale (100 parallel x 1e8 steps) runs against Flightmare
with the same obs/action shapes; see plan §4 and §6 P3.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoflight.rl.ppo import PPO, PPOConfig
from autoflight.sim.gate_env import EnvConfig
from autoflight.track import Gate, Track


def build_gates(stage: str, track_yaml: str | None = None) -> list[Gate]:
    if stage == "single":
        return [Gate(0, (0.0, 2.5, 0.6), (0.0, 1.0, 0.0))]
    if stage == "multi":
        return [
            Gate(0, (0.0, 2.5, 0.6), (0.0, 1.0, 0.0)),
            Gate(1, (0.5, 5.0, 0.9), (0.1, 1.0, 0.0)),
            Gate(2, (-0.4, 7.5, 0.6), (-0.1, 1.0, 0.0)),
        ]
    if stage == "full":
        if track_yaml and Path(track_yaml).exists():
            tr = Track.from_yaml(track_yaml)
            return tr.gates
        # Placeholder 6-gate loop until real Track 1 survey CSV is imported (P0)
        return [
            Gate(0, (0.0, 2.5, 0.6), (0.0, 1.0, 0.0)),
            Gate(1, (0.8, 5.0, 0.7), (0.2, 1.0, 0.0)),
            Gate(2, (1.2, 7.5, 0.9), (0.0, 1.0, 0.0)),
            Gate(3, (0.0, 10.0, 0.7), (-0.2, 1.0, 0.0)),
            Gate(4, (-1.0, 7.5, 0.6), (-1.0, 0.0, 0.0)),
            Gate(5, (-1.0, 5.0, 0.8), (-1.0, 0.0, 0.0)),
        ]
    raise ValueError(f"unknown stage: {stage}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["single", "multi", "full"], default="single")
    ap.add_argument("--track-yaml", default=None)
    ap.add_argument("--total-steps", type=int, default=20_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dr-strength", type=float, default=1.0,
                    help="0 = no domain randomization (ablation)")
    ap.add_argument("--delay-mode", choices=["random", "fixed", "none"], default="random",
                    help="observation delay distribution injected into actor obs")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--eval-only", default=None)
    ap.add_argument("--eval-episodes", type=int, default=8)
    args = ap.parse_args()

    gates = build_gates(args.stage, args.track_yaml)
    delay = {"random": (60.0, 150.0), "fixed": (100.0, 100.0), "none": (0.0, 0.0)}
    env_cfg = EnvConfig(dr_strength=args.dr_strength,
                        delay_range_ms=delay[args.delay_mode])
    out_dir = args.out_dir or f"data/logs/rl/{args.stage}"
    ppo_cfg = PPOConfig(total_steps=args.total_steps, n_envs=args.n_envs,
                        n_steps=args.n_steps, epochs=args.epochs,
                        seed=args.seed, out_dir=out_dir,
                        eval_every=max(10_000, args.total_steps // 2),
                        eval_episodes=args.eval_episodes)
    agent = PPO(gates, env_cfg, ppo_cfg)
    if args.eval_only:
        agent.load(args.eval_only)
        ev = agent.evaluate(episodes=args.eval_episodes, deterministic=True)
        print(f"[EVAL {args.eval_only}] {ev}")
        return
    if args.resume:
        agent.load(args.resume)
    print(f"stage={args.stage} gates={len(gates)} dr={args.dr_strength} "
          f"delay={args.delay_mode} envs={args.n_envs} total={args.total_steps} "
          f"out={out_dir}", flush=True)
    agent.train(Path(out_dir) / "train_log.jsonl")


if __name__ == "__main__":
    main()
