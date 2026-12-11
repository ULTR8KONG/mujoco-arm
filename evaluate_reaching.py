import argparse

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

EPISODES = 100
TARGET_DISTANCE = 0.03  # 3 cm, measured in metres.
HOLD_STEPS = 10

parser = argparse.ArgumentParser(description="Measure reaching with the saved PPO model.")
parser.add_argument(
    "--max-steps", type=int, choices=(50, 200), default=50,
    help="Episode length: 50 steps is 1 second; 200 steps is 4 seconds.",
)
parser.add_argument(
    "--model", default="ppo_reacher_500k",
    help="Saved PPO model name or path, without the .zip extension.",
)
args = parser.parse_args()

model = PPO.load(args.model, device="cpu")
env = gym.make("Reacher-v5", reward_control_weight=1.0, max_episode_steps=args.max_steps)
final_distances = []
final_joint_speeds = []
reached_count = 0
held_count = 0

try:
    for episode in range(EPISODES):
        observation, info = env.reset(seed=1000 + episode)
        distances = []
        terminated = truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            distances.append(float(np.linalg.norm(observation[8:10])))

        final_distances.append(distances[-1])
        final_joint_speeds.append(float(np.linalg.norm(observation[6:8])))
        # Passing near the target once is different from remaining nearby.
        if min(distances) <= TARGET_DISTANCE:
            reached_count += 1
        if len(distances) >= HOLD_STEPS and all(
            distance <= TARGET_DISTANCE for distance in distances[-HOLD_STEPS:]
        ):
            held_count += 1

    print(f"Model: {args.model}")
    print(f"Episodes: {EPISODES}, seeds 1000 through {999 + EPISODES}")
    print(f"Episode duration: {env.spec.max_episode_steps} steps ({env.spec.max_episode_steps * env.unwrapped.dt:.2f} simulated seconds)")
    print(f"Mean final fingertip distance: {100 * np.mean(final_distances):.2f} cm")
    print(f"Reached within 3 cm at least once: {reached_count}/{EPISODES}")
    print(f"Within 3 cm for all last {HOLD_STEPS} steps: {held_count}/{EPISODES}")
    print(f"Mean final joint-speed norm: {np.mean(final_joint_speeds):.3f} rad/s")
finally:
    env.close()
