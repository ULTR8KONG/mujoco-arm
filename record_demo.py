import imageio.v3 as iio
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

MODEL_NAME = "ppo_reacher_holding"
OUTPUT_FILE = "demo.gif"
EPISODE_STEPS = 200
SEED = 1000
FPS = 30

model = PPO.load(MODEL_NAME, device="cpu")
env = gym.make("Reacher-v5", render_mode="rgb_array", reward_control_weight=1.0)
frames = []

distance = None
episode_return = 0.0

try:
    observation, info = env.reset(seed=SEED)

    for step in range(EPISODE_STEPS):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)

        distance = float(np.linalg.norm(observation[8:10]))
        frames.append(env.render())

        if terminated or truncated:
            break
finally:
    env.close()

iio.imwrite(OUTPUT_FILE, frames, duration=1 / FPS, loop=0)

print(f"Model: {MODEL_NAME}")
print(f"Episode return: {episode_return:.3f}")
print(f"Final fingertip distance: {100 * distance:.2f} cm")
print(f"Saved demonstration: {OUTPUT_FILE}")
