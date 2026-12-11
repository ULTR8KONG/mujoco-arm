import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

model = PPO.load("ppo_reacher_holding", device="cpu")
env = gym.make("Reacher-v5", reward_control_weight=1.0)

try:
    # Noise standard deviation in metres: none, 1 cm, and 3 cm.
    for noise_std in (0.0, 0.01, 0.03):
        episode_returns = []
        true_distances = []

        for episode in range(10):
            observation, info = env.reset(seed=1000 + episode)
            noise_rng = np.random.default_rng(2000 + episode)
            episode_return = 0.0
            terminated = truncated = False

            while not (terminated or truncated):
                # Only corrupt the fingertip-to-target x and y measurements.
                noisy_observation = observation.copy()
                noisy_observation[8:10] += noise_rng.normal(0.0, noise_std, size=2)
                action, _ = model.predict(noisy_observation, deterministic=True)

                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                # Measure performance using the true, uncorrupted observation.
                true_distances.append(float(np.linalg.norm(observation[8:10])))

            episode_returns.append(episode_return)

        print(f"Noise standard deviation: {100 * noise_std:.0f} cm per axis")
        print(f"  Mean return: {np.mean(episode_returns):.3f}")
        print(f"  Mean true fingertip distance: {100 * np.mean(true_distances):.2f} cm")
finally:
    env.close()
