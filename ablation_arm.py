import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

model = PPO.load("ppo_reacher_holding", device="cpu")
env = gym.make("Reacher-v5", reward_control_weight=1.0)

try:
    for condition in (
        "Accurate observations",
        "Fingertip offsets set to zero",
        "Joint speeds set to zero",
    ):
        episode_returns = []
        true_distances = []

        for episode in range(10):
            observation, info = env.reset(seed=1000 + episode)
            episode_return = 0.0
            terminated = truncated = False

            while not (terminated or truncated):
                policy_observation = observation.copy()
                if condition == "Fingertip offsets set to zero":
                    # Zero offsets falsely report that the fingertip is at the target.
                    policy_observation[8:10] = 0.0
                elif condition == "Joint speeds set to zero":
                    # Falsely report that both joints are stationary.
                    policy_observation[6:8] = 0.0
                action, _ = model.predict(policy_observation, deterministic=True)

                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                # Score the actual movement, not the altered sensor readings.
                true_distances.append(float(np.linalg.norm(observation[8:10])))

            episode_returns.append(episode_return)

        print(condition)
        print(f"  Mean return: {np.mean(episode_returns):.3f}")
        print(f"  Mean true fingertip distance: {100 * np.mean(true_distances):.2f} cm")
finally:
    env.close()
