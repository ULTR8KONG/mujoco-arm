import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

TARGET_DISTANCE = 0.03
DISTANCE_REWARD = 2.0
ADDITIONAL_TIMESTEPS = 500_000
SEED = 42


class HoldingRewardWrapper(gym.Wrapper):
    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        distance = np.linalg.norm(observation[8:10])

        if distance < TARGET_DISTANCE:
            reward = float(reward) + DISTANCE_REWARD

        return observation, reward, terminated, truncated, info


env = HoldingRewardWrapper(gym.make("Reacher-v5"))
env.action_space.seed(SEED)

try:
    model = PPO.load(
        "ppo_reacher_500k_backup",
        env=env,
        device="cpu",
        print_system_info=False,
    )

    model.learn(
        total_timesteps=ADDITIONAL_TIMESTEPS,
        reset_num_timesteps=False,
    )
    model.save("ppo_reacher_holding")
finally:
    env.close()

print("Training finished. Saved model to ppo_reacher_holding.zip")