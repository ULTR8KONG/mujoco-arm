import gymnasium as gym
from stable_baselines3 import PPO

# Simulate without a window so training can run faster.
env = gym.make("Reacher-v5")

# The policy is a neural network that learns actions from observations.
model = PPO("MlpPolicy", env, verbose=1, seed=42, device="cpu")
model.learn(total_timesteps=20_000)
model.save("ppo_reacher")

env.close()
print("Training finished. Saved model to ppo_reacher.zip")
