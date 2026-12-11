import gymnasium as gym
from stable_baselines3 import PPO

SEED = 42

# Simulate without a window so training can run faster.
env = gym.make("Reacher-v5")
env.action_space.seed(SEED)

# The policy is a neural network that learns actions from observations.
model = PPO("MlpPolicy", env, verbose=1, seed=SEED, device="cpu")
model.learn(total_timesteps=20_000)
model.save("ppo_reacher")

env.close()
print("Training finished. Saved model to ppo_reacher.zip")
