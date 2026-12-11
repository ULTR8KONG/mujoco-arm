import gymnasium as gym
from stable_baselines3 import PPO

SEED = 42

# Keep the same environment and reward as the first training run.
env = gym.make("Reacher-v5")
env.action_space.seed(SEED)

try:
    # Resume the saved learner instead of creating a new one.
    model = PPO.load("ppo_reacher", env=env, device="cpu")
    model.learn(total_timesteps=100_000, reset_num_timesteps=False)
    model.save("ppo_reacher_longer")
finally:
    env.close()

print("Training finished. Saved model to ppo_reacher_longer.zip")
