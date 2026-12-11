import gymnasium as gym
from stable_baselines3 import PPO

SEED = 42

# Motor commands now cost one tenth as much reward.
env = gym.make("Reacher-v5", reward_control_weight=0.1)
env.action_space.seed(SEED)

try:
    # Start a new policy with the same seed and PPO settings as before.
    model = PPO("MlpPolicy", env, verbose=1, seed=SEED, device="cpu")
    # Match the longer model's total number of environment steps.
    model.learn(total_timesteps=120_832)
    model.save("ppo_reacher_low_effort")
finally:
    env.close()

print("Training finished. Saved model to ppo_reacher_low_effort.zip")
