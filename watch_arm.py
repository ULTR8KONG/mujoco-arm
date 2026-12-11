import gymnasium as gym
from stable_baselines3 import PPO

model = PPO.load("ppo_reacher_holding", device="cpu")
print("Watching model: ppo_reacher_holding")
env = gym.make("Reacher-v5", render_mode="human", reward_control_weight=1.0)
episode_returns = []

try:
    for episode in range(10):
        # Each seed gives a repeatable starting state and target.
        observation, info = env.reset(seed=1000 + episode)
        episode_return = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)

        episode_returns.append(episode_return)
        print(f"Episode {episode + 1}: return = {episode_return:.3f}")
finally:
    env.close()

print(f"Mean PPO return: {sum(episode_returns) / len(episode_returns):.3f}")
