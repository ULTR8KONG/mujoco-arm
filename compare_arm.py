import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

policies = {
    "Random": None,
    "PPO first run": PPO.load("ppo_reacher", device="cpu"),
    "PPO longer run": PPO.load("ppo_reacher_longer", device="cpu"),
    "PPO 500k run": PPO.load("ppo_reacher_500k", device="cpu"),
    "PPO holding run": PPO.load("ppo_reacher_holding", device="cpu"),
    "PPO lower penalty": PPO.load("ppo_reacher_low_effort", device="cpu"),
}
# Use the same reward formula for every policy during evaluation.
env = gym.make("Reacher-v5", reward_control_weight=1.0)

try:
    for policy_name, model in policies.items():
        episode_returns = []
        distances = []
        command_efforts = []
        # Make the random-action sequence repeatable too.
        env.action_space.seed(12345)

        for episode in range(10):
            # All policies get the same ten starting states and targets.
            observation, info = env.reset(seed=1000 + episode)
            episode_return = 0.0
            terminated = truncated = False

            while not (terminated or truncated):
                if model is None:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(observation, deterministic=True)

                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                # These two values are fingertip position minus target position.
                distance = np.linalg.norm(observation[8:10])
                distances.append(float(distance))
                command_efforts.append(float(np.square(action).sum()))

            episode_returns.append(episode_return)

        print(f"{policy_name} over 10 episodes:")
        print(f"  Mean return (evaluation penalty weight 1.0): {np.mean(episode_returns):.3f}")
        print(f"  Mean fingertip distance: {100 * np.mean(distances):.2f} cm")
        print(f"  Mean squared-command sum: {np.mean(command_efforts):.4f}")
finally:
    env.close()
