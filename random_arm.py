import gymnasium as gym

env = gym.make("Reacher-v5", render_mode="human")
observation, info = env.reset()

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
print("Initial observation:", observation)

for step in range(500):
    action = env.action_space.sample()
    if step == 0:
        print("First random action:", action)
    observation, reward, terminated, truncated, info = env.step(action)

    if step == 0:
        print("First step reward:", reward)
        print("First step reward components:", info)

    if terminated or truncated:
        observation, info = env.reset()

env.close()
