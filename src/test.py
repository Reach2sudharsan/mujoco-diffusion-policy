import gymnasium as gym

env = gym.make("InvertedPendulum-v5", render_mode="human")
obs, info = env.reset()

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

for _ in range(500):
    action = env.action_space.sample()  # random actions
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()