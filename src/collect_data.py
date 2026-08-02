from stable_baselines3 import PPO
import gymnasium as gym
import numpy as np

model = PPO.load("diffusion_results/ppo_pendulum")
env = gym.make("InvertedPendulum-v5")

observations = []
actions = []

obs, info = env.reset()
for _ in range(50_000):
    action, _ = model.predict(obs, deterministic=False)
    observations.append(obs)
    actions.append(action)

    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

observations = np.array(observations)
actions = np.array(actions)

np.save("diffusion_results/observations.npy", observations)
np.save("diffusion_results/actions.npy", actions)

print("Collected:", observations.shape, actions.shape)
env.close()