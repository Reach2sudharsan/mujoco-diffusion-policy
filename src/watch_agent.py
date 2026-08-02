from stable_baselines3 import PPO
import gymnasium as gym

model = PPO.load("diffusion_results/ppo_pendulum")
env = gym.make("InvertedPendulum-v5", render_mode="human")
obs, info = env.reset()

for _ in range(1000):
    action, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()