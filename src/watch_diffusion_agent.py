import torch
import gymnasium as gym
from diffusion_model import DiffusionPolicy, get_noise_schedule, sample_action

# Recreate the same setup used during training
obs_dim = 4
action_dim = 1
T = 100
betas, alphas, alphas_cumprod = get_noise_schedule(T=T)

model = DiffusionPolicy(obs_dim=obs_dim, action_dim=action_dim)
model.load_state_dict(torch.load("diffusion_results/diffusion_policy.pt"))
model.eval()

env = gym.make("InvertedPendulum-v5", render_mode="human")
obs, info = env.reset()

for _ in range(1000):
    obs_tensor = torch.tensor(obs, dtype=torch.float32)
    action = sample_action(model, obs_tensor, T, betas, alphas, alphas_cumprod, action_dim)
    action_np = action.squeeze(0).numpy()

    obs, reward, terminated, truncated, info = env.step(action_np)
    if terminated or truncated:
        obs, info = env.reset()

env.close()