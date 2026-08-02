import torch
import torch.nn as nn

class DiffusionPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, time_embed_dim=32, hidden_dim=256):
        super().__init__()

        # Turns a scalar timestep (e.g. "23 out of 50") into a small vector
        # the network can actually use meaningfully
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.Mish(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # Main network: takes [noisy_action, obs, time_embedding] concatenated
        # together, predicts the noise that was added to the action
        input_dim = action_dim + obs_dim + time_embed_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, noisy_action, obs, t):
        # t comes in as shape (batch,), reshape to (batch, 1) for the embedding layer
        t = t.float().unsqueeze(-1)
        t_embed = self.time_embed(t)

        x = torch.cat([noisy_action, obs, t_embed], dim=-1)
        predicted_noise = self.net(x)
        return predicted_noise

def get_noise_schedule(T=50, beta_start=1e-4, beta_end=0.02):
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod

def add_noise(clean_action, t, alphas_cumprod):
    noise = torch.randn_like(clean_action)  # random noise, same shape as action
    
    sqrt_alpha_cumprod_t = alphas_cumprod[t].sqrt().unsqueeze(-1)
    sqrt_one_minus_alpha_cumprod_t = (1 - alphas_cumprod[t]).sqrt().unsqueeze(-1)

    noisy_action = sqrt_alpha_cumprod_t * clean_action + sqrt_one_minus_alpha_cumprod_t * noise
    return noisy_action, noise

@torch.no_grad()
def sample_action(model, obs, T, betas, alphas, alphas_cumprod, action_dim):
    obs = obs.unsqueeze(0) if obs.dim() == 1 else obs  # ensure shape (1, obs_dim)
    x = torch.randn((obs.shape[0], action_dim))         # start from pure noise

    for t in reversed(range(T)):
        t_batch = torch.full((obs.shape[0],), t, dtype=torch.long)
        predicted_noise = model(x, obs, t_batch)

        alpha_t = alphas[t]
        alpha_cumprod_t = alphas_cumprod[t]
        beta_t = betas[t]

        # Remove the predicted noise, scaled appropriately
        mean = (1 / alpha_t.sqrt()) * (x - (beta_t / (1 - alpha_cumprod_t).sqrt()) * predicted_noise)

        if t > 0:
            noise = torch.randn_like(x)
            sigma_t = beta_t.sqrt()
            x = mean + sigma_t * noise
        else:
            x = mean  # no noise added on the very last step

    return x