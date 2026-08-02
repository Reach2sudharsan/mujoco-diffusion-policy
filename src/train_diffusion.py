import torch
import torch.nn as nn
import numpy as np
from diffusion_model import DiffusionPolicy, get_noise_schedule, add_noise

# Load your dataset
observations = np.load("diffusion_results/observations.npy")
actions = np.load("diffusion_results/actions.npy")

obs_tensor = torch.tensor(observations, dtype=torch.float32)
action_tensor = torch.tensor(actions, dtype=torch.float32)

obs_dim = obs_tensor.shape[1]
action_dim = action_tensor.shape[1]

# Set up noise schedule and model
T = 100
betas, alphas, alphas_cumprod = get_noise_schedule(T=T)
model = DiffusionPolicy(obs_dim=obs_dim, action_dim=action_dim)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

n_epochs = 200
batch_size = 256
n_samples = obs_tensor.shape[0]

for epoch in range(n_epochs):
    permutation = torch.randperm(n_samples)
    epoch_loss = 0.0

    for i in range(0, n_samples, batch_size):
        idx = permutation[i:i+batch_size]
        obs_batch = obs_tensor[idx]
        action_batch = action_tensor[idx]

        # Pick a random noise step for each example in the batch
        t = torch.randint(0, T, (obs_batch.shape[0],))

        # Add noise to the actions
        noisy_action, true_noise = add_noise(action_batch, t, alphas_cumprod)

        # Ask the network to predict the noise
        predicted_noise = model(noisy_action, obs_batch, t)

        # Compare prediction to reality, update weights
        loss = loss_fn(predicted_noise, true_noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {epoch_loss / (n_samples // batch_size):.5f}")

torch.save(model.state_dict(), "diffusion_results/diffusion_policy.pt")
print("Training done, saved as diffusion_policy.pt")