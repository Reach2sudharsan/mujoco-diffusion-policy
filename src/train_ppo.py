from stable_baselines3 import PPO 
from stable_baselines3.common.env_util import make_vec_env

# Create the environment (no rendering during training — much faster)
env = make_vec_env("InvertedPendulum-v5", n_envs=4)

# Create the PPO agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log="./diffusion_results/ppo_tensorboard/"
)

# Train it
model.learn(total_timesteps=50_000)

# Save it so we can reload later without retraining
model.save("diffusion_results/ppo_pendulum")

print("Training done! Model saved as ppo_pendulum.zip")

