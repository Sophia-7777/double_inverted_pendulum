from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm
from pendulum_env import DoubleInvertedPendulumEnv
import torch
from pathlib import Path

class ProgressBarCallback(BaseCallback):

    def __init__(self, total_timesteps):
        super().__init__()
        self.total_timesteps = total_timesteps
        self.pbar = None

    def _on_training_start(self):
        self.pbar = tqdm(
            total=self.total_timesteps,
            desc="PPO Training",
            unit="steps"
        )

    def _on_step(self):
        self.pbar.update(self.training_env.num_envs)
        return True

    def _on_training_end(self):
        self.pbar.close()

# Create environment
env = DoubleInvertedPendulumEnv()

# Check Gymnasium environment
check_env(env)

# Create PPO model
model = PPO(
    policy="MlpPolicy",
    env=env,

    learning_rate=3e-4,

    n_steps=2048,
    batch_size=256,

    n_epochs=10,

    gamma=0.99,
    gae_lambda=0.95,

    clip_range=0.2,

    ent_coef=0.0,

    policy_kwargs={
        "net_arch": {
            "pi": [256, 256],
            "vf": [256, 256]
        },
        "activation_fn": torch.nn.ReLU
    },

    verbose=1,

    device="cpu"
)


# Train PPO
total_timesteps = 1_000_000

model.learn(
    total_timesteps=total_timesteps,
    callback=ProgressBarCallback(total_timesteps)
)


# Save trained model
save_path = Path(__file__).resolve().parent / "ppo_double_pendulum"

model.save(str(save_path))

print("PPO training finished.")
print(f"Model saved to: {save_path}.zip")

env.close()