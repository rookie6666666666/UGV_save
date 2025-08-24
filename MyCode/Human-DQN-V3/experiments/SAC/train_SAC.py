import gym
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import torch
import time
import os
from sac_agent import SACAgent
from envs.warehouse1 import (GridWorldEnv)
gym.register('GridWorld-v0', entry_point=GridWorldEnv)
env = gym.make('GridWorld-v0', render_mode=None)
state_dim = 2
action_dim = 5
agent = SACAgent(state_dim, action_dim)
method = "SAC"

num_episodes = 500
max_timesteps = 30000
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
env_name = env.env_name
print(env_name)

for episode in tqdm(range(num_episodes)):
    state, _ = env.reset()
    total_reward = 0

    for step in range(max_timesteps):
        action = agent.select_action(state)
        next_state, reward, done, _, _ = env.step(action)
        agent.add_experience(state, action, reward, next_state, done)
        agent.update()
        state = next_state
        total_reward += reward

        if done:
            break


rolling_length = 30
fig, axs = plt.subplots(ncols=3, figsize=(12, 5))
axs[0].set_title("Episode rewards")
# compute and assign a rolling average of the data to provide a smoother graph
reward = (
    np.convolve(
        np.array(env.return_queue).flatten(), np.ones(rolling_length), mode="valid"
    )
    / rolling_length
)
axs[0].plot(range(len(reward)), reward)

axs[1].set_title("Episode lengths")
length = (
    np.convolve(
        np.array(env.length_queue).flatten(), np.ones(rolling_length), mode="valid"
    )
    / rolling_length
)
axs[1].plot(range(len(length)), length)

axs[2].set_title("Training Error")
training_error = (
    np.convolve(np.array(agent.losses), np.ones(rolling_length), mode="valid")
    / rolling_length
)
axs[2].plot(range(len(training_error)), training_error)
plt.tight_layout()

plt.show()


grandparent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
target_dir = os.path.join(grandparent_dir,"visual")
os.makedirs(target_dir, exist_ok=True)
os.makedirs(target_dir, exist_ok=True)
os.makedirs(target_dir, exist_ok=True)
timestamp = time.strftime('%m%d%H%M%S')
reward_file_name = f'reward_{env_name}_{method}_{timestamp}.npy'
step_file_name = f'step_{env_name}_{method}_{timestamp}.npy'
loss_file_name = f'loss_{env_name}_{method}_{timestamp}.npy'
model_file_name = f'model_{env_name}_{method}_{timestamp}.pth'
trajectory_file_name = f'trajectory_{env_name}_{method}_{timestamp}.txt'
reward_file_path = os.path.join(target_dir, reward_file_name)
step_file_path = os.path.join(target_dir, step_file_name)
loss_file_path = os.path.join(target_dir, loss_file_name)
model_file_path = os.path.join(target_dir, model_file_name)
trajectory_file_path = os.path.join(target_dir, trajectory_file_name)

# Save the plot data
np.save(reward_file_path, reward)
np.save(step_file_path, length)
np.save(loss_file_path, training_error)
torch.save(agent.policy.state_dict(), model_file_path)

# 画出轨迹
sac_network = agent.policy
sac_network.load_state_dict(torch.load(model_file_path))
sac_network.eval()

state, _ = env.reset()
trajectory = [state]
episode_reward = 0
max_timesteps = 200
done = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for step in range(max_timesteps):
    action = agent.select_action(state)
    next_state, reward, done, _, _ = env.step(action)
    agent.add_experience(state, action, reward, next_state, done)
    agent.update()
    state = next_state
    trajectory.append(state)

with open(trajectory_file_path, 'w') as file:
    for coord in trajectory:
        file.write(f"{coord[0]}, {coord[1]}\n")
print("轨迹保存成功")






