from ppo_agent import PPO
from ppo_network import PolicyNetwork,ValueNetwork
import gym
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import torch
import time
import os
from envs.warehouse4 import GridWorldEnv
env = GridWorldEnv(render_mode=None, size=50)
gym.register('GridWorld-v0', entry_point=GridWorldEnv)
env = gym.make('GridWorld-v0', render_mode=None)

input_dim = env.observation_space.shape[0]
output_dim = env.action_space.n

policy_network = PolicyNetwork(input_dim, output_dim)
value_network = ValueNetwork(input_dim)
ppo = PPO(policy_network, value_network)
method = "PPO"
num_episodes = 2000
max_timesteps = 30000
env = gym.wrappers.RecordEpisodeStatistics(env, deque_size=num_episodes)
env_name = env.env_name
print(env_name)

for episode in tqdm(range(num_episodes)):
    state = env.reset()[0]
    done = False
    episode_reward = 0
    states = []
    actions = []
    log_probs = []
    rewards = []
    next_states = []
    dones = []

    for t in range(max_timesteps):
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        action_probs = policy_network(state_tensor)
        action = torch.multinomial(action_probs, num_samples=1).item()
        log_prob = torch.log(action_probs.squeeze(0)[action]).item()

        next_state, reward, done, _, _ = env.step(action)

        states.append(state)
        actions.append(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        next_states.append(next_state)
        dones.append(done)

        state = next_state
        episode_reward += reward

        if done:
            break

    ppo.update(states, actions, log_probs, rewards, next_states, dones)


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
    np.convolve(np.array(ppo.policy_losses), np.ones(rolling_length), mode="valid")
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
torch.save(ppo.policy_network.state_dict(), model_file_path)
# 画出轨迹
ppo_network = ppo.policy_network
ppo_network.load_state_dict(torch.load(model_file_path))
ppo_network.eval()

state = env.reset()[0]
trajectory = [state]
done = False
episode_reward = 0
max_timesteps = 200
for t in range(max_timesteps):
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action_probs = policy_network(state_tensor)
    action = torch.multinomial(action_probs, num_samples=1).item()

    next_state, reward, done, _, _ = env.step(action)
    state = next_state
    trajectory.append(state)
    episode_reward += reward

    if done:
        break
with open(trajectory_file_path, 'w') as file:
    for coord in trajectory:
        file.write(f"{coord[0]}, {coord[1]}\n")
print("轨迹保存成功")






