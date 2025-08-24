import gymnasium as gym
import numpy as np
import torch
from agent import DQNAgent
from envs.warehouse01_35 import GridWorldEnv  # 导入自定义环境类
from network import Network
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', max_episode_steps=5000, render_mode="human")

# Initialize the QNetwork
state_size = 2  # Update with your state size
action_size = 5  # Update with your action size
seed = 0  # Update with your seed
v_min = 0.0
v_max = 200.0
atom_size = 51
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

support = torch.linspace(v_min, v_max, atom_size).to(device)

qnetwork = Network(state_size, action_size, atom_size, support)
qnetwork.load_state_dict(torch.load('random30_model/random30_RDQN_0707032619.pth'))
qnetwork.eval()

# Test the trained model
num_episodes = 10  # Number of episodes for testing
max_timesteps = 200  # Maximum timesteps per episode

for episode in range(num_episodes):
    state, _ = env.reset()
    total_reward = 0

    for t in range(max_timesteps):
        state_tensor = torch.from_numpy(state).float().unsqueeze(0)
        with torch.no_grad():
            action_values = qnetwork(state_tensor)
        action = np.argmax(action_values.cpu().data.numpy())
        next_state, reward, done, _, _ = env.step(action)
        state = next_state
        total_reward += reward

        if done:
            break

    print(f"Episode {episode + 1}, Reward: {total_reward}")




