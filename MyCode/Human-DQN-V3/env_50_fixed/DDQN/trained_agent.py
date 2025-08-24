import gym
import numpy as np
import torch
from ddqn_network import DQN  # 导入你的 QNetwork 类
from env_50_fixed import GridWorldEnv  # 导入自定义环境类
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', render_mode="human")

# Initialize the QNetwork
state_size = 2  # Update with your state size
action_size = 5  # Update with your action size
seed = 0  # Update with your seed
dnetwork = DQN(state_size, action_size)
dnetwork.load_state_dict(torch.load('model_01\model_20240512092012.pth'))
dnetwork.eval()

# Test the trained model
num_episodes = 10  # Number of episodes for testing
max_timesteps = 200  # Maximum timesteps per episode
epsilon = 0.03
for episode in range(num_episodes):
    state, _ = env.reset()
    total_reward = 0

    for t in range(max_timesteps):
        state_tensor = torch.from_numpy(state).float().unsqueeze(0)
        with torch.no_grad():
            action_values = dnetwork(state_tensor)
        # if np.random.rand() < epsilon:
        #     action = np.random.randint(action_size)  # 随机选择动作
        # else:
        #     action = np.argmax(action_values.cpu().data.numpy())
        action = np.argmax(action_values.cpu().data.numpy())
        next_state, reward, done, _, _ = env.step(action)
        state = next_state
        total_reward += reward

        if done:
            break

    print(f"Episode {episode + 1}, Reward: {total_reward}")




