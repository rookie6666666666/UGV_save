import matplotlib.pyplot as plt
import gym
import numpy as np
import torch
from dueling_dqn_network import DuelingDQN  # 导入你的 QNetwork 类
from env_50_fixed import GridWorldEnv  # 导入自定义环境类
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)

# Initialize the QNetwork
state_size = 2  # Update with your state size
action_size = 5  # Update with your action size
seed = 0  # Update with your seed
dnetwork = DuelingDQN(state_size, action_size)
# dnetwork.load_state_dict(torch.load('model_01\ob30_20240506204036.pth'))
dnetwork.load_state_dict(torch.load('model_01\model_20240701115700.pth'))
dnetwork.eval()

# Test the trained model
num_episodes = 1  # Number of episodes for testing
max_timesteps = 300  # Maximum timesteps per episode

state, _ = env.reset()
total_reward = 0
trajectory = [state]  # Initialize trajectory list with initial state

for t in range(max_timesteps):
    state_tensor = torch.from_numpy(state).float().unsqueeze(0)
    with torch.no_grad():
        action_values = dnetwork(state_tensor)

    # 以0.1的概率随机选择动作
    # if np.random.rand() < 0.08:
    #     action = np.random.randint(action_size)
    # else:
    #     action = np.argmax(action_values.cpu().data.numpy())
    action = np.argmax(action_values.cpu().data.numpy())
    next_state, reward, done, _, _ = env.step(action)
    state = next_state
    total_reward += reward
    trajectory.append(state)

    if done:
        break


# Visualize trajectory
trajectory = np.array(trajectory)
obstacles = env.get_obstacles()  # 获取障碍物坐标
plt.figure(figsize=(8, 8))  # 设置图形的长宽比例为 1:1
plt.title(f"Trajectory")
plt.plot(trajectory[:, 0] + 0.5, trajectory[:, 1] + 0.5, marker='o', markersize=3)  # 加上0.5以将轨迹移到格子中心
plt.xlim(0, env.size)
plt.ylim(0, env.size)  # 扩展 Y 轴范围
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(False)
plt.gca().invert_yaxis()  # Invert y-axis to match grid coordinate system

# 绘制障碍物
for obstacle in obstacles:
    plt.plot(obstacle[0] + 0.5, obstacle[1] + 0.5, 's', color='black', markersize=10)  # 将障碍物移到格子中心

plt.show()


print(f"Reward: {total_reward}")
# Specify the file path
trajectory_file = '../DDQN/trajectory/trajectory_ob30_DDQN.txt'

# Save trajectory coordinates to the file
with open(trajectory_file, 'w') as file:
    for coord in trajectory:
        file.write(f"{coord[0]}, {coord[1]}\n")

print(f"Trajectory coordinates saved to {trajectory_file}")