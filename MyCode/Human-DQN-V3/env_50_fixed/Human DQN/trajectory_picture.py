import gym
import numpy as np
import matplotlib.pyplot as plt
import torch
from qnetwork import QNetwork  # 导入你的 QNetwork 类
from env_50_fixed import GridWorldEnv  # 导入自定义环境类
gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境
# Create the environment
env = gym.make('GridWorld-v0', render_mode=None)
loaded_trajectory = np.loadtxt('trajectory/trajectory_ob30_HDQN.txt', delimiter=', ')
# Visualize loaded trajectory
plt.figure(figsize=(8, 8))
plt.title("Loaded Trajectory")
plt.plot(loaded_trajectory[:, 0] + 0.5, loaded_trajectory[:, 1] + 0.5, marker='o', markersize=3)
plt.xlim(0, env.size)
plt.ylim(0, env.size)
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(False)
plt.gca().invert_yaxis()

# Plot obstacles
obstacles = env.get_obstacles()  # 获取障碍物坐标
for obstacle in obstacles:
    plt.plot(obstacle[0] + 0.5, obstacle[1] + 0.5, 's', color='black', markersize=10)

plt.show()
