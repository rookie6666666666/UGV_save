import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["ob15_20240504100935_reward_DQN.npy", "ob15_20240504111916_reward_DuDQN.npy"
              ,"ob15_20240504171917_reward_DDQN.npy","ob15_20240504100824_reward_HDQN.npy"]
# 创建画布和子图
plt.figure(figsize=(10, 6))
plt.title("Episode Reward")

# 遍历每个文件名，加载数据并绘制
for file_name in file_names:
    # 加载数据
    reward_moving_average = np.load(file_name)
    label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    plt.plot(range(len(reward_moving_average)), reward_moving_average, label=label)
# 添加图例
plt.legend()
plt.xlabel("Episodes")
plt.ylabel("Episode Reward")
plt.grid(True)
plt.show()
