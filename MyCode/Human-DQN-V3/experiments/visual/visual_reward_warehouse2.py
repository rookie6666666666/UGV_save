import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["ob30_20240506174619_reward_DDQN.npy","reward_warehouse4_DQN_0710224829.npy"
              ,"reward_warehouse4_DuelingDQN_0711143739.npy","ob20_20240502215749_reward_HDQN.npy"]
# 创建画布和子图
plt.figure(figsize=(10, 6),dpi=200)
# plt.title("Episode Reward")

labels =["DQN","DDQN","Dueling DQN","HDQN"]

for file_name, label in zip(file_names, labels):
    # 加载数据
    reward_moving_average = np.load(file_name, allow_pickle=True)
    # label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    plt.plot(range(len(reward_moving_average)), reward_moving_average, label=label)
plt.ylim(-15000,0)
# 添加图例
plt.legend()
plt.xlabel("episodes", fontsize=16)
plt.ylabel("rewards", fontsize=16)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(fontsize=16)
plt.grid(False)
plt.tight_layout()  # This automatically adjusts the layout
# plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
plt.show()
