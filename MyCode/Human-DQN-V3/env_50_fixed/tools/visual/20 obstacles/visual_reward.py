import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["ob30_20240508105734_reward_DQN.npy",
              "ob25_20240503195239_reward_DDQN.npy", "ob20_20240502223819_reward_DuDQN.npy","ob20_20240502215749_reward_HDQN.npy"]
# 创建画布和子图
plt.figure(figsize=(10, 6), dpi=300)
# plt.title("Episode Reward")

# 遍历每个文件名，加载数据并绘制
for file_name in file_names:
    # 加载数据
    reward_moving_average = np.load(file_name)
    label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    plt.plot(range(len(reward_moving_average)), reward_moving_average, label=label)
# 添加图例
plt.legend(loc='lower right', bbox_to_anchor=(1, 0))
plt.ylim(-20000, 0)
plt.legend()
plt.xlabel("episodes")
plt.ylabel("rewards")
plt.grid(False)
plt.show()
