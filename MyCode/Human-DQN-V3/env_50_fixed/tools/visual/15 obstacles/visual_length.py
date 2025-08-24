import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["ob15_20240504100935_length_DQN.npy", "ob15_20240504111916_length_DuDQN.npy"
              ,"ob15_20240504171917_length_DDQN.npy","ob15_20240504100824_length_HDQN.npy"]

# 创建画布和子图
plt.figure(figsize=(10, 6))
plt.title("Step Length")

for file_name in file_names:
    # 加载数据
    length_moving_average = np.load(file_name)
    # 获取文件名的最后两个单词
    label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    # 绘制数据
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)

# 添加图例
plt.legend()
plt.xlabel("Episodes")
plt.ylabel("Step Length")
plt.grid(True)
plt.show()
