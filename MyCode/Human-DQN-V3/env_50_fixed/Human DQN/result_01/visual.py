import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["rate1.3_20240516222418_length_HDQN.npy"]

# 创建画布和子图
plt.figure(figsize=(10, 6))
plt.title("Multiple Reward Moving Averages")

# 遍历每个文件名，加载数据并绘制
for file_name in file_names:
    # 加载数据
    reward_moving_average = np.load(file_name)
    # 绘制数据
    plt.plot(range(len(reward_moving_average)), reward_moving_average, label=file_name)

# 添加图例
plt.legend()
plt.xlabel("Episodes")
plt.ylabel("Moving Average Reward")
plt.grid(True)
plt.show()
