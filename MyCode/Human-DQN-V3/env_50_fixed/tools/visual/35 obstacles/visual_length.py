import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["ob35_20240507235936_length_DQN.npy","ob35_20240507175800_length_DDQN.npy"
    ,"ob35_20240507234840_length_DuQN.npy",
              "ob35_20240507172003_length_HDQN.npy"]

# 创建画布和子图
plt.figure(figsize=(10, 6), dpi=300)
# plt.title("Step Length")

# 遍历每个文件名，加载数据并绘制
for file_name in file_names:
    # 加载数据
    length_moving_average = np.load(file_name)
    label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    # 绘制数据
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)
plt.ylim(0, 4000)
# 添加图例
plt.legend(loc='upper right', bbox_to_anchor=(1, 1))
plt.xlabel("episodes")
plt.ylabel("steps")
plt.grid(False)
plt.show()
