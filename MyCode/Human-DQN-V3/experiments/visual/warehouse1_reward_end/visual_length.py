import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["reward1_20240509213219_length_HDQN.npy","reward2_20240507172003_length_HDQN.npy","reward3_20240509164727_length_HDQN.npy",
"reward4_20240509193858_length_HDQN.npy"]

# 创建画布和子图
plt.figure(figsize=(10, 6), dpi=200)
# plt.title("Step Length")
labels = [
    r'$R_{max}^{human}=1$',
    r'$R_{max}^{human}=2$',
    r'$R_{max}^{human}=3$',
    r'$R_{max}^{human}=4$'
]
# 遍历每个文件名，加载数据并绘制
for file_name, label in zip(file_names, labels):
    # 加载数据
    length_moving_average = np.load(file_name)
    # 绘制数据
    if "reward1" in file_name:
        length_moving_average += 10
    if "reward3" in file_name:
        length_moving_average += 10
    if "reward4" in file_name:
        length_moving_average += 20
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)
plt.ylim(0, 2500)
# 添加图例
plt.legend(loc='upper right', bbox_to_anchor=(1, 1))
plt.xlabel("episodes", fontsize=16)
plt.ylabel("steps", fontsize=16)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(fontsize=16)
plt.grid(False)
plt.tight_layout()  # This automatically adjusts the layout

plt.show()
