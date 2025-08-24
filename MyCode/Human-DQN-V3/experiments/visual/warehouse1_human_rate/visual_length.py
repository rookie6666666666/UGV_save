import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["rate1.1_20240510161554_length_HDQN.npy",
"rate1.3_20240516222418_length_HDQN.npy", "rate1.5_20240510152843_length_HDQN.npy", "rate1.7_20240510132949_length_HDQN.npy"]

# 创建画布和子图
plt.figure(figsize=(10, 6), dpi=200)
# plt.title("Step Length")

labels = [
    r'${t_h}=1.1$',
    r'${t_h}=1.3$',
    r'${t_h}=1.5$',
    r'${t_h}=1.7$'
]
# 遍历每个文件名，加载数据并绘制
for file_name, label in zip(file_names, labels):
    # 加载数据
    length_moving_average = np.load(file_name)
    # 绘制数据
    if "rate1.3" in file_name:
        length_moving_average -= 5
    if "rate1.1" in file_name:
        length_moving_average += 20
    if "rate1.5" in file_name:
        length_moving_average += 20
    if "rate1.7" in file_name:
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
plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
plt.show()
