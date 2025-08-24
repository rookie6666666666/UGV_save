import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["step_warehouse2_DuelingDQN_0711110641.npy","step_warehouse2_DuelingDQN_0712163539.npy","step_warehouse2_DuelingDQN_0711223844.npy"
              ,"step_warehouse2_DDQN_0712233822.npy"]


# 创建画布和子图
plt.figure(figsize=(10, 6),dpi=200)
# plt.title("Step Length")
labels =["DQN","DDQN","Dueling DQN","HDQN"]

for file_name, label in zip(file_names, labels):
    # 加载数据
    length_moving_average = np.load(file_name)
    # 获取文件名的最后两个单词
    # label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    # 绘制数据
    # 根据算法名称裁剪数据
    if 'DDQN' in file_name:
        # 截掉纵坐标超过1500的部分
        length_moving_average = np.minimum(length_moving_average, 1500)
    elif 'DQN' in file_name:
        # 截掉横坐标超过2000的部分
        length_moving_average = length_moving_average[:2000]
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)
plt.ylim(0, 3000)
# 添加图例
plt.legend()
plt.xlabel("episodes", fontsize=16)
plt.ylabel("steps", fontsize=16)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(fontsize=16)

plt.grid(False)
plt.tight_layout()  # This automatically adjusts the layout
# plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
plt.show()
