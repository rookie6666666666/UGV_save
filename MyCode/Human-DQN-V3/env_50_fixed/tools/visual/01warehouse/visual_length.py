import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["result_20240630001227_length_DQN.npy", "result_20240701173030_length_DQN.npy"
              ,"result_20240701224533_length_DDQN.npy","result_20240701231407_length_DuDQN.npy",
"result_20240701231443_length_HDQN.npy","result_20240701233338_length_DQN.npy"
              ]

# 创建画布和子图
plt.figure(figsize=(10, 6))
plt.title("Step Length")

for file_name in file_names:
    # 加载数据
    length_moving_average = np.load(file_name)
    # 获取文件名的最后两个单词
    label = ' '.join(file_name.split('_')[-1:]).replace('.npy', '')
    # 绘制数据
    # 根据算法名称裁剪数据
    if 'DDQN' in file_name:
        # 截掉纵坐标超过1500的部分
        length_moving_average = np.minimum(length_moving_average, 1500)
    elif 'DQN' in file_name:
        # 截掉横坐标超过2000的部分
        length_moving_average = length_moving_average[:2000]
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)

# 添加图例
plt.legend()
plt.xlabel("Episodes")
plt.ylabel("Step Length")
plt.grid(True)
plt.show()
