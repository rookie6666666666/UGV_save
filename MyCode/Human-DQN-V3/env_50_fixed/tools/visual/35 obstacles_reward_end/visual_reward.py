import numpy as np
import matplotlib.pyplot as plt

# 定义文件名列表，包含多个 reward_moving_average.npy 文件名
file_names = ["reward1_20240509213219_reward_HDQN.npy","reward2_20240507172003_reward_HDQN.npy","reward3_20240509164727_reward_HDQN.npy",
"reward4_20240509193858_reward_HDQN.npy"]
# 创建画布和子图
plt.figure(figsize=(10, 6), dpi=300)
# plt.title("Episode Reward")
labels = [
    r'$R_{end}^{human}=1$',
    r'$R_{end}^{human}=2$',
    r'$R_{end}^{human}=3$',
    r'$R_{end}^{human}=4$'
]
# 遍历每个文件名，加载数据并绘制
for file_name, label in zip(file_names, labels):
    # 加载数据
    length_moving_average = np.load(file_name)
    # 绘制数据
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)
    plt.ylim(-20000, 0)
# 添加图例
plt.legend(loc='lower right', bbox_to_anchor=(1, 0))
plt.xlabel("episodes")
plt.ylabel("rewards")
plt.grid(False)
plt.show()
