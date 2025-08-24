import matplotlib.pyplot as plt

# 算法名称
algorithms = ['DQN', 'DDQN', 'DuDQN', 'HDQN']

# 环境名称
environments = ['20 obstacles', '25 obstacles', '30 obstacles', '35 obstacles']

# 每个算法在每个环境下的运行时间数据
data = {
    'DQN': [1648, 2997, 4355, 5672],
    'DDQN': [1284, 2144, 3036, 4425],
    'DuDQN': [1216, 2001, 2862, 4052],
    'HDQN': [896, 1204, 1509, 2147]
}

# 设置条形图的宽度
bar_width = 0.2

# 设置颜色
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# 绘制条形图
fig, ax = plt.subplots(dpi=300)
for i, algorithm in enumerate(algorithms):
    x_values = [j + i * bar_width for j in range(len(environments))]
    ax.bar(x_values, data[algorithm], bar_width, label=algorithm, color=colors[i], alpha=0.8, edgecolor='black', linewidth=1)

    # 在条形图上方添加时间标注
    for j, value in enumerate(data[algorithm]):
        ax.text(x_values[j], value + 50, str(value), ha='center', fontsize=7)

# 设置x轴标签和标题
ax.set_xlabel('Number of obstacles')
ax.set_ylabel('Time (s)')
ax.set_title('Optimization time of the algorithms in different environments')

# 设置x轴刻度标签
ax.set_xticks([j + bar_width * 1.5 for j in range(len(environments))])
ax.set_xticklabels(environments)

# 添加图例
ax.legend()

# 显示图形
plt.show()
