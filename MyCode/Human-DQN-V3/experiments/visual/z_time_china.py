import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 防止负号显示问题
# 算法名称
algorithms = ['DQN', 'DDQN', 'DuDQN', 'HDQN']

# 环境名称
environments = ['仓储布局 3', '仓储布局 2', '仓储布局 1', '仓储布局 4']

# 每个算法在每个环境下的运行时间数据
data = {
    'DQN': [2848, 4197, 6055, 7172],
    'DDQN': [2384, 3244, 4636, 5525],
    'DuDQN': [2316, 3101, 4462, 5152],
    'HDQN': [1696, 2004, 3009, 3247]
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
ax.set_xlabel('仓储环境')
ax.set_ylabel('时间 (s)')

# 设置x轴刻度标签
ax.set_xticks([j + bar_width * 1.5 for j in range(len(environments))])
ax.set_xticklabels(environments)

# 添加图例
ax.legend()

# 显示图形
plt.show()
