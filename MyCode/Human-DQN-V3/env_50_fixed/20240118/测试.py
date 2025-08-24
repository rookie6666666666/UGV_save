import numpy as np

path_length = 10  # 假设路径长度为10步
reward_start = 0.1  # 奖励起始值，避免零作为指数底数
reward_end = 2  # 奖励结束值
base_reward = 0  # 基础奖励为0

# 计算奖励范围内的指数增长幅度
a = (reward_end / reward_start) ** (1 / (path_length - 1))

rewards = []
for i in range(path_length):
    # 计算每一步的奖励
    step_reward = reward_start * (a ** i)

    # 计算总奖励
    total_reward = base_reward + step_reward
    rewards.append(total_reward)

print(rewards)




