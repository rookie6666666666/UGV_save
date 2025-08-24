import numpy as np


def test01():
    path_length = 15  # 假设路径长度为10步
    reward_start = 0.1  # 奖励起始值，避免零作为指数底数
    reward_end = 1  # 奖励结束值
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


from collections import deque
import itertools
step_reward_history_length=100
diff_history_length=100
def test02(step_reward_history):
    # 初始化记录差值的队列
    diff_history = deque(maxlen=diff_history_length)

    if len(step_reward_history) >= step_reward_history_length:
        # 将deque转换为列表来使用切片
        reward_list = list(step_reward_history)
        # 计算前100个元素的平均值
        avg_first_100 = sum(reward_list[:100]) / 100
        # 计算前10个元素的平均值
        avg_first_10 = sum(reward_list[:10]) / 10
        # 计算差值
        diff = avg_first_100 - avg_first_10

        # 将差值`diff`添加到diff_history队列中
        diff_history.append(diff)
        if len(diff_history) >=diff_history_length and diff == max(diff_history):
            is_max = True
        else:
            is_max = False
        print(f"The difference is: {diff}")
        # 可以选择打印diff_history队列来查看差值的历史记录
        print(diff_history)
        return is_max


def stop(reward_episode, max_reward, h):
    if h < 1:
        raise ValueError("h必须大于为1。")

    if max_reward > 0:
        return reward_episode > max_reward / h
    else:
        return reward_episode > max_reward * h

def test03():
    test_deque = deque(maxlen=4)
    test_deque.append(1)
    test_deque.append(2)
    test_deque.append(3)
    test_deque.append(4)
    test_deque.pop()
    # test_deque.appendleft(1)
    # test_deque.appendleft(2)
    # test_deque.appendleft(3)
    # test_deque.appendleft(4)
    # test_deque.pop()

    reward_list = list(test_deque)
    avg_first_10 = sum(reward_list[:2]) / 2
    print(test_deque)
    print(avg_first_10)
    BATCH_SIZE = 64
    BATCH_SIZE_HUMAN = BATCH_SIZE // 2
    print(BATCH_SIZE_HUMAN)


def test04():
    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.997

    epsilon = epsilon_start  # 初始探索率为 epsilon_start

    for i in range(2000):  # 使用 range() 函数来进行循环次数的迭代
        epsilon_start = max(epsilon_end, epsilon_decay * epsilon_start)
        print(epsilon_start)

def test05():
    for i in range(2000):  # 使用 range() 函数来进行循环次数的迭代
        if i%100==0:
            print(i)
            print("------------")
        print(0.998**i)
test04()
