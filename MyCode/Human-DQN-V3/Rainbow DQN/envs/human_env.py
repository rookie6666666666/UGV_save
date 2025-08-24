import gymnasium as gym
import keyboard
from envs.random30_50 import GridWorldEnv  # 导入自定义环境类

gym.register('GridWorld-v0', entry_point=GridWorldEnv)  # 注册自定义环境

# Create the environment
env = gym.make('GridWorld-v0', render_mode="human")

obs = env.reset()

while True:
    key_event = keyboard.read_event()
    key_name = key_event.name
    key_event_type = key_event.event_type

    if key_name == 'd' and key_event_type == 'down':
        action = 0  # Right
    elif key_name == 'x' and key_event_type == 'down':
        action = 1  # Down
    elif key_name == 'a' and key_event_type == 'down':
        action = 2  # Left
    elif key_name == 'w' and key_event_type == 'down':
        action = 3  # Up
    elif key_name == 's' and key_event_type == 'down':
        action = 4  # stay
    else:
        continue

    obs, reward, done, _, info = env.step(action)
    print(f"Observation: {obs}, Reward: {reward}, Done: {done}")

    if done:
        break

# 关闭环境
env.close()






