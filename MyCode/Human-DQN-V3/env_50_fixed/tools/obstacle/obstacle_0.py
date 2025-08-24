
# 随机生成障碍物点坐标
import random
def generate_obstacles(size, percent):
    obstacles = []
    occupy = [[0,0],[size-1,size-1]]
    num_obstacles = int(percent * size * size)
    while len(obstacles) < num_obstacles:
        obstacle_x = random.randint(0, size - 1)
        obstacle_y = random.randint(0, size - 1)
        obstacle_location = [obstacle_x, obstacle_y]
        if obstacle_location not in obstacles and obstacle_location not in occupy:
            obstacles.append(obstacle_location)
    return obstacles

size = 50  # 网格大小
percent = 0.1  # 障碍物占总格子数的百分比

obstacles = generate_obstacles(size, percent)

# 输出障碍物的位置
print(obstacles)
print(len(obstacles))






