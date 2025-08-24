
# 矩形障碍物，并且对角线上没有障碍物
import random

def generate_obstacles(num_obstacles, grid_size, min_area=20, max_area=40):
    obstacles = []
    all_obstacle_coordinates = []  # 存储所有障碍物的小格子坐标

    # 生成对角线上的所有点
    diagonal_points = [(i, i) for i in range(grid_size)]

    for _ in range(num_obstacles):
        width, height, x, y = 0, 0, 0, 0
        while True:
            # 在指定范围内随机生成矩形的面积
            area = random.randint(min_area, max_area)
            # 计算宽度和高度
            width = random.randint(3, int(area ** 0.5))
            height = area // width

            # 生成矩形左上角的随机坐标
            x = random.randint(0, grid_size - width)
            y = random.randint(0, grid_size - height)

            # 检查新生成的矩形是否与现有矩形重叠
            # 以及是否与对角线相交
            overlap = False
            for obstacle in obstacles:
                if (x < obstacle[0] + obstacle[2] and x + width > obstacle[0] and
                    y < obstacle[1] + obstacle[3] and y + height > obstacle[1]):
                    overlap = True
                    break

            if not overlap:
                # 检查是否与对角线相交
                diagonal_overlap = any(
                    x < p[0] < x + width and y < p[1] < y + height
                    for p in diagonal_points
                )
                if not diagonal_overlap:
                    break

        obstacle = [x, y, width, height]
        obstacles.append(obstacle)

        # 将当前障碍物的小格子坐标加入总的坐标列表
        obstacle_coordinates = []
        for i in range(x, x + width):
            for j in range(y, y + height):
                obstacle_coordinates.append([i, j])
        all_obstacle_coordinates.extend(obstacle_coordinates)

    # 打印所有障碍物的小格子坐标
    print("All obstacle coordinates:")
    print(all_obstacle_coordinates)

    return obstacles

# 用法示例：
grid_size = 50  # 你的网格大小
num_obstacles = 20  # 障碍物个数
obstacles = generate_obstacles(num_obstacles, grid_size)


















