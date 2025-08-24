# 模拟仓储
def generate_spaced_obstacles(num_obstacles, grid_size):
    obstacles = []
    all_obstacle_coordinates = []  # 存储所有障碍物的小格子坐标

    obstacle_width = 9
    obstacle_height = 8
    obstacle_spacing = 6
    obstacle_edge_distance = 8
    shift_amount = 5  # 平移的格子数

    # 计算有序排列的障碍物的数量，确保它们能够在网格中完整放置
    rows = (grid_size - 2 * obstacle_edge_distance) // (obstacle_height + obstacle_spacing)
    cols = (grid_size - 2 * obstacle_edge_distance) // (obstacle_width + obstacle_spacing)

    # 确保障碍物数量不超过计算出的最大数量
    num_obstacles = min(num_obstacles, rows * cols)

    for i in range(rows):
        for j in range(cols):
            y = obstacle_edge_distance + i * (obstacle_height + obstacle_spacing) - shift_amount
            x = obstacle_edge_distance + j * (obstacle_width + obstacle_spacing) - shift_amount

            # 检查障碍物是否超出网格边界
            if x + obstacle_width <= grid_size and y + obstacle_height <= grid_size and x >= 0 and y >= 0:
                obstacle = [x, y, obstacle_width, obstacle_height]  # 障碍物信息 [x, y, width, height]
                obstacles.append(obstacle)

                # 将当前障碍物的小格子坐标加入总的坐标列表
                obstacle_coordinates = []
                for m in range(x, x + obstacle_width):
                    for n in range(y, y + obstacle_height):
                        obstacle_coordinates.append([m, n])
                all_obstacle_coordinates.extend(obstacle_coordinates)

    # 打印所有障碍物的小格子坐标
    print("All obstacle coordinates:")
    print(all_obstacle_coordinates)

    return obstacles

# 用法示例：
grid_size = 50  # 你的网格大小
num_obstacles = 36  # 障碍物个数
obstacles = generate_spaced_obstacles(num_obstacles, grid_size)




















