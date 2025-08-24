import random
import math


def generate_obstacles(num_obstacles, grid_size, min_area=20, max_area=40):
    obstacles = []
    all_obstacle_coordinates = []

    for _ in range(num_obstacles):
        shape_type = random.choice(['rectangle', 'triangle', 'hexagon'])

        if shape_type == 'rectangle':
            width, height, x, y = 0, 0, 0, 0
            while True:
                area = random.randint(min_area, max_area)
                width = random.randint(3, int(area ** 0.5))
                height = area // width
                x = random.randint(0, grid_size - width)
                y = random.randint(0, grid_size - height)
                overlap = False
                for obstacle in obstacles:
                    if (x < obstacle[0] + obstacle[2] and x + width > obstacle[0] and
                            y < obstacle[1] + obstacle[3] and y + height > obstacle[1]):
                        overlap = True
                        break
                if not overlap:
                    break
            obstacle = [x, y, width, height]

        elif shape_type == 'triangle':
            base, height, x, y = 0, 0, 0, 0
            while True:
                area = random.randint(min_area, max_area)
                base = random.randint(3, int(area ** 0.5))
                height = area // (2 * base)
                x = random.randint(0, grid_size - base)
                y = random.randint(0, grid_size - height)
                overlap = False
                for obstacle in obstacles:
                    if (x < obstacle[0] + obstacle[2] and x + base > obstacle[0] and
                            y < obstacle[1] + obstacle[3] and y + height > obstacle[1]):
                        overlap = True
                        break
                if not overlap:
                    break
            obstacle = [x, y, base, height]

        elif shape_type == 'hexagon':
            radius = random.randint(2, int(math.sqrt(max_area / (3 * math.sqrt(3) / 2))))  # 六边形外接圆半径
            x = random.randint(radius, grid_size - radius)
            y = random.randint(radius, grid_size - radius)
            overlap = False
            for obstacle in obstacles:
                if math.sqrt((x - obstacle[0]) ** 2 + (y - obstacle[1]) ** 2) < (
                        radius + max(obstacle[2], obstacle[3])) / 2:
                    overlap = True
                    break
            if not overlap:
                # 生成六边形顶点坐标
                hexagon_points = []
                for angle in range(0, 360, 60):
                    point_x = x + int(radius * math.cos(math.radians(angle)))
                    point_y = y + int(radius * math.sin(math.radians(angle)))
                    hexagon_points.append([point_x, point_y])

                # 找到六边形的外接矩形
                min_x = min(point[0] for point in hexagon_points)
                max_x = max(point[0] for point in hexagon_points)
                min_y = min(point[1] for point in hexagon_points)
                max_y = max(point[1] for point in hexagon_points)

                obstacle = [min_x, min_y, max_x - min_x, max_y - min_y]

        obstacles.append(obstacle)

        # 计算障碍物所占格子坐标
        obstacle_coordinates = []
        for i in range(obstacle[0], obstacle[0] + obstacle[2]):
            for j in range(obstacle[1], obstacle[1] + obstacle[3]):
                obstacle_coordinates.append([i, j])
        all_obstacle_coordinates.extend(obstacle_coordinates)

    print("All obstacle coordinates:")
    print(all_obstacle_coordinates)

    return obstacles


# 用法示例：
grid_size = 50
num_obstacles = 10
obstacles = generate_obstacles(num_obstacles, grid_size)
