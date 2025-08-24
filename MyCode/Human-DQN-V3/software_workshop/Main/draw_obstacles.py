import PySimpleGUI as sg
import json
import os

cell_size = 16

class GridApp:
    def __init__(self, size_x, size_y, obstacles=[], desc=None, id=None, method=None):
        self.size_x = size_x
        self.size_y = size_y
        self.obstacles = obstacles
        self.desc = desc
        self.id = id
        self.method = method
        self.grid = [[0] * size_x for _ in range(size_y)]  # 0表示空，1表示障碍物

        self.start_point = None
        self.end_point = None

        layout = [
            [sg.Graph(canvas_size=(size_x*cell_size, size_y*cell_size),
                      graph_bottom_left=(0, 0),
                      graph_top_right=(size_x*cell_size, size_y*cell_size),
                      key='-GRAPH-', enable_events=True, drag_submits=True)],
            [sg.Button("打印障碍物坐标"), sg.Button("保存车间布局信息"), sg.Button("增加障碍物"), sg.Button("清除障碍物"), sg.Button("退出")]
        ]

        self.window = sg.Window(f"Grid of Size {size_x}x{size_y}", layout, finalize=True)
        self.window.set_icon('icon2.ico')
        self.graph = self.window['-GRAPH-']

        self.initialize_obstacles(obstacles)  # 初始化障碍物坐标
        self.draw_grid()

    def initialize_obstacles(self, obstacles):
        for obstacle in obstacles:
            j, i = obstacle  # Note: the order of (j, i) to match (x, y)
            if 0 <= i < self.size_y and 0 <= j < self.size_x:
                self.grid[i][j] = 1

    def draw_grid(self):
        self.graph.erase()
        for i in range(self.size_y):
            for j in range(self.size_x):
                x1, y1 = j * cell_size, (self.size_y - i - 1) * cell_size  # Adjust y-coordinate
                x2, y2 = x1 + cell_size, y1 + cell_size
                color = "white" if self.grid[i][j] == 0 else "black"
                if self.start_point == (j, i):
                    color = "blue"
                elif self.end_point == (j, i):
                    color = "red"
                self.graph.draw_rectangle((x1, y1), (x2, y2), fill_color=color, line_color="gray")

    def print_obstacles(self):
        obstacles = [(j, i) for i in range(self.size_y) for j in range(self.size_x) if self.grid[i][j] == 1]
        sg.popup("障碍物坐标：", obstacles, icon='icon2.ico')

    def save(self):
        flag = self.method
        obstacles = [(j, i) for i in range(self.size_y) for j in range(self.size_x) if self.grid[i][j] == 1]
        obstacles_str = ";".join(f"({i},{j})" for i, j in obstacles)
        map_data = {
            "id": self.id,
            "desc": self.desc,
            "x": self.size_x,
            "y": self.size_y,
            "obstacles": obstacles_str,
        }

        file_path = "mapInfo.json"
        if os.path.exists(file_path):
            with open(file_path, "r", encoding='utf-8') as file:
                data = json.load(file)
        else:
            data = []

        if flag == 0:  # 新增车间布局
            # 检查是否存在相同 id 的车间布局
            ids = [map_entry['id'] for map_entry in data]
            if self.id in ids:
                sg.popup("车间布局 id 重复，请选择其他 id。")
                return
            else:
                data.append(map_data)

        if flag == 1:  # 更新车间布局
            # 查找要更新的车间布局
            for map_entry in data:
                if map_entry['id'] == self.id:
                    # 更新障碍物信息
                    map_entry['obstacles'] = obstacles_str
                    break

        # 添加新车间布局或更新车间布局后写入文件
        try:
            with open(file_path, "w", encoding='utf-8') as file:
                json.dump(data, file, indent=4, ensure_ascii=False)
            file_path = "mapInfo_backup.json"
            with open(file_path, "w", encoding='utf-8') as file:
                json.dump(data, file, indent=4, ensure_ascii=False)
            sg.popup("数据已成功写入 JSON 文件。")
        except Exception as e:
            sg.popup(f"写入 JSON 文件时发生错误: {e}")

    def add_obstacle(self):
        if self.start_point and self.end_point:
            start_col, start_row = self.start_point
            end_col, end_row = self.end_point
            min_col, max_col = sorted((start_col, end_col))
            min_row, max_row = sorted((start_row, end_row))

            for i in range(min_row, max_row + 1):
                for j in range(min_col, max_col + 1):
                    if 0 <= i < self.size_y and 0 <= j < self.size_x:
                        self.grid[i][j] = 1

            self.start_point = None
            self.end_point = None
            self.draw_grid()

    def clear_obstacle(self):
        if self.start_point and self.end_point:
            start_col, start_row = self.start_point
            end_col, end_row = self.end_point
            min_col, max_col = sorted((start_col, end_col))
            min_row, max_row = sorted((start_row, end_row))

            for i in range(min_row, max_row + 1):
                for j in range(min_col, max_col + 1):
                    if 0 <= i < self.size_y and 0 <= j < self.size_x:
                        self.grid[i][j] = 0

            self.start_point = None
            self.end_point = None
            self.draw_grid()

    def convert_click_to_cell(self, click):
        x, y = click
        col = x // cell_size
        row = self.size_y - 1 - y // cell_size
        return col, row

    def run(self):
        while True:
            event, values = self.window.read()
            if event == sg.WIN_CLOSED or event == "退出":
                break
            elif event == "打印障碍物坐标":
                self.print_obstacles()
            elif event == "保存车间布局信息":
                self.save()
                break
            elif event == "增加障碍物":
                self.add_obstacle()
            elif event == "清除障碍物":
                self.clear_obstacle()
            elif event.startswith('-GRAPH-') and values['-GRAPH-']:
                click = values['-GRAPH-']
                cell = self.convert_click_to_cell(click)
                if event.endswith('UP'):
                    # print(f"Graph released at: {click}, cell: {cell}")
                    if not self.start_point:
                        self.start_point = cell
                        # print(f"Start point set to: {self.start_point}")
                    else:
                        self.end_point = cell
                        # print(f"End point set to: {self.end_point}")
                    self.draw_grid()  # Update the grid to show start and end points

        self.window.close()

def addMaps(width, height):
    obstacles = [(10, 6), (10, 19), (10, 20), (10, 21), (10, 22), (10, 23), (10, 24), (10, 25), (10, 26), (10, 27), (10, 28), (14, 36), (14, 37)]

    app = GridApp(width, height, obstacles)
    app.run()

if __name__ == "__main__":
    addMaps(50, 30)  # 传入宽度和高度
