import json

import PySimpleGUI as sg
cell_size = 16
class DrawStartEnd:
    def __init__(self, size_x, size_y, obstacles=[], flag=None, init_start_pos=None, init_end_pos=None,start=0):
        self.size_x = size_x
        self.size_y = size_y
        self.obstacles = obstacles
        self.init_start_pos = init_start_pos
        self.init_end_pos = init_end_pos
        self.flag = flag  # 1代表起点蓝色，0代表终点红色
        self.grid = [[0] * size_x for _ in range(size_y)]  # 0表示空，1表示障碍物
        self.start_pos = None
        self.end_pos = None
        self.initialize_obstacles(obstacles)
        self.start=start
        self.result = None

        self.draw_obstacles()
        if init_start_pos:
            self.start_pos = init_start_pos
            self.toggle_position(init_start_pos, "blue", initial_draw=True)
        if init_end_pos:
            self.end_pos = init_end_pos
            self.toggle_position(init_end_pos, "red", initial_draw=True)
    def initialize_obstacles(self, obstacles):
        for obstacle in obstacles:
            x, y = obstacle
            if 0 <= y < self.size_y and 0 <= x < self.size_x:
                self.grid[y][x] = 1

    def draw_grid(self):
        self.graph.erase()
        for y in range(self.size_y):
            for x in range(self.size_x):
                x1, y1 = x * cell_size, (self.size_y - y - 1) * cell_size  # 调整 y 坐标
                x2, y2 = x1 + cell_size, y1 + cell_size
                color = "white" if self.grid[y][x] == 0 else "black"
                self.graph.draw_rectangle((x1, y1), (x2, y2), fill_color=color, line_color="gray")

        # 如果起点和终点存在，则绘制它们
        if self.start_pos:
            self.toggle_position(self.start_pos, "blue", initial_draw=True)
        if self.end_pos:
            self.toggle_position(self.end_pos, "red", initial_draw=True)

    def draw_obstacles(self):
        layout = [
            [sg.Graph(canvas_size=(self.size_x * cell_size, self.size_y * cell_size),
                      graph_bottom_left=(0, 0),
                      graph_top_right=(self.size_x * cell_size, self.size_y * cell_size),
                      key='-GRAPH-', enable_events=True, drag_submits=True)],
            [sg.Button("确定")]
        ]
        self.window = sg.Window(f"Grid of Size {self.size_x}x{self.size_y}", layout, finalize=True)
        self.window.set_icon('icon2.ico')
        self.graph = self.window['-GRAPH-']
        self.draw_grid()

    def toggle_position(self, pos, color, initial_draw=False):
        x, y = pos
        if self.grid[y][x] == 0 or initial_draw:  # 检查单元格是否为空或是初始绘制
            if color == "blue":
                if self.start_pos == pos:
                    self.start_pos = None
                if self.start_pos:
                    self.toggle_position(self.start_pos, "white")
                self.start_pos = pos
            elif color == "red":
                if self.end_pos == pos:
                    self.end_pos = None
                if self.end_pos:
                    self.toggle_position(self.end_pos, "white")
                self.end_pos = pos

            x1, y1 = x * cell_size, (self.size_y - y - 1) * cell_size
            x2, y2 = x1 + cell_size, y1 + cell_size
            self.graph.draw_rectangle((x1, y1), (x2, y2), fill_color=color, line_color="gray")
        else:
            self.draw_grid()  # 重绘网格以移除先前的位置

    def draw(self):
        dragging = False
        while True:
            event, values = self.window.read()
            if event == sg.WIN_CLOSED:
                break
            elif event == '-GRAPH-':
                if not dragging:
                    dragging = True
                else:
                    dragging = False
                    x, y = values['-GRAPH-']
                    self.pos =(x // cell_size, (self.size_y - 1) - (y // cell_size))
                    self.result = self.pos
                    if self.grid[self.pos[1]][self.pos[0]] == 1:
                        continue
                    if self.flag == 1:
                        if self.start_pos == self.pos:
                            self.toggle_position(self.pos, "white")
                            self.start_pos = None
                        else:
                            self.toggle_position(self.pos, "blue")
                    elif self.flag == 0:
                        if self.end_pos == self.pos:
                            self.toggle_position(self.pos, "white")
                            self.end_pos = None
                        else:
                            self.toggle_position(self.pos, "red")
            elif event == "确定":
                break
        self.window.close()
        return self.result


# 示例用法
if __name__ == "__main__":
    drawer = DrawStartEnd(20, 20, obstacles=[(1, 2), (3, 4)], flag=1)
    drawer.draw()
