import tkinter as tk
import tkinter.messagebox as messagebox


class GridWorldGUI:
    def __init__(self, state):
        self.state = state
        self.start = None
        self.end = None
        self.path = []
        self.window_size = 825
        grid_width = len(self.state[0])
        grid_height = len(self.state)

        # 修改单元格大小的计算方法
        self.cell_size = min(self.window_size / grid_width, self.window_size / grid_height)
        self.window_width = self.cell_size * grid_width
        self.window_height = self.cell_size * grid_height

        for y in range(len(self.state)):
            for x in range(len(self.state[0])):
                if self.state[y][x] == 2:  # 假设值为2表示蓝色点
                    self.start = (x, y)
                    self.path.append(self.start)
                    break

        self.root = tk.Tk()
        self.root.title("人介入指导界面")
        self.root.iconbitmap('icon2.ico')

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = min(screen_width, screen_height)
        window_height = window_width
        x_position = (screen_width - window_width) // 2
        y_position = (screen_height - window_height) // 2
        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")

        self.confirm_button = tk.Button(self.root, text="确认路径", command=self.confirm_path, font=("微软雅黑", 8), padx=10,
                                        pady=8)
        self.confirm_button.pack()
        self.label = tk.Label(self.root, text="Grid World State")

        self.canvas = tk.Canvas(self.root, width=self.window_width, height=self.window_height, highlightthickness=1,
                                highlightbackground="black")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_press)
        self.is_mouse_pressed = False
        self.path_human = []
        self.prev_pos = None  # 添加前一个记录的坐标点

        self.draw_grid()  # 初始化状态显示

        self.root.mainloop()

    def draw_grid(self):
        for y in range(len(self.state)):
            for x in range(len(self.state[0])):
                color = self.get_color(self.state[y][x])
                self.canvas.create_rectangle(x * self.cell_size, y * self.cell_size, (x + 1) * self.cell_size,
                                             (y + 1) * self.cell_size,
                                             fill=color)

    def get_color(self, value):
        if value == 0:
            return "white"
        elif value == 1:
            return "black"
        elif value == 2:
            return "blue"
        elif value == 3:
            return "red"

    def on_mouse_press(self, event):
        self.is_mouse_pressed = True
        current_cell = self.get_cell(event)

        if current_cell == self.start:
            self.prev_pos = current_cell
            self.path.append(self.prev_pos)
        else:
            if current_cell[0] == self.start[0] or current_cell[1] == self.start[1]:
                self.add_intermediate_points(current_cell)

    def confirm_path(self):
        self.clear_route()
        self.path_human = self.path
        self.path = []
        self.root.destroy()

    def clear_route(self):
        for x, y in self.path:
            self.canvas.create_rectangle(x * self.cell_size, y * self.cell_size,
                                         (x + 1) * self.cell_size, (y + 1) * self.cell_size,
                                         fill="white")

    def get_cell(self, event):
        x = int(event.x / self.cell_size)
        y = int(event.y / self.cell_size)
        return x, y

    def add_intermediate_points(self, current):
        x0, y0 = self.start
        x1, y1 = current

        diff_x = x1 - x0
        diff_y = y1 - y0

        if (diff_x == 0 and diff_y != 0) or (diff_x != 0 and diff_y == 0):
            max_diff = max(abs(diff_x), abs(diff_y))

            for i in range(1, max_diff + 1):
                new_x = x0 + (diff_x // max_diff) * i
                new_y = y0 + (diff_y // max_diff) * i

                new_point = (new_x, new_y)

                if new_point not in self.path:
                    self.path.append(new_point)
                    self.draw_route()
        self.start = x1, y1

    def draw_route(self):
        for x, y in self.path:
            color = self.get_color(self.state[y][x])
            self.canvas.create_rectangle(x * self.cell_size, y * self.cell_size,
                                         (x + 1) * self.cell_size, (y + 1) * self.cell_size,
                                         fill="green" if color != "black" else "black")
