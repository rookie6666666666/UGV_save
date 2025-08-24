import tkinter as tk
import tkinter.messagebox as messagebox

class GridWorldGUI:
    def __init__(self, state):
        self.state = state
        self.start = None
        self.end = None

        self.root = tk.Tk()
        self.root.title("Grid World Environment")

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = min(screen_width, screen_height)
        window_height = window_width
        x_position = (screen_width - window_width) // 2
        y_position = (screen_height - window_height) // 2
        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")

        self.confirm_button = tk.Button(self.root, text="确认路径", command=self.confirm_path)
        self.confirm_button.pack()
        self.label = tk.Label(self.root, text="Grid World State")
        self.label.pack()
        self.canvas = tk.Canvas(self.root, width=800, height=800, highlightthickness=1, highlightbackground="black")
        self.canvas.pack()
        self.is_mouse_pressed = False
        self.path = []
        self.path_final = []

        self.prev_pos = None  # 添加前一个记录的坐标点
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_press)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)

        self.draw_grid()  # 初始化状态显示

        self.root.mainloop()

    def draw_grid(self):
        cell_size = 800 / len(self.state)
        for x in range(len(self.state)):
            for y in range(len(self.state[0])):
                color = self.get_color(self.state[x][y])
                self.canvas.create_rectangle(x * cell_size, y * cell_size, (x + 1) * cell_size, (y + 1) * cell_size,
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
        self.prev_pos = self.get_cell(event)
        self.path.append(self.prev_pos)

    def on_mouse_drag(self, event):
        if self.is_mouse_pressed:
            current = self.get_cell(event)
            if current != self.prev_pos and current not in self.path:
                self.add_intermediate_points(current)
                self.prev_pos = current

    def on_mouse_release(self, event):
        self.is_mouse_pressed = False
        self.end = self.get_cell(event)
        if self.start != self.end:
            self.path.append(self.end)
            self.draw_route()

    def confirm_path(self):
        self.clear_route()
        self.path_final = self.path
        self.path = []
        self.root.destroy()


    def clear_route(self):
        for x, y in self.path:
            cell_size = 800 / len(self.state)
            self.canvas.create_rectangle(x * cell_size, y * cell_size,
                                         (x + 1) * cell_size, (y + 1) * cell_size,
                                         fill="white")

    def get_cell(self, event):
        cell_size = 800 / len(self.state)
        x = int(event.x / cell_size)
        y = int(event.y / cell_size)
        return x, y



    def add_intermediate_points(self, current):
        if self.prev_pos is not None:
            x0, y0 = self.prev_pos
            x1, y1 = current

            # Calculate differences in x and y coordinates
            diff_x = x1 - x0
            diff_y = y1 - y0

            # Check if the movement is horizontal or vertical
            if diff_x != 0 and diff_y != 0:
                # If both differences are non-zero, adjust to move only in one direction
                current = (x0, y1) if abs(diff_x) > abs(diff_y) else (x1, y0)

            # Calculate differences after potential adjustment
            diff_x = current[0] - x0
            diff_y = current[1] - y0

            # Ensure the movement is strictly horizontal or vertical
            if diff_x == 0 or diff_y == 0:
                # Calculate the steps needed based on the maximum difference
                max_diff = max(abs(diff_x), abs(diff_y))

                for i in range(1, max_diff + 1):
                    new_x = x0 + (diff_x // max_diff) * i
                    new_y = y0 + (diff_y // max_diff) * i

                    new_point = (new_x, new_y)

                    if new_point not in self.path:
                        self.path.append(new_point)
                        self.draw_route()


    def draw_route(self):
        cell_size = 800 / len(self.state)
        for x, y in self.path:
            color = self.get_color(self.state[x][y])
            self.canvas.create_rectangle(x * cell_size, y * cell_size,
                                         (x + 1) * cell_size, (y + 1) * cell_size,
                                         fill="green" if color != "black" else "black")

















