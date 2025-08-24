import tkinter as tk
import tkinter.messagebox as messagebox


class GridWorldGUI:
    def __init__(self, state, width, height):
        self.state = state
        self.width = width
        self.height = height
        self.start = None
        self.end = None
        self.path = []

        # Find the start point marked by value 2
        for x in range(len(self.state)):
            for y in range(len(self.state[0])):
                if self.state[x][y] == 2:
                    self.start = (x, y)
                    self.path.append(self.start)
                    break

        self.root = tk.Tk()
        self.root.title("Grid World Environment")

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = int(min(screen_width, screen_height) * 0.8)
        window_height = int(window_width * (self.height / self.width))
        x_position = (screen_width - window_width) // 2
        y_position = (screen_height - window_height) // 2
        self.root.geometry(f"{int(window_width)}x{int(window_height)}+{x_position}+{y_position}")

        self.confirm_button = tk.Button(self.root, text="Confirm Path", command=self.confirm_path, font=("Arial", 10),
                                        padx=10, pady=8)
        self.confirm_button.pack()
        self.canvas = tk.Canvas(self.root, width=window_width, height=window_height, highlightthickness=1,
                                highlightbackground="black")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_press)
        self.is_mouse_pressed = False
        self.path_human = []

        self.prev_pos = None

        self.window_width = window_width
        self.window_height = window_height

        self.draw_grid()

        self.root.mainloop()

    def draw_grid(self):
        cell_width = self.window_width / self.width
        cell_height = self.window_height / self.height
        for x in range(self.height):
            for y in range(self.width):
                color = self.get_color(self.state[x][y])
                self.canvas.create_rectangle(y * cell_width, x * cell_height, (y + 1) * cell_width,
                                             (x + 1) * cell_height,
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
        current_cell = self.get_cell(event)

        if current_cell == self.start:
            self.prev_pos = current_cell
            self.path.append(self.prev_pos)
        else:
            if current_cell[0] == self.start[0] or current_cell[1] == self.start[1]:
                self.add_intermediate_points(current_cell)
                self.draw_route()

    def confirm_path(self):
        self.clear_route()
        self.path_human = self.path.copy()
        self.path = []
        self.root.destroy()

    def clear_route(self):
        cell_width = self.window_width / self.width
        cell_height = self.window_height / self.height
        for x, y in self.path:
            self.canvas.create_rectangle(y * cell_width, x * cell_height,
                                         (y + 1) * cell_width, (x + 1) * cell_height,
                                         fill="white")

    def get_cell(self, event):
        cell_width = self.window_width / self.width
        cell_height = self.window_height / self.height
        x = int(event.y / cell_height)
        y = int(event.x / cell_width)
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
        self.start = x1, y1

    def draw_route(self):
        cell_width = self.window_width / self.width
        cell_height = self.window_height / self.height
        for x, y in self.path:
            self.canvas.create_rectangle(y * cell_width, x * cell_height,
                                         (y + 1) * cell_width, (x + 1) * cell_height,
                                         fill="green", outline="")


# # Example usage
# state = [
#     [0, 1, 0, 0, 2],
#     [0, 1, 0, 1, 0],
#     [0, 0, 0, 1, 0],
#     [1, 1, 0, 1, 0],
#     [0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 0],
# ]
#
# width = 5
# height = 7
#
# app = GridWorldGUI(state, width, height)
