import tkinter as tk

class GridWorldGUI:
    def __init__(self, state):
        self.state = state
        self.action = None

        self.root = tk.Tk()
        self.root.title("Grid World Environment")

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        # 设置窗口的宽度和高度
        window_width = min(screen_width, screen_height)  # 设置窗口大小为屏幕宽度和高度中的较小值
        window_height = window_width

        # 计算窗口的位置，使其居中
        x_position = (screen_width - window_width) // 2
        y_position = (screen_height - window_height) // 2

        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")

        self.label = tk.Label(self.root, text="Grid World State")
        self.label.pack()

        self.canvas = tk.Canvas(self.root, width=800, height=800, highlightthickness=1, highlightbackground="black")
        self.canvas.pack()

        # self.draw_grid()

        self.root.bind("<Right>", lambda event: self.select_action(0))  # Right arrow key
        self.root.bind("<Down>", lambda event: self.select_action(1))  # Down arrow key
        self.root.bind("<Left>", lambda event: self.select_action(2))  # Left arrow key
        self.root.bind("<Up>", lambda event: self.select_action(3))  # Up arrow key

    def draw_grid(self):
        cell_size = 800 / len(self.state)
        for x in range(len(self.state)):
            for y in range(len(self.state[0])):
                if self.state[x][y] == 0:
                    color = "white"
                elif self.state[x][y] == 1:
                    color = "black"
                elif self.state[x][y] == 2:
                    color = "blue"
                elif self.state[x][y] == 3:
                    color = "red"
                self.canvas.create_rectangle(x * cell_size, y * cell_size, (x + 1) * cell_size, (y + 1) * cell_size,
                                             fill=color)

    def update_state(self, new_state):
        self.state = new_state
        self.draw_grid()
        self.root.update()

    def select_action(self, action):
        self.action = action
        self.root.quit()

    def get_human_action(self):
        self.root.mainloop()
        return self.action







