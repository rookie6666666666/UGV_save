import re

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import io
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 防止负号显示问题
import numpy as np
from PIL import Image

class DrawMapImg:
    def __init__(self, map_id=None, map_desc=None, map_x=None, map_y=None, obstacles_list=None, start=None, end=None, agv_id=None,
                 agv_desc=None, trajectory=None, trajectory_list=None, start_list=None, end_list=None,selected_items=None):
        self.map_id = map_id
        self.map_desc = map_desc
        self.agv_id = agv_id
        self.agv_desc = agv_desc
        self.map_x = map_x
        self.map_y = map_y
        self.obstacles_list = obstacles_list
        self.start = start
        self.end = end
        self.trajectory = trajectory
        self.trajectory_list = trajectory_list
        self.start_list=start_list
        self.end_list=end_list
        self.selected_items=selected_items

    def draw(self):
        plt.rcParams.update({'font.size': 12})
        plt.figure(figsize=(6.5, 6.5), dpi=100)
        # 设置图的范围和标签
        plt.xlim(0, self.map_x)
        plt.ylim(0, self.map_y)
        plt.xlabel("X轴")
        plt.ylabel("Y轴")
        plt.gca().xaxis.set_label_position('top')
        plt.gca().xaxis.tick_top()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.gca().invert_yaxis()
        plt.gca().set_aspect('equal', adjustable='box')

        # 绘制障碍物
        for obstacle in self.obstacles_list:
            rect = patches.Rectangle((obstacle[0], obstacle[1]), 1, 1, linewidth=1, edgecolor='black',
                                     facecolor='black')
            plt.gca().add_patch(rect)

        # 绘制起点和终点
        if self.start:
            start_rect = patches.Rectangle((self.start[0], self.start[1]), 1, 1, linewidth=1, edgecolor='black',
                                           facecolor='blue', label='Start')
            plt.gca().add_patch(start_rect)
        if self.end:
            end_rect = patches.Rectangle((self.end[0], self.end[1]), 1, 1, linewidth=1, edgecolor='black',
                                         facecolor='red', label='End')
            plt.gca().add_patch(end_rect)

        # 显示图例
        if self.start or self.end:
            plt.legend()

        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plt.close()
        img = Image.open(buf)

        return img

    def draw_with_trajectory(self):
        plt.rcParams.update({'font.size': 12})
        plt.figure(figsize=(6.5, 6.5), dpi=100)
        plt.xlim(0, self.map_x)
        plt.ylim(0, self.map_y)
        plt.xlabel("X轴")
        plt.ylabel("Y轴")
        plt.gca().xaxis.set_label_position('top')
        plt.gca().xaxis.tick_top()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.gca().invert_yaxis()
        plt.gca().set_aspect('equal', adjustable='box')

        # 绘制障碍物
        for obstacle in self.obstacles_list:
            rect = patches.Rectangle((obstacle[0], obstacle[1]), 1, 1, linewidth=1, edgecolor='black',
                                     facecolor='black')
            plt.gca().add_patch(rect)

        # 绘制起点和终点
        if self.start:
            start_rect = patches.Rectangle((self.start[0], self.start[1]), 1, 1, linewidth=1, edgecolor='black',
                                           facecolor='blue', label='Start')
            plt.gca().add_patch(start_rect)
        if self.end:
            end_rect = patches.Rectangle((self.end[0], self.end[1]), 1, 1, linewidth=1, edgecolor='black',
                                         facecolor='red', label='End')
            plt.gca().add_patch(end_rect)

        linewidth = 1  # 线条宽度
        markersize = 3  # 标记点大小
        # 绘制轨迹
        if self.trajectory:
            trajectory_x = [point[0] + 0.5 for point in self.trajectory]  # 加 0.5 以绘制在单元格中心
            trajectory_y = [point[1] + 0.5 for point in self.trajectory]
            plt.plot(trajectory_x, trajectory_y, 'o-', color='green', label='Trajectory', linewidth=linewidth, markersize=markersize)

        # 显示图例
        if self.start or self.end or self.trajectory:
            plt.legend()

        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plt.close()
        img = Image.open(buf)
        return img
        # 绘制起点

    def draw_with_trajectorys(self):
        plt.rcParams.update({'font.size': 12})
        plt.figure(figsize=(6.5, 6.5), dpi=100)
        plt.xlim(0, self.map_x)
        plt.ylim(0, self.map_y)
        plt.xlabel("X轴")
        plt.ylabel("Y轴")
        plt.gca().xaxis.set_label_position('top')
        plt.gca().xaxis.tick_top()
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.gca().invert_yaxis()
        plt.gca().set_aspect('equal', adjustable='box')

        # 绘制障碍物
        for obstacle in self.obstacles_list:
            rect = patches.Rectangle((obstacle[0], obstacle[1]), 1, 1, linewidth=1, edgecolor='black', facecolor='black')
            plt.gca().add_patch(rect)

        # 绘制起点
        start_added = False
        if self.start_list:
            for point in self.start_list:
                if not start_added:
                    start_rect = patches.Rectangle((point[0], point[1]), 1, 1, linewidth=1, edgecolor='black',
                                                   facecolor='blue', label='Start')
                    plt.gca().add_patch(start_rect)
                    start_added = True
                else:
                    start_rect = patches.Rectangle((point[0], point[1]), 1, 1, linewidth=1, edgecolor='black',
                                                   facecolor='blue')
                    plt.gca().add_patch(start_rect)

        # 绘制终点
        end_added = False
        if self.end_list:
            for point in self.end_list:
                if not end_added:
                    end_rect = patches.Rectangle((point[0], point[1]), 1, 1, linewidth=1, edgecolor='black',
                                                 facecolor='red', label='End')
                    plt.gca().add_patch(end_rect)
                    end_added = True
                else:
                    end_rect = patches.Rectangle((point[0], point[1]), 1, 1, linewidth=1, edgecolor='black',
                                                 facecolor='red')
                    plt.gca().add_patch(end_rect)

        # 绘制轨迹
        if self.trajectory_list:
            colors = plt.cm.viridis(np.linspace(0, 1, len(self.trajectory_list)))  # 使用 viridis 色图
            linestyles = ['-', '--', '-.', ':']  # 不同的线型
            markers = ['o', 's', '^', 'D']  # 不同的标记点
            linewidth = 1  # 线条宽度
            markersize = 3  # 标记点大小
            for i, traj in enumerate(self.trajectory_list):
                id_match = re.search(r'agv([^_]+)', self.selected_items[i])
                id = id_match.group(1)
                trajectory_x = [point[0] + 0.5 for point in traj]  # 加 0.5 以绘制在单元格中心
                trajectory_y = [point[1] + 0.5 for point in traj]
                linestyle = linestyles[i % len(linestyles)]
                marker = markers[i % len(markers)]
                plt.plot(trajectory_x, trajectory_y, linestyle=linestyle, marker=marker, color=colors[i],
                         label=f'agv_{id}', alpha=0.75, linewidth=linewidth, markersize=markersize)  # 调整线条宽度和标记点大小

        # 显示图例
        if start_added or end_added or self.trajectory_list:
            plt.legend()

        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plt.close()
        img = Image.open(buf)
        return img




