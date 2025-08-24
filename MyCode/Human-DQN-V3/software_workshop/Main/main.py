import json
import os
import queue
import time
from io import BytesIO
import re
import PySimpleGUI as sg
import numpy as np
from PIL import Image, ImageTk
from matplotlib import pyplot as plt
from draw_obstacles import GridApp
from draw_map_img import DrawMapImg
import threading
from draw_start_end import DrawStartEnd
from datetime import datetime
from DDQN.train_DDQN import train_DDQN
from DQN.train_DQN import train_DQN
from DuelingDQN.train_DuelingDQN import train_Dueling_DQN
from HumanDQN.train_Human_DQN import train_HDQN
import concurrent.futures
from Main.window_cmd_task import WindowCmdTask

class WindowPathPlanning:
    def __init__(
            self,
    ):
        # key
        self.key_combo_diff_history_length = 'key_combo_diff_history_length'
        self.key_combo_avg_head_length = 'key_combo_avg_head_length'
        self.key_combo_step_reward_history_length = 'key_combo_step_reward_history_length'
        self.key_combo_reward_rate = 'key_combo_reward_rate'
        self.key_combo_max_reward = 'key_combo_max_reward'
        self.key_combo_reward_end = 'key_combo_reward_end'
        self.key_combo_reward_start = 'key_combo_reward_start'
        self.key_btn_agv_info = 'key_btn_agv_info'
        self.key_btn_agv_delete = 'key_btn_agv_delete'
        self.key_btn_agv_update_start = 'key_btn_agv_update_start'
        self.key_btn_agv_update_end = 'key_btn_agv_update_end'
        self.key_btn_add_map = 'key_btn_add_map'
        self.key_btn_env_config = 'key_btn_env_config'
        self.key_btn_train_config = 'key_btn_train_config'
        self.key_btn_select_map = 'key_btn_select_map'
        self.key_btn_map_update = 'key_btn_map_update'
        self.key_btn_map_delete = 'key_btn_map_delete'
        self.key_btn_select_agv = 'key_btn_select_agv'
        self.key_btn_show_path = 'key_btn_show_path'
        self.key_btn_map_info = 'key_btn_map_info'
        self.key_btn_agv_start = 'key_btn_agv_start'
        self.key_btn_agv_end = 'key_btn_agv_end'
        self.key_btn_agv_add = 'key_btn_agv_add'
        self.key_input_add_map_desc = 'key_input_add_map_desc'
        self.key_input_add_map_id = 'key_input_add_map_id'
        self.key_input_agv_to_map = 'key_input_agv_to_map'
        self.key_input_add_agv_id = 'key_input_add_agv_id'
        self.key_input_add_agv_desc = 'key_input_add_agv_desc'
        self.key_input_agv_end = 'key_input_agv_end'
        self.key_input_agv_start = 'key_input_agv_start'
        self.key_combo_add_map_size_length = 'key_combo_add_map_size_length'
        self.key_combo_add_map_size_width = 'key_combo_add_map_size_width'
        self.key_lbx_map_info = 'key_lbx_map_info'
        self.key_lbx_agv_info = 'key_lbx_agv_info'
        self.key_lbx_model_info = 'key_lbx_model_info'
        self.key_img_show = 'key_img_show'
        self.key_txt_img_info_panel = 'key_txt_img_info_panel'
        self.key_txt_model_train_info_panel = 'key_txt_model_train_info_panel'
        self.key_input_agv_train_info = 'key_input_agv_train_info'
        self.key_combo_method = 'key_combo_method'
        self.key_combo_num_episodes = 'key_combo_num_episodes'
        self.key_combo_max_timesteps = 'key_combo_max_timesteps'
        self.key_combo_epsilon_start = 'key_combo_epsilon_start'
        self.key_combo_epsilon_end = 'key_combo_epsilon_end'
        self.key_combo_epsilon_decay = 'key_combo_epsilon_decay'
        self.key_combo_human_count = 'key_combo_human_count'
        self.key_input_combo_method = 'key_input_combo_method'
        self.key_btn_train = 'key_btn_train'
        self.key_combo_reply_buffer = 'key_combo_reply_buffer'
        self.key_btn_show_model = 'key_btn_show_model'
        self.key_btn_model_delete = 'key_btn_model_delete'
        self.key_txt_show_model_by_map = 'key_txt_show_model_by_map'
        self.key_lbx_model_info_by_map = 'key_lbx_model_info_by_map'
        self.key_btn_show_map_hasAgv = 'key_btn_show_map_hasAgv'
        self.key_lbx_show_map_hasAgv = 'key_lbx_show_map_hasAgv'
        self.key_btn_show_trajectorys='key_btn_show_trajectorys'
        self.key_btn_show_train_data_length='key_btn_show_train_data_length'
        self.key_btn_show_train_data_reward = 'key_btn_show_train_data_reward'
        self.key_combo_end_reward = 'key_combo_human_count'
        self.key_combo_punish_obstactles = 'key_combo_punish_obstactles'

        # data
        self.number_list = list(range(10, 101))
        self.human_count_list = list(range(1, 101))
        self.episode_count_list = list(range(1000, 30001, 500))
        self.reply_buffer_list = list(range(5000, 100001, 1000))
        self.step_count_list = list(range(1000, 100001, 1000))
        self.episode_start_list = [round(x, 3) for x in np.arange(0.9, 1.01, 0.01)]
        self.episode_end_list = [round(x, 3) for x in np.arange(0.001, 0.101, 0.001)]
        self.episode_decay_list = [round(x, 3) for x in np.arange(0.990, 0.9991, 0.001)]
        self.reward_start_list = [round(x, 3) for x in np.arange(0.00, 1.01, 0.05)]
        self.reward_end_list = [round(x, 3) for x in np.arange(1, 11, 0.5)]
        self.max_reward_list = list(range(-500, 501, 20))
        self.reward_rate_list = [round(x, 3) for x in np.arange(1.1, 2.1, 0.1)]
        self.step_reward_history_length_list = list(range(100, 5001, 100))
        self.avg_head_length_list = list(range(10, 501, 10))
        self.diff_history_length_list = list(range(10, 501, 10))
        self.punish_obstactles_list = [round(x, 3) for x in np.arange(-5, -0.49, 0.5)]
        self.end_reward_list = list(range(0, 1001, 10))
        self.obstacles = []
        self.map_info_list = []
        self.agv_info_list = []
        self.model_info_list = []
        self.method_list = ["HDQN", "DDQN", "DQN", "DuelingDQN"]
        self.map_info_list_hasAgv = []
        self.model_info_list_by_map = []
        self.map_id_to_models = {}

        # 消息队列
        self.gui_queue = queue.Queue()
        # 线程池
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=5)  # 设置最大工作线程数
        # 终止线程事件
        self.stop_event = threading.Event()

        sg.theme_background_color()  # 主题_背景_颜色
        sg.theme_border_width()  # 主题_边框_宽度
        sg.theme_button_color()  # 主题_按钮_颜色
        sg.theme_element_background_color()  # 主题_元素_背景_颜色
        sg.theme_text_color()  # 主题_元素_文本_颜色
        sg.theme_input_background_color()  # 主题_输入框_背景_颜色
        sg.theme_input_text_color()  # 主题_输入框_文本_颜色
        sg.theme_progress_bar_border_width()  # 主题_进度_栏_边框_颜色
        sg.theme_progress_bar_color()  # 主题_进度_栏_颜色
        sg.theme_slider_border_width()  # 主题_滑块_边框_颜色
        sg.theme_slider_color()  # 主题_滑块_颜色
        sg.theme_text_color()  # 主题_文本_颜色
        sg.theme_text_element_background_color()  # 主题_文本_元素_背景_颜色
        # 左列 新增车间布局
        size=(18,1)
        btn_add_map = sg.Button("添加障碍物", key=self.key_btn_add_map, enable_events=True)
        combo_add_map_size_length = sg.Combo(self.number_list, default_value=10, key=self.key_combo_add_map_size_length,size=(16,1))
        combo_add_map_size_width = sg.Combo(self.number_list, default_value=10, key=self.key_combo_add_map_size_width,size=(16,1))
        text_add_map_size_length = sg.Text('车间布局宽')
        text_add_map_size_width = sg.Text('车间布局高')
        text_add_map_id = sg.Text('车间布局ID')
        text_add_map_desc = sg.Text('车间布局描述')
        input_add_map_desc = sg.InputText(key=self.key_input_add_map_desc,size=size)
        input_add_map_id = sg.InputText(key=self.key_input_add_map_id,size=size)
        frm_addMap = sg.Frame('新增车间布局', layout=[
            [text_add_map_size_length, sg.Push(),combo_add_map_size_length,],
            [text_add_map_size_width, sg.Push(),combo_add_map_size_width],
            [text_add_map_id, sg.Push(),input_add_map_id,],
            [text_add_map_desc,sg.Push(),input_add_map_desc, ],
            [btn_add_map, ],
        ], )
        # 左列 编辑车间布局
        btn_map_update = sg.Button("修改车间布局", key=self.key_btn_map_update, enable_events=True)
        btn_map_delete = sg.Button("删除车间布局", key=self.key_btn_map_delete, enable_events=True)
        btn_map_info = sg.Button("显示已有车间布局", key=self.key_btn_map_info, enable_events=True)
        lbx_map_info = sg.Listbox(self.map_info_list, key=self.key_lbx_map_info,
                                  size=(30, 7), enable_events=True, select_mode=sg.SELECT_MODE_SINGLE)
        frm_editMap = sg.Frame('', layout=[
            [btn_map_info, ],
            [lbx_map_info, ],
            [btn_map_update, btn_map_delete]
        ], )
        # 左列 新增物料配送车
        size=(18,1)
        text_agv_to_map = sg.Text('所在车间布局')
        input_agv_to_map = sg.InputText(key=self.key_input_agv_to_map, readonly=True, size=size)
        text_add_agv_id = sg.Text('物料配送车id')
        input_add_agv_id = sg.InputText(key=self.key_input_add_agv_id, size=size)
        text_add_agv_desc = sg.Text('物料配送车描述')
        input_add_agv_desc = sg.InputText(key=self.key_input_add_agv_desc, size=size)
        btn_agv_start = sg.Button("选择起点", key=self.key_btn_agv_start, enable_events=True)
        input_agv_start = sg.InputText(key=self.key_input_agv_start, readonly=True, size=size)
        btn_agv_end = sg.Button("选择终点", key=self.key_btn_agv_end, enable_events=True)
        input_agv_end = sg.InputText(key=self.key_input_agv_end, readonly=True, size=size)
        btn_agv_add = sg.Button("新增物料配送车", key=self.key_btn_agv_add, enable_events=True)
        frm_addAgv = sg.Frame('新增物料配送车', layout=[
            [text_agv_to_map, sg.Push(),input_agv_to_map],
            [text_add_agv_id, sg.Push(),input_add_agv_id],
            [text_add_agv_desc, sg.Push(),input_add_agv_desc],
            [btn_agv_start, sg.Push(),input_agv_start],
            [btn_agv_end, sg.Push(),input_agv_end],
            [btn_agv_add, ],
        ], )
        # 左列 编辑物料配送车
        btn_agv_update_start = sg.Button("修改起点", key=self.key_btn_agv_update_start, enable_events=True)
        btn_agv_update_end = sg.Button("修改终点", key=self.key_btn_agv_update_end, enable_events=True)
        btn_agv_delete = sg.Button("删除", key=self.key_btn_agv_delete, enable_events=True)
        btn_agv_info = sg.Button("显示已有物料配送车信息", key=self.key_btn_agv_info, enable_events=True)
        lbx_agv_info = sg.Listbox(self.agv_info_list, key=self.key_lbx_agv_info,
                                  size=(30, 9), enable_events=True, select_mode=sg.SELECT_MODE_SINGLE)
        frm_editagv = sg.Frame('', layout=[
            [btn_agv_info, ],
            [lbx_agv_info, ],
            [btn_agv_update_start, btn_agv_update_end, btn_agv_delete]
        ], )
        #  右列 训练物料配送车
        size=(9,1)
        txt_agv_train_info = sg.Text('训练物料配送车：')
        input_agv_train_info = sg.InputText(key=self.key_input_agv_train_info, readonly=True, size=(35, 1))
        txt_method = sg.Text('选择训练的算法：')
        combo_method = sg.Combo(key=self.key_combo_method, values=self.method_list, default_value="HDQN", readonly=True, size=size)
        txt_reply_buffer = sg.Text('经验回放池大小：')
        combo_reply_buffer = sg.Combo(key=self.key_combo_reply_buffer, values=self.reply_buffer_list,
                                      default_value=50000, readonly=True, size=size)
        txt_num_episodes = sg.Text('选择训练的轮次：')
        combo_num_episodes = sg.Combo(key=self.key_combo_num_episodes, values=self.episode_count_list,
                                      default_value=2000, size=size)
        txt_max_timesteps = sg.Text('每轮最大时间步：')
        combo_max_timesteps = sg.Combo(key=self.key_combo_max_timesteps, values=self.step_count_list,
                                       default_value=30000, size=size)
        txt_epsilon_start = sg.Text('epsilon_start：')
        combo_epsilon_start = sg.Combo(key=self.key_combo_epsilon_start, values=self.episode_start_list,
                                       default_value=1.0, size=size)
        txt_epsilon_end = sg.Text('epsilon_end：')
        combo_epsilon_end = sg.Combo(key=self.key_combo_epsilon_end, values=self.episode_end_list, default_value=0.001,
                                     size=size)
        txt_epsilon_decay = sg.Text('epsilon_decay：')
        combo_epsilon_decay = sg.Combo(key=self.key_combo_epsilon_decay, values=self.episode_decay_list,
                                       default_value=0.997, size=size)
        txt_human_count = sg.Text('人最大介入次数：')
        combo_human_count = sg.Combo(key=self.key_combo_human_count, values=self.human_count_list, default_value=10,
                                     readonly=True, size=size)
        txt_diff_end_reward = sg.Text('终点奖励：')
        combo_diff_end_reward = sg.Combo(key=self.key_combo_end_reward,
                                             values=self.end_reward_list, default_value=10,
                                             readonly=True, size=size)
        txt_diff_punish_obstactles = sg.Text('碰撞惩罚：')
        combo_punish_obstactles = sg.Combo(key=self.key_combo_punish_obstactles,
                                         values=self.punish_obstactles_list, default_value=-1,
                                         readonly=True, size=size)
        txt_diff_history_length = sg.Text('diff_length：')
        combo_diff_history_length = sg.Combo(key=self.key_combo_diff_history_length, values=self.diff_history_length_list, default_value=100,
                                     readonly=True, size=size)
        txt_avg_head_length = sg.Text('avg_current_length：')
        combo_avg_head_length = sg.Combo(key=self.key_combo_avg_head_length,
                                             values=self.avg_head_length_list, default_value=20,
                                             readonly=True, size=size)
        txt_step_reward_history_length = sg.Text('avg_stage_length：')
        combo_step_reward_history_length = sg.Combo(key=self.key_combo_step_reward_history_length,
                                         values=self.step_reward_history_length_list, default_value=500,
                                         readonly=True, size=size)
        txt_reward_rate = sg.Text('停止介入阈值参数：')
        combo_reward_rate = sg.Combo(key=self.key_combo_reward_rate,
                                                    values=self.reward_rate_list, default_value=1.3,
                                                    readonly=True, size=size)

        txt_max_reward = sg.Text('每轮最大奖励：')
        combo_max_reward = sg.Combo(key=self.key_combo_max_reward,
                                    values=self.max_reward_list, default_value=-220,
                                    readonly=True, size=size)
        txt_reward_end = sg.Text('人奖励加成上界：')
        combo_reward_end = sg.Combo(key=self.key_combo_reward_end,
                                    values=self.reward_end_list, default_value=2,
                                    readonly=True, size=size)
        txt_reward_start = sg.Text('人奖励加成下界：')
        combo_reward_start = sg.Combo(key=self.key_combo_reward_start,
                                    values=self.reward_start_list, default_value=0.1,
                                    readonly=True, size=size)

        btn_train = sg.Button("开始训练", key=self.key_btn_train, enable_events=True)
        fram_agv_method = sg.Frame('', layout=[
            [txt_agv_train_info, sg.Push(),input_agv_train_info,sg.Push(),btn_train,],
        ], )
        frm_parameters = sg.Frame('常规训练参数', layout=[
            [txt_method, sg.Push(), combo_method,],
            [txt_diff_end_reward,sg.Push(),combo_diff_end_reward],
            [txt_diff_punish_obstactles, sg.Push(), combo_punish_obstactles],
            [txt_reply_buffer,sg.Push(), combo_reply_buffer, ],
            [txt_num_episodes, sg.Push(),combo_num_episodes],
            [txt_max_timesteps, sg.Push(),combo_max_timesteps],
            [txt_epsilon_start, sg.Push(),combo_epsilon_start],
            [txt_epsilon_end, sg.Push(),combo_epsilon_end],
            [txt_epsilon_decay, sg.Push(),combo_epsilon_decay],
        ], )
        frm_human = sg.Frame('人机协同算法训练参数', layout=[
            [txt_human_count, sg.Push(), combo_human_count],
            [txt_reward_start, sg.Push(), combo_reward_start],
            [txt_reward_end, sg.Push(), combo_reward_end],
            [txt_max_reward, sg.Push(), combo_max_reward],
            [txt_reward_rate, sg.Push(), combo_reward_rate],
            [txt_step_reward_history_length, sg.Push(), combo_step_reward_history_length],
            [txt_avg_head_length, sg.Push(), combo_avg_head_length],
            [txt_diff_history_length,sg.Push(),combo_diff_history_length],
            [sg.Text('', visible=True),],
        ], )
        frm_train = sg.Frame('训练参数配置', layout=[
            [fram_agv_method,],
            [frm_parameters, frm_human],

        ], )

        # 右列 展示所有训练模型
        size=(50,5)
        btn_show_model = sg.Button("显示所有训练模型", key=self.key_btn_show_model, enable_events=True)
        lbx_model_info = sg.Listbox(self.model_info_list, key=self.key_lbx_model_info,
                                    size=(50,22), enable_events=True, select_mode=sg.SELECT_MODE_SINGLE)
        btn_model_delete = sg.Button("删除模型", key=self.key_btn_model_delete, enable_events=True)
        btn_show_train_data_length = sg.Button("训练步长", key=self.key_btn_show_train_data_length, enable_events=True)
        btn_show_train_data_reward = sg.Button("训练奖励", key=self.key_btn_show_train_data_reward, enable_events=True)
        frm_show_train_info = sg.Frame('训练信息', layout=[

        ], size=(216, 480))
        frm_show_model = sg.Frame('查看训练结果', layout=[
            [btn_show_model, ],
            [lbx_model_info, ],
            [btn_show_train_data_length, btn_show_train_data_reward,btn_model_delete, ],
        ], size=(230, 465))
        btn_show_map_hasAgv=sg.Button("显示已有物料配送车的车间布局", key=self.key_btn_show_map_hasAgv,enable_events=True)
        lbx_show_map_hasAgv = sg.Listbox(self.map_info_list_hasAgv, key=self.key_lbx_show_map_hasAgv,
                                           size=(50,14), enable_events=True, select_mode=sg.SELECT_MODE_SINGLE)
        txt_show_model_by_map = sg.Text("该车间布局中物料配送车训练结果:")
        lbx_model_info_by_map = sg.Listbox(self.model_info_list_by_map, key=self.key_lbx_model_info_by_map,
                                           size=(50,6), enable_events=True, select_mode=sg.SELECT_MODE_MULTIPLE)
        btn_show=sg.Button("展示选中模型路径",key=self.key_btn_show_trajectorys,enable_events=True)
        frm_show_model_by_map = sg.Frame('根据车间布局查看训练结果', layout=[
            [btn_show_map_hasAgv,],
            [lbx_show_map_hasAgv,],
            [txt_show_model_by_map, ],
            [lbx_model_info_by_map, ],
            [btn_show,],
        ], size=(230, 465))
        # frm_right_RD = sg.Frame('', layout=[
        #     [frm_show_model_by_map, ],
        # ], relief=sg.RELIEF_FLAT)
        # 中列
        txt_img_info_panel = sg.Text(key=self.key_txt_img_info_panel, size=(79, 7))
        img_pathplanned_plane = sg.Image(key=self.key_img_show, size=(650, 650))
        frm_info = sg.Frame('信息面板', layout=[
            [txt_img_info_panel, ],
        ], )
        frm_img = sg.Frame('可视化面板', layout=[
            [img_pathplanned_plane, ],
        ], size=(650, 645))
        # 左列布局
        layout_col_left = [
            [frm_addMap, ],
            [frm_editMap, ],
            [frm_addAgv, ],
            [frm_editagv, ],
        ]
        height=830
        col_left = sg.Column(layout=layout_col_left, size=(250, height))
        # 右列布局
        layout_col_right = [
            [frm_train, ],
            [frm_show_model,frm_show_model_by_map],
            # [frm_show_train_info,frm_right_RD],
        ]
        col_right = sg.Column(layout=layout_col_right, size=(500, height))
        # 中列布局
        layout_col_mid = [
            [frm_info, ],
            [frm_img, ],
        ]
        col_mid = sg.Column(layout=layout_col_mid, size=(660, height))
        layout = [
            [col_left, col_mid, col_right]
        ]
        # 创建窗口
        self.window = sg.Window("离散制造车间人机协同路径规划系统", layout, resizable=True)
        self.window.set_icon('icon2.ico')
    def start(self):

        result = None
        # 事件循环
        while True:
            event, values = self.window.read()
            if event == "退出" or event == sg.WIN_CLOSED:
                break
            elif event == self.key_btn_train:
                agvInfo = values[self.key_input_agv_train_info]
                method = values[self.key_combo_method]
                replyBuffer_size = values[self.key_combo_reply_buffer]
                num_episodes = values[self.key_combo_num_episodes]
                max_timesteps = values[self.key_combo_max_timesteps]
                eps_start = values[self.key_combo_epsilon_start]
                epsilon_end = values[self.key_combo_epsilon_end]
                epsilon_decay = values[self.key_combo_epsilon_decay]
                human_count = values[self.key_combo_human_count]
                reward_start = values[self.key_combo_reward_start]
                reward_end = values[self.key_combo_reward_end]
                max_reward = values[self.key_combo_max_reward]
                reward_rate = values[self.key_combo_reward_rate]
                step_reward_history_length = values[self.key_combo_step_reward_history_length]
                avg_head_length = values[self.key_combo_avg_head_length]
                diff_history_length = values[self.key_combo_diff_history_length]
                end_reward = values[self.key_combo_end_reward]
                punish_obstactles = values[self.key_combo_punish_obstactles]
                self.on_btn_train(agvInfo, method, replyBuffer_size, num_episodes, max_timesteps, eps_start, epsilon_end,
                     epsilon_decay,end_reward,punish_obstactles,human_count,reward_start,reward_end ,max_reward,reward_rate
                                   ,step_reward_history_length,avg_head_length,diff_history_length)

                # thread = threading.Thread(target=self.on_btn_train, daemon=True,args=(
                #     agvInfo, method, replyBuffer_size, num_episodes, max_timesteps, eps_start, epsilon_end,
                #     epsilon_decay,end_reward,punish_obstactles,human_count,reward_start,reward_end ,max_reward,reward_rate
                #                   ,step_reward_history_length,avg_head_length,diff_history_length))
                # thread.start()

                # self.executor.submit(self.on_btn_train,agvInfo, method, replyBuffer_size, num_episodes, max_timesteps, eps_start, epsilon_end,
                #     epsilon_decay,end_reward,punish_obstactles,human_count,reward_start,reward_end ,max_reward,reward_rate
                #                   ,step_reward_history_length,avg_head_length,diff_history_length,thread_name_prefix=agvInfo)
                # try:
                #     message = self.gui_queue.get_nowait()
                # except queue.Empty:
                #     message = None
                # if message:
                #     sg.popup(message)
            elif event == self.key_btn_add_map:
                map_length = int(values[self.key_combo_add_map_size_length])
                map_width = int(values[self.key_combo_add_map_size_width])
                desc = values[self.key_input_add_map_desc]
                id = values[self.key_input_add_map_id]
                if not id:
                    sg.popup("ID 不能为空，请输入一个有效的 ID。", icon='icon2.ico')
                else:
                    self.on_btn_add_map_event(map_length, map_width, self.obstacles, desc, id)
            elif event == self.key_btn_map_info:
                self.on_btn_map_info_event()
            elif event == self.key_btn_agv_info:
                self.on_btn_agv_info_event()
            elif event == self.key_lbx_map_info:
                if values[self.key_lbx_map_info]:
                    selected_item = values[self.key_lbx_map_info][0]
                    thread = threading.Thread(target=self.on_lbx_map_info_event, args=(selected_item,))
                    thread.start()
                else:
                    sg.popup("请先展示出车间布局", icon='icon2.ico')
            elif event == self.key_lbx_agv_info:
                if values[self.key_lbx_agv_info]:
                    selected_item = values[self.key_lbx_agv_info][0]
                    thread = threading.Thread(target=self.on_lbx_agv_info_event, args=(selected_item,))
                    thread.start()
                else:
                    sg.popup("请先展示出物料配送车", icon='icon2.ico')
            elif event == self.key_btn_map_delete:
                if values[self.key_lbx_map_info]:
                    selected_item = values[self.key_lbx_map_info][0]
                    self.on_btn_map_delete_event(selected_item)
                else:
                    sg.popup("请先选择车间布局", icon='icon2.ico')
            elif event == self.key_btn_map_update:
                if values[self.key_lbx_map_info]:
                    selected_item = values[self.key_lbx_map_info][0]
                    self.on_btn_map_update_envent(selected_item)
                else:
                    sg.popup("请先选择车间布局", icon='icon2.ico')
            elif event == self.key_btn_agv_start:
                if values[self.key_lbx_map_info]:
                    selected_item = values[self.key_lbx_map_info][0]
                    self.on_btn_agv_start_envent(selected_item)
                else:
                    sg.popup("请先选择车间布局", icon='icon2.ico')
            elif event == self.key_btn_agv_end:
                if values[self.key_lbx_map_info]:
                    selected_item = values[self.key_lbx_map_info][0]
                    self.on_btn_agv_end_envent(selected_item)
                else:
                    sg.popup("请先选择车间布局", icon='icon2.ico')
            elif event == self.key_btn_agv_add:
                if values[self.key_lbx_map_info]:
                    selected_item = values[self.key_lbx_map_info][0]
                    start = values[self.key_input_agv_start]
                    end = values[self.key_input_agv_end]
                    id = values[self.key_input_add_agv_id]
                    if id:
                        id = int(id)
                    desc = values[self.key_input_add_agv_desc]
                    self.on_btn_agv_add_envent(flag=0, start=start, end=end, id=id, desc=desc,
                                               selected_item=selected_item)
                else:
                    sg.popup("请先选择车间布局", icon='icon2.ico')
            elif event == self.key_btn_agv_update_start:
                if values[self.key_lbx_agv_info]:
                    selected_item = values[self.key_lbx_agv_info][0]
                    self.on_btn_agv_update_start(selected_item)
                else:
                    sg.popup("请先选择物料配送车", icon='icon2.ico')
            elif event == self.key_btn_agv_update_end:
                if values[self.key_lbx_agv_info]:
                    selected_item = values[self.key_lbx_agv_info][0]
                    self.on_btn_agv_update_end(selected_item)
                else:
                    sg.popup("请先选择物料配送车", icon='icon2.ico')
            elif event == self.key_btn_agv_delete:
                if values[self.key_lbx_agv_info]:
                    selected_item = values[self.key_lbx_agv_info][0]
                    self.on_btn_agv_delete_event(selected_item)
                else:
                    sg.popup("请先选择物料配送车", icon='icon2.ico')

            elif event == self.key_btn_show_model:
                self.on_btn_show_model_event()
            elif event == self.key_lbx_model_info:
                if values[self.key_lbx_model_info]:
                    selected_item = values[self.key_lbx_model_info][0]
                    self.on_lbx_model_info_event(selected_item)
                else:
                    sg.popup("请先选择模型", icon='icon2.ico')
            elif event == self.key_btn_model_delete:
                if values[self.key_lbx_model_info]:
                    selected_item = values[self.key_lbx_model_info][0]
                    self.on_btn_model_delete_event(selected_item)
                else:
                    sg.popup("请先选择模型", icon='icon2.ico')
            elif event == self.key_btn_show_train_data_length:
                if values[self.key_lbx_model_info]:
                    selected_item = values[self.key_lbx_model_info][0]
                    self.on_btn_show_train_data_length_event(selected_item)
                else:
                    sg.popup("请先选择模型", icon='icon2.ico')
            elif event == self.key_btn_show_train_data_reward:
                if values[self.key_lbx_model_info]:
                    selected_item = values[self.key_lbx_model_info][0]
                    self.on_btn_show_train_data_reward_event(selected_item)
                else:
                    sg.popup("请先选择模型", icon='icon2.ico')
            elif event == self.key_btn_show_map_hasAgv:
                self.on_btn_show_map_hasAgv_evnet()
            elif event == self.key_lbx_show_map_hasAgv:
                if values[self.key_lbx_show_map_hasAgv]:
                    selected_item = values[self.key_lbx_show_map_hasAgv][0]
                    self.on_lbx_model_info_by_map_evnent(selected_item)
                else:
                    sg.popup("请先显示车间布局", icon='icon2.ico')
            elif event == self.key_btn_show_trajectorys:
                if values[self.key_lbx_model_info_by_map]:
                    selected_items = values[self.key_lbx_model_info_by_map]
                    self.on_btn_show_trajectorys(selected_items)
                else:
                    sg.popup("请先选择模型", icon='icon2.ico')


        # 退出窗口
        self.executor.shutdown(wait=True)
        self.window.close()
        return result

    def safe_eval_list(self,s):
        s = s.replace(" ", ",")
        return eval(s)

    def on_btn_show_trajectorys(self, selected_items):
        if not selected_items:
            self.window[self.key_txt_img_info_panel].update("未选择任何项目")
            return

        try:
            # Extract map ID from the first selected item
            selected_item = selected_items[0]
            map_id_match = re.search(r'map([^_]+)', selected_item)
            map_id = map_id_match.group(1) if map_id_match else 'Unknown'

            # Initialize lists to store trajectory data
            start_point_list = []
            end_point_list = []
            agent_path_list = []
            obstacles = []
            map_length = map_height = 0

            for selected_item in selected_items:
                file_name = selected_item + '.txt'
                model_txt_path = os.path.join(os.path.dirname(__file__), 'model', file_name)

                # Read file and extract data
                with open(model_txt_path, 'r', encoding='utf-8') as file:
                    lines = file.readlines()

                if not lines or len(lines) < 6:
                    self.window[self.key_txt_img_info_panel].update(f"文件{file_name}内容格式错误")
                    return

                # Extract map details from the first file only
                if not start_point_list:
                    map_length = int(lines[0].strip())
                    map_height = int(lines[1].strip())
                    obstacles = eval(lines[4].strip())

                start_point = self.safe_eval_list(lines[2].strip())
                end_point = self.safe_eval_list(lines[3].strip())
                agent_path = [eval(f"({line.strip()})") for line in lines[5:]]

                start_point_list.append(start_point)
                end_point_list.append(end_point)
                agent_path_list.append(agent_path)

            # Create and display the map image with trajectories
            img = DrawMapImg(
                map_x=map_length, map_y=map_height,
                obstacles_list=obstacles, start_list=start_point_list,
                end_list=end_point_list, trajectory_list=agent_path_list,
                selected_items=selected_items
            ).draw_with_trajectorys()

            self.window[self.key_img_show].update(data=ImageTk.PhotoImage(img))
            info = f"目前展示的是车间布局{map_id}中的{selected_items}模型信息"
            self.window[self.key_txt_img_info_panel].update(info)

        except Exception as e:
            self.window[self.key_txt_img_info_panel].update(f"出现错误: {str(e)}")

    def on_lbx_model_info_by_map_evnent(self,selected_item):
        map_id_match = re.search(r'车间布局编号：([^；]+)', selected_item)
        map_id=None
        if map_id_match:
            map_id = map_id_match.group(1)
        self.model_info_list_by_map=self.map_id_to_models.get(map_id, [])
        self.window[self.key_lbx_model_info_by_map].update(self.model_info_list_by_map)

    def on_btn_show_map_hasAgv_evnet(self):
        self.get_model_info_by_id()
        self.map_info_list_hasAgv=[]
        for item in list(self.map_id_to_models.keys()):
            self.map_info_list_hasAgv.append(f"车间布局编号：{item}")
        self.window[self.key_lbx_show_map_hasAgv].update(self.map_info_list_hasAgv)


    def get_model_info_by_id(self):
        with open('modelInfo.json','r',encoding='utf-8') as file:
            data = json.load(file)
        self.map_id_to_models={}
        for item in data:
            map_id = item['map_id']
            model_name = item['model_name']
            if map_id not in self.map_id_to_models:
                self.map_id_to_models[map_id] = []
            self.map_id_to_models[map_id].append(model_name)

    def on_btn_show_train_data_length_event(self,selected_item):
        model_name = None
        if selected_item.endswith('.pth'):
            model_name = selected_item[:-4]
        length = model_name + '_length.npy'
        result_path = os.path.join(os.path.dirname(__file__), 'result')
        length_path = os.path.join(result_path, length)
        lengths = np.load(length_path)
        fig, axs = plt.subplots(ncols=1, figsize=(6.5, 6.5))
        axs.set_title("Episode lengths")
        axs.plot(range(len(lengths)), lengths)
        buf = BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf)
        self.window[self.key_img_show].update(data=ImageTk.PhotoImage(img))

    def on_btn_show_train_data_reward_event(self,selected_item):
        model_name = None
        if selected_item.endswith('.pth'):
            model_name = selected_item[:-4]
        reward = model_name + '_reward.npy'
        result_path = os.path.join(os.path.dirname(__file__), 'result')
        reward_path = os.path.join(result_path, reward)
        rewards = np.load(reward_path)
        fig, axs = plt.subplots(ncols=1, figsize=(6.5, 6.5))
        axs.set_title("Episode rewards")
        axs.plot(range(len(rewards)), rewards)
        buf = BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf)
        self.window[self.key_img_show].update(data=ImageTk.PhotoImage(img))



    def on_btn_model_delete_event(self, selected_item):
        confirm = sg.popup_yes_no("确定要删除这个模型吗？", icon='icon2.ico')
        if confirm == 'Yes':
            name1 = selected_item
            model_name = None
            if selected_item.endswith('.pth'):
                model_name = selected_item[:-4]
            name2 = model_name + '.txt'
            model_path = os.path.join(os.path.dirname(__file__), 'model')
            file1_path = os.path.join(model_path, name1)
            if os.path.isfile(file1_path):
                os.remove(file1_path)
            file2_path = os.path.join(model_path, name2)
            if os.path.isfile(file2_path):
                os.remove(file2_path)
            name3 = model_name + '_length.npy'
            name4 = model_name + '_reward.npy'
            result_path = os.path.join(os.path.dirname(__file__), 'result')
            file3_path = os.path.join(result_path, name3)
            file4_path = os.path.join(result_path, name4)
            if os.path.isfile(file3_path):
                os.remove(file3_path)
            if os.path.isfile(file4_path):
                os.remove(file4_path)
            with open('modelInfo.json', 'r', encoding='utf-8') as file:
                data = json.load(file)
            updated_data = [item for item in data if item.get('model_name') != model_name]
            with open('modelInfo.json', 'w', encoding='utf-8') as file:
                json.dump(updated_data, file, ensure_ascii=False, indent=4)

            self.on_btn_show_model_event()
            sg.popup("删除成功", icon='icon2.ico')

    def on_lbx_model_info_event(self, selected_item):
        model_name = None
        if selected_item.endswith('.pth'):
            model_name = selected_item[:-4]
        selected_item = model_name + '.txt'
        model_path = os.path.join(os.path.dirname(__file__), 'model')
        model_txt_path = os.path.join(model_path, selected_item)
        with open(model_txt_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
        map_length = int(lines[0].strip())
        map_height = int(lines[1].strip())

        def safe_eval_list(s):
            s = s.replace(" ", ",")
            return eval(s)

        start_point = safe_eval_list(lines[2].strip())
        end_point = safe_eval_list(lines[3].strip())
        obstacles = eval(lines[4].strip())
        agent_path = []
        for line in lines[5:]:
            agent_path.append(eval(f"({line.strip()})"))
        img = DrawMapImg(map_x=map_length, map_y=map_height, obstacles_list=obstacles, start=start_point, end=end_point,
                         trajectory=agent_path).draw_with_trajectory()
        self.window[self.key_img_show].update(data=ImageTk.PhotoImage(img))
        model_info_show = None
        with open('modelInfo.json', 'r', encoding='utf-8') as file:
            model_info = json.load(file)
        for item in model_info:
            if item.get('model_name') == model_name:
                model_info_show = item
                break

        if model_info_show:
            agv_id = model_info_show.get('agv_id')
            map_id = model_info_show.get('map_id')
            method = model_info_show.get('method')
            end_reward = model_info_show.get('end_reward')
            punish_obstactles = model_info_show.get('punish_obstactles')
            replyBuffer_size = model_info_show.get('replyBuffer_size')
            num_episodes = model_info_show.get('num_episodes')
            max_timesteps = model_info_show.get('max_timesteps')
            eps_start = model_info_show.get('eps_start')
            epsilon_end = model_info_show.get('epsilon_end')
            epsilon_decay = model_info_show.get('epsilon_decay')
            human_count = model_info_show.get('human_count')
            min_reward_human = model_info_show.get('min_reward_human')
            max_reward_human = model_info_show.get('max_reward_human')
            max_reward_episode = model_info_show.get('max_reward_episode')
            stop_reward_rate = model_info_show.get('stop_reward_rate')
            avg_stage_length = model_info_show.get('avg_stage_length')
            avg_current_length = model_info_show.get('avg_current_length')
            diff_length = model_info_show.get('diff_length')
            model_name = model_info_show.get('model_name')
            info = f"目前展示的训练模型{model_name}的结果：\n物料配送车编号：{agv_id}，所在车间布局编号{map_id}，所用算法{method}" \
                   f"，终点奖励{end_reward}，碰撞惩罚{punish_obstactles}" \
                   f"，经验回放池大小：{replyBuffer_size}，训练轮次：{num_episodes}，每轮最大步数：{max_timesteps}" \
                   f"，eps_start：{eps_start}，epsilon_end：{epsilon_end}，epsilon_decay：{epsilon_decay}，"
            if 'HDQN' in model_name:
                info_human = f"人介入次数：{human_count}，min_reward_human：{min_reward_human}，max_reward_human：{max_reward_human}" \
                             f"，max_reward_episode：{max_reward_episode}，stop_reward_rate：{stop_reward_rate}，" \
                             f"avg_stage_length：{avg_stage_length}，avg_current_length：{avg_current_length}，diff_length：{diff_length}"
                info = info + info_human

            self.window[self.key_txt_img_info_panel].update(info)
        else:
            sg.popup("该模型信息不存在", icon='icon2.ico')

    # 显示某个文件夹下的所有文件信息
    def list_model_files(self, directory):
        files_abs_path = []
        files = []
        for root, _, filenames in os.walk(directory):
            for filename in filenames:
                if filename.endswith('.pth'):
                    files.append(filename)
                    files_abs_path.append(os.path.join(root, filename))
        return files_abs_path, files

    # 显示所有模型信息
    def on_btn_show_model_event(self):
        model_directory = os.path.join(os.path.dirname(__file__), 'model')
        files_abs_path, self.model_info_list = self.list_model_files(model_directory)
        self.window[self.key_lbx_model_info].update(self.model_info_list)

    # 添加车间布局信息
    def on_btn_add_map_event(self, length, height, obstacles, desc, id):
        # method=0 表示添加车间布局，要id查重
        app = GridApp(length, height, obstacles, desc, id, method=0)
        app.run()
        self.on_btn_map_info_event()

    # 列出已有车间布局信息
    def on_btn_map_info_event(self):
        with open('mapInfo.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        map_info_list = []
        for map_data in data:
            map_id = map_data['id']
            map_desc = map_data['desc']
            map_info = f"车间布局编号：{map_id}；车间布局描述：{map_desc}"
            map_info_list.append(map_info)
        self.map_info_list = map_info_list
        self.window[self.key_lbx_map_info].update(self.map_info_list)

    # 列出已有物料配送车信息
    def on_btn_agv_info_event(self):
        try:
            with open('agvInfo.json', 'r', encoding='utf-8') as file:
                data = json.load(file)
            if not data:
                self.window[self.key_lbx_agv_info].update(["JSON文件为空或没有数据"])
                return
            agv_info_list = []
            for agv_data in data:
                agv_map_id = agv_data.get('map_id', '未知车间布局ID')
                agv_id = agv_data.get('id', '未知ID')
                agv_desc = agv_data.get('desc', '未知描述')
                agv_info = f"物料配送车编号：{agv_id}；物料配送车描述：{agv_desc}；所在车间布局id：{agv_map_id}"
                agv_info_list.append(agv_info)
            self.agv_info_list = agv_info_list
            self.window[self.key_lbx_agv_info].update(self.agv_info_list)
        except FileNotFoundError:
            self.window[self.key_lbx_agv_info].update(["JSON文件未找到"])
        except json.JSONDecodeError:
            self.window[self.key_lbx_agv_info].update(["JSON文件格式错误"])

    # 选择车间布局并展示
    def on_lbx_map_info_event(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_selected_map_info(selected_item)
        DrawmapImg = DrawMapImg(map_id, map_desc, map_x, map_y, obstacles_list)
        img = DrawmapImg.draw()
        map_info = f"车间布局编号：{map_id}；车间布局描述：{map_desc}"
        self.window[self.key_input_agv_to_map].update(value=map_info)
        self.window[self.key_img_show].update(data=ImageTk.PhotoImage(img))
        txt_info = f"目前展示的是车间布局信息\n车间布局编号：{map_id}\n车间布局描述：{map_desc}"
        self.window[self.key_txt_img_info_panel].update(value=txt_info)

    # 获取选中车间布局信息
    def get_selected_map_info(self, selected_item):
        map_id_match = re.search(r'车间布局编号：([^；]+)', selected_item)
        map_id = None
        map_info = None
        if map_id_match:
            map_id = map_id_match.group(1)
        with open('mapInfo.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        for item in data:
            if item["id"] == map_id:
                map_info = item
        map_desc = map_info.get("desc", "None")
        map_x = map_info["x"]
        map_y = map_info["y"]
        map_obstacles = map_info["obstacles"]
        obstacles_parts = map_obstacles.split(';')
        obstacles_list = []
        for part in obstacles_parts:
            # 去除括号并使用 split() 方法将字符串拆分为两个部分，再转换为整数
            obstacle = tuple(map(int, part.strip('()').split(',')))
            obstacles_list.append(obstacle)
        return map_id, map_desc, map_x, map_y, obstacles_list

    # 通过车间布局id获取选中车间布局信息
    def get_map_info_by_id(self, map_id):
        map_info = None
        with open('mapInfo_backup.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        for item in data:
            if item["id"] == map_id:
                map_info = item
        map_desc = map_info.get("desc", "None")
        map_x = map_info["x"]
        map_y = map_info["y"]
        map_obstacles = map_info["obstacles"]
        obstacles_parts = map_obstacles.split(';')
        obstacles_list = []
        for part in obstacles_parts:
            # 去除括号并使用 split() 方法将字符串拆分为两个部分，再转换为整数
            obstacle = tuple(map(int, part.strip('()').split(',')))
            obstacles_list.append(obstacle)
        return map_id, map_desc, map_x, map_y, obstacles_list

    # 选择物料配送车并展示
    def on_lbx_agv_info_event(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list, agv_id, agv_desc, agv_start, agv_end = self.get_selected_agv_info(
            selected_item)
        DrawagvImg = DrawMapImg(agv_id, agv_desc, map_x, map_y, obstacles_list, start=agv_start, end=agv_end,
                                agv_id=agv_id, agv_desc=agv_desc)
        img = DrawagvImg.draw()
        agv_info = f"物料配送车编号：{agv_id}；物料配送车描述：{agv_desc}；所在车间布局id：{map_id}"
        self.window[self.key_input_agv_train_info].update(value=agv_info)
        self.window[self.key_img_show].update(data=ImageTk.PhotoImage(img))
        txt_info = f"目前展示的是物料配送车信息\n物料配送车编号：{agv_id}\n物料配送车描述：{agv_desc}\n所属车间布局编号：{map_id}"
        self.window[self.key_txt_img_info_panel].update(value=txt_info)

    # 获取选中物料配送车信息
    def get_selected_agv_info(self, selected_item):
        agv_id_match = re.search(r'物料配送车编号：([^；]+)', selected_item)
        agv_id = None
        agv_info = None
        if agv_id_match:
            agv_id = int(agv_id_match.group(1))
        with open('agvInfo.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        for item in data:
            if item["id"] == agv_id:
                agv_info = item
        map_id = agv_info.get("map_id")
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_map_info_by_id(map_id)
        agv_desc = agv_info.get("desc", "None")
        agv_start = agv_info["start"]
        agv_end = agv_info["end"]
        return map_id, map_desc, map_x, map_y, obstacles_list, agv_id, agv_desc, agv_start, agv_end

    # 根据id获取物料配送车信息
    def get_agv_info_by_id(self, agv_id):
        with open('agvInfo.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        agv_info = None
        for item in data:
            if item["id"] == agv_id:
                agv_info = item
        map_id = agv_info.get("map_id")
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_map_info_by_id(map_id)
        agv_desc = agv_info.get("desc", "None")
        agv_start = agv_info["start"]
        agv_end = agv_info["end"]
        return map_id, map_desc, map_x, map_y, obstacles_list, agv_id, agv_desc, agv_start, agv_end

    # 删除车间布局
    def on_btn_map_delete_event(self, selected_item):
        map_id_match = re.search(r'车间布局编号：([^；]+)', selected_item)
        map_id = None
        if map_id_match:
            map_id = map_id_match.group(1)
        if map_id is not None:
            confirm = sg.popup_yes_no("确定要删除这个车间布局吗？", icon='icon2.ico')
            if confirm == 'Yes':
                with open('mapInfo.json', 'r', encoding='utf-8') as file:
                    data = json.load(file)
                updated_data = [item for item in data if item.get('id') != map_id]
                with open('mapInfo.json', 'w', encoding='utf-8') as file:
                    json.dump(updated_data, file, ensure_ascii=False, indent=4)
                self.on_btn_map_info_event()
                sg.popup("删除成功", icon='icon2.ico')
            # else:
            #     sg.popup("操作取消")

    # 删除物料配送车
    def on_btn_agv_delete_event(self, selected_item):
        agv_id_match = re.search(r'物料配送车编号：([^；]+)', selected_item)
        agv_id = None
        if agv_id_match:
            agv_id = int(agv_id_match.group(1))
        if agv_id is not None:
            confirm = sg.popup_yes_no("确定要删除这个物料配送车吗？", icon='icon2.ico')
            if confirm == 'Yes':
                with open('agvInfo.json', 'r', encoding='utf-8') as file:
                    data = json.load(file)
                updated_data = [item for item in data if item.get('id') != agv_id]
                with open('agvInfo.json', 'w', encoding='utf-8') as file:
                    json.dump(updated_data, file, ensure_ascii=False, indent=4)
                self.on_btn_agv_info_event()
                sg.popup("删除成功", icon='icon2.ico')
            # else:
            #     sg.popup("操作取消")

    # 更新车间布局
    def on_btn_map_update_envent(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_selected_map_info(selected_item)
        # method=1 代表更新车间布局
        app = GridApp(map_x, map_y, obstacles_list, map_desc, map_id, method=1)
        app.run()

    # 选择物料配送车起点
    def on_btn_agv_start_envent(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_selected_map_info(selected_item)
        # flag=1 代表选择起点 蓝色表示
        start = DrawStartEnd(map_x, map_y, obstacles_list, flag=1)
        if start.draw():
            x, y = start.draw()
            self.window[self.key_input_agv_start].update(f'({x}, {y})')

    # 更新物料配送车起点
    def on_btn_agv_update_start(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list, agv_id, agv_desc, agv_start, agv_end = self.get_selected_agv_info(
            selected_item)
        start = DrawStartEnd(map_x, map_y, obstacles_list, flag=1, init_start_pos=agv_start, init_end_pos=agv_end, start=1)
        x=None
        y=None
        if start.draw():
            x, y = start.draw()
            try:
                with open('agvInfo.json', 'r', encoding='utf-8') as file:
                    data = json.load(file)
                for agv_entry in data:
                    if agv_entry['id'] == agv_id:
                        agv_entry['start'] = [x, y]
                        break
                with open('agvInfo.json', 'w', encoding='utf-8') as file:
                    json.dump(data, file, indent=4, ensure_ascii=False)
                # sg.popup("数据已成功写入 JSON 文件。")
            except Exception as e:
                sg.popup(f"写入 JSON 文件时发生错误: {e}", icon='icon2.ico')


    # 选择物料配送车终点
    def on_btn_agv_end_envent(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_selected_map_info(selected_item)
        # flag=0 代表选择终点 红色表示
        start = DrawStartEnd(map_x, map_y, obstacles_list, flag=0)
        if start.draw():
            x, y = start.draw()
            self.window[self.key_input_agv_end].update(f'({x}, {y})')

    # 更新物料配送车终点
    def on_btn_agv_update_end(self, selected_item):
        map_id, map_desc, map_x, map_y, obstacles_list, agv_id, agv_desc, agv_start, agv_end = self.get_selected_agv_info(
            selected_item)
        start_end_drawer = DrawStartEnd(map_x, map_y, obstacles_list, flag=0, init_start_pos=agv_start,
                                        init_end_pos=agv_end)
        result = start_end_drawer.draw()
        if result is not None:
            x, y = result
            try:
                with open('agvInfo.json', 'r', encoding='utf-8') as file:
                    data = json.load(file)
                for agv_entry in data:
                    if agv_entry['id'] == agv_id:
                        agv_entry['end'] = [x, y]
                        break
                with open('agvInfo.json', 'w', encoding='utf-8') as file:
                    json.dump(data, file, indent=4, ensure_ascii=False)
                # sg.popup("数据已成功写入 JSON 文件。")
            except FileNotFoundError:
                sg.popup("文件未找到，请检查文件路径。", icon='icon2.ico')
            except json.JSONDecodeError as e:
                sg.popup(f"JSON 解码错误: {e}", icon='icon2.ico')
            except Exception as e:
                sg.popup(f"写入 JSON 文件时发生错误: {e}", icon='icon2.ico')

    # 将物料配送车信息保存为json文件,flag=0代表新增  1代表修改起点  2代表修改终点
    def on_btn_agv_add_envent(self, flag, start, end, selected_item, id, desc):
        map_id, map_desc, map_x, map_y, obstacles_list = self.get_selected_map_info(selected_item)
        if start and end:  # 检查输入是否为空
            start = tuple(map(int, start.strip('()').split(',')))
            end = tuple(map(int, end.strip('()').split(',')))
        else:
            sg.popup("请输入有效的起点和终点坐标", icon='icon2.ico')
            return
        if not id or not desc:
            sg.popup("请输入有效的id和描述信息", icon='icon2.ico')
            return
        agv_data = {
            "map_id": map_id,
            "id": id,
            "desc": desc,
            "start": start,
            "end": end,
        }

        file_path = "agvInfo.json"
        if os.path.exists(file_path):
            with open(file_path, "r", encoding='utf-8') as file:
                data = json.load(file)
        else:
            data = []

        if flag == 0:  # 新增物料配送车
            # 检查是否存在相同 id 的物料配送车
            ids = [agv_entry['id'] for agv_entry in data]
            if id in ids:
                sg.popup("物料配送车 id 重复，请选择其他 id。", icon='icon2.ico')
                return
            else:
                data.append(agv_data)

        if flag == 1:  # 更新物料配送车起点
            # 查找要更新的物料配送车
            for agv_entry in data:
                if agv_entry['id'] == id:
                    agv_entry['start'] = start
                    break

        if flag == 2:  # 更新物料配送车终点
            # 查找要更新的物料配送车
            for agv_entry in data:
                if agv_entry['id'] == id:
                    agv_entry['end'] = end
                    break

        # 添加新车间布局或更新车间布局后写入文件
        try:
            with open(file_path, "w", encoding='utf-8') as file:
                json.dump(data, file, indent=4, ensure_ascii=False)
            self.on_btn_agv_info_event()
            sg.popup("数据已成功写入 JSON 文件。", icon='icon2.ico')
        except Exception as e:
            sg.popup(f"写入 JSON 文件时发生错误: {e}", icon='icon2.ico')

    def on_btn_train(self, agvInfo, method, replyBuffer_size, num_episodes, max_timesteps, eps_start, epsilon_end,
                     epsilon_decay,end_reward,punish_obstactles,human_count,reward_start,reward_end ,max_reward,reward_rate
                 ,step_reward_history_length,avg_head_length,diff_history_length):
        agv_id_match = re.search(r'物料配送车编号：([^；]+)', agvInfo)
        map_id_match = re.search(r'所在车间布局id：([^；]+)', agvInfo)
        agv_id = None
        map_id = None
        if agv_id_match and map_id_match:
            agv_id = int(agv_id_match.group(1))
            map_id = int(map_id_match.group(1))
            current_time = datetime.now()
            formatted_time = current_time.strftime("%Y%m%d%H%M")
            model_name = f"agv{agv_id}_map{map_id}_{method}_{formatted_time}"
            map_id, map_desc, map_x, map_y, obstacles_list, agv_id, agv_desc, agv_start, agv_end = self.get_agv_info_by_id(
                agv_id)
            start = np.array(agv_start, dtype=int)
            end = np.array(agv_end, dtype=int)
            train = None
            if method == "HDQN":
                train = train_HDQN(map_x, map_y, obstacles_list, start, end, num_episodes, max_timesteps,
                                   replyBuffer_size,
                                   epsilon_decay, eps_start, epsilon_end, model_name, end_reward, punish_obstactles,
                                   human_count, reward_start, reward_end, max_reward, reward_rate
                                   , step_reward_history_length, avg_head_length, diff_history_length)
            elif method == "DQN":
                train = train_DQN(map_x, map_y, obstacles_list, start, end, num_episodes, max_timesteps,
                                  replyBuffer_size,
                                  epsilon_decay, eps_start, epsilon_end, human_count, model_name, end_reward,
                                  punish_obstactles)
            elif method == "DDQN":
                train = train_DDQN(map_x, map_y, obstacles_list, start, end, num_episodes, max_timesteps,
                                   replyBuffer_size,
                                   epsilon_decay, eps_start, epsilon_end, human_count, model_name, end_reward,
                                   punish_obstactles)
            elif method == "DuelingDQN":
                train = train_Dueling_DQN(map_x, map_y, obstacles_list, start, end, num_episodes, max_timesteps,
                                          replyBuffer_size,
                                          epsilon_decay, eps_start, epsilon_end, human_count, model_name, end_reward,
                                          punish_obstactles)
            train_lambda = lambda stop_event: train.train(stop_event)
            task = WindowCmdTask(train_lambda)
            result = task.start()
            if result:
                self.save_train_as_json(agv_id, map_id, method, replyBuffer_size, num_episodes, max_timesteps, eps_start,
                                    epsilon_end, epsilon_decay, human_count, model_name, end_reward, punish_obstactles,
                                    reward_start, reward_end, max_reward, reward_rate
                                    , step_reward_history_length, avg_head_length, diff_history_length)
        else:
            sg.popup("先选择训练物料配送车", icon='icon2.ico')


    def save_train_as_json(self, agv_id, map_id, method, replyBuffer_size, num_episodes,
                           max_timesteps, eps_start,epsilon_end, epsilon_decay, human_count, model_name,end_reward,punish_obstactles,
                           min_reward_human, max_reward_human, max_reward_episode, stop_reward_rate,
                           avg_stage_length, avg_current_length, diff_length):
        data=None
        if method != "HDQN":
            data = {
                "agv_id": agv_id,
                "map_id": map_id,
                "method": method,
                "end_reward": end_reward,
                "punish_obstactles":punish_obstactles,
                "replyBuffer_size": replyBuffer_size,
                "num_episodes": num_episodes,
                "max_timesteps": max_timesteps,
                "eps_start": eps_start,
                "epsilon_end": epsilon_end,
                "epsilon_decay": epsilon_decay,
                "model_name": model_name
            }
        else:
            data = {
                "agv_id": agv_id,
                "map_id": map_id,
                "method": method,
                "end_reward": end_reward,
                "punish_obstactles": punish_obstactles,
                "replyBuffer_size": replyBuffer_size,
                "num_episodes": num_episodes,
                "max_timesteps": max_timesteps,
                "eps_start": eps_start,
                "epsilon_end": epsilon_end,
                "epsilon_decay": epsilon_decay,
                "human_count": human_count,
                "min_reward_human": min_reward_human,
                "max_reward_human": max_reward_human,
                "max_reward_episode": max_reward_episode,
                "stop_reward_rate": stop_reward_rate,
                "avg_stage_length": avg_stage_length,
                "avg_current_length": avg_current_length,
                "diff_length": diff_length,
                "model_name": model_name
            }

        filename = "modelInfo.json"
        if not os.path.exists(filename):
            with open(filename, 'w') as f:
                json.dump(data, f, indent=4)
        else:
            with open(filename, 'r') as f:
                existing_data = json.load(f)
            data_ext = []
            for data_item in existing_data:
                data_ext.append(data_item)
            data_ext.append(data)
            with open(filename, 'w') as f:
                json.dump(data_ext, f, indent=4)


def main():
    wind = WindowPathPlanning()
    wind.start()


if __name__ == '__main__':
    main()
