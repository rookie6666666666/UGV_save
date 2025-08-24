import sys
import threading
import time
import PySimpleGUI as sg


"""
自定义控制台：将控制台输出重定向到界面上
"""
class WindowCmdTask:
    def __init__(self, cmd_task):
        assert callable(cmd_task), f"对象不可执行：{cmd_task}"
        self.cmd_task = cmd_task

        self.old_stdout, self.old_stderr = sys.stdout, sys.stderr

        self.key_multiline_cmd = 'key_multiline_cmd'
        self.key_task_start = 'key_task_start'
        self.key_task_done = 'key_task_done'
        self.key_txt_task_status = 'key_txt_task_status'
        self.key_btn_stop_task = 'key_btn_stop_task'

        multiline_cmd = sg.Multiline("", key=self.key_multiline_cmd, reroute_stdout=True, reroute_stderr=True, size=(100, 30), autoscroll=True)
        txt_task_status = sg.Text("", key=self.key_txt_task_status)
        btn_stop_task = sg.Button("终止训练", key=self.key_btn_stop_task, enable_events=True)

        layout = [
            [txt_task_status],
            [multiline_cmd],
            [btn_stop_task]
        ]

        self.window = sg.Window('自定义控制台', layout=layout, modal=True, finalize=True)
        self.window.set_icon('icon2.ico')
        # 初始化终止事件
        self.stop_event =threading.Event()

    def start(self):

        def _start_train_in_worker_thread():
            self.window.write_event_value(self.key_task_start, True)
            _result = self.cmd_task(self.stop_event)
            self.window.write_event_value(self.key_task_done, _result)

        self.worker_thread = threading.Thread(target=_start_train_in_worker_thread)
        self.worker_thread.start()

        result = False
        # 事件循环
        while True:
            event, values = self.window.read()
            if event == "退出" or event == sg.WIN_CLOSED:
                self.stop_task()
                break
            elif event == self.key_task_start:
                self.window[self.key_txt_task_status].update("任务进行中")
            elif event == self.key_task_done:
                result = values[event]
                self.window[self.key_txt_task_status].update("任务结束")
            elif event == self.key_btn_stop_task:
                self.stop_task()

        # 恢复标准输出流和标准错误流
        sys.stdout, sys.stderr = self.old_stdout, self.old_stderr
        # 退出窗口
        self.window.close()

        return result

    def stop_task(self):
        self.stop_event.set()# 设置终止事件标志
        print("训练终止")

