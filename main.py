"""全景图-透视图转换器
程序主入口
"""
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui import run_gui

if __name__ == "__main__":
    run_gui()
