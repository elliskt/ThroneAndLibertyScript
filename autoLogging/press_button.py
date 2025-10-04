import keyboard
import time

def press_f(delay: float = 0.1):
    """
    模擬按下 F 鍵
    :param delay: 按住時間 (秒)
    """
    keyboard.press("f")
    time.sleep(delay)
    keyboard.release("f")

def press_arrow_right(delay: float = 0.2):
    """
    模擬按下 右方向鍵
    :param delay: 按住時間 (秒)
    """
    keyboard.press("right")
    time.sleep(delay)
    keyboard.release("right")
