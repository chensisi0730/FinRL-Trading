#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用系统级鼠标/键盘事件（点击+剪贴板粘贴）填写 IB Gateway 登录窗口。"""
import json
import os
import re
import subprocess
import sys
import time

import Quartz


def osa(script: str) -> str:
    return subprocess.run(["osascript", "-e", script], capture_output=True, text=True).stdout.strip()


PROC_NAME = "JavaApplicationStub"


def detect_proc_name():
    """IBC 直接拉起的进程叫 java，通过 .app 打开的叫 JavaApplicationStub，自动识别。"""
    global PROC_NAME
    for name in ("JavaApplicationStub", "java"):
        out = osa(f'tell application "System Events" to (name of processes) contains "{name}"')
        if out == "true":
            PROC_NAME = name
            return


def element_pos(desc: str, timeout: float = 90) -> tuple:
    """等待 Java 界面元素就绪后返回其屏幕坐标。"""
    script = (
        'tell application "System Events" to tell process "{proc}" to '
        f'get position of (first UI element of window 1 whose description is "{desc}")'
    ).format(proc=PROC_NAME)
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = osa(script)
        parts = [p.strip() for p in out.split(",")]
        if len(parts) == 2 and parts[0].lstrip("-").isdigit() and parts[1].lstrip("-").isdigit():
            return int(parts[0]), int(parts[1])
        time.sleep(2)
    raise RuntimeError(f"未找到界面元素: {desc}")


def click(x: int, y: int):
    point = Quartz.CGPointMake(x, y)
    for kind in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
        ev = Quartz.CGEventCreateMouseEvent(None, kind, point, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        time.sleep(0.06)


def press_key(virtual_key: int, flags: int = 0, times: int = 1):
    for _ in range(times):
        for down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(None, virtual_key, down)
            if flags:
                Quartz.CGEventSetFlags(ev, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            time.sleep(0.02)


def paste(text: str):
    subprocess.run(["pbcopy"], input=text.encode())
    set_cmd_a = Quartz.kCGEventFlagMaskCommand
    press_key(0, set_cmd_a)   # Cmd+A 全选（不支持也无害）
    time.sleep(0.1)
    press_key(51)             # Delete 清空
    time.sleep(0.1)
    press_key(9, set_cmd_a)   # Cmd+V 粘贴
    time.sleep(0.3)


def fill(desc: str, text: str):
    x, y = element_pos(desc)
    click(x + 40, y + 8)
    time.sleep(0.3)
    press_key(51, times=40)   # 多次退格清空旧内容
    paste(text)


def port_open(port: int = 4002) -> bool:
    import socket
    s = socket.socket()
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def disclaimer_button() -> tuple:
    """返回免责声明弹窗“我理解并接受”按钮的中心坐标，没有弹窗返回 None。"""
    out = osa(
        'tell application "System Events" to tell process "{proc}"\n'.format(proc=PROC_NAME)
        + 'repeat with j from 1 to (count of windows)\n'
        '  if (name of window j) is "警告" then\n'
        '    repeat with i from 1 to 40\n'
        '      try\n'
        '        if (description of UI element i of window j) is "我理解并接受" then\n'
        '          set p to position of UI element i of window j\n'
        '          set sz to size of UI element i of window j\n'
        '          return (item 1 of p) & "," & (item 2 of p) & "," & (item 1 of sz) & "," & (item 2 of sz)\n'
        '        end if\n'
        '      end try\n'
        '    end repeat\n'
        '  end if\n'
        'end repeat\n'
        'return "NONE"\n'
        'end tell'
    )
    nums = re.findall(r"-?\d+", out or "")
    if len(nums) < 4:
        return None
    x, y, w, h = (int(v) for v in nums[:4])
    return x + w // 2, y + h // 2


def main():
    cred_path = os.path.expanduser("~/ibgateway_login.json")
    with open(cred_path) as f:
        cred = json.load(f)
    detect_proc_name()
    osa('tell application "System Events" to tell process "{proc}" to set frontmost to true'.format(proc=PROC_NAME))
    time.sleep(0.8)
    fill("用户名", cred["username"])
    fill("密码", cred["password"])
    bx, by = element_pos("模拟登录")
    click(bx + 20, by + 8)
    print("已填入账号密码并点击登录")

    for _ in range(40):
        if port_open():
            break
        time.sleep(3)
    # 模拟账户登录后需接受免责声明，否则 API 连接会被拒绝
    for _ in range(30):
        pos = disclaimer_button()
        if pos is None:
            time.sleep(2)
            continue
        time.sleep(1)
        click(*pos)
        print("已接受模拟交易免责声明")
        time.sleep(4)


if __name__ == "__main__":
    sys.exit(main())
