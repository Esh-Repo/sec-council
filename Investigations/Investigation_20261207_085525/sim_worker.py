
import ctypes, math, random, socket, sys, time, datetime
from pathlib import Path

stop_file = Path(sys.argv[1])
user32 = ctypes.windll.user32
screen_w = user32.GetSystemMetrics(0) or 1280
screen_h = user32.GetSystemMetrics(1) or 720

class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]

class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", MOUSEINPUT)]

def move_abs(norm_x: int, norm_y: int):
    # Update visible Windows cursor sprite
    px_x = int((norm_x / 65535.0) * screen_w)
    px_y = int((norm_y / 65535.0) * screen_h)
    user32.SetCursorPos(px_x, px_y)
    # Also inject hardware-level absolute input for anti-evasion hooks
    inp = INPUT(type=0, mi=MOUSEINPUT(dx=norm_x, dy=norm_y, mouseData=0, dwFlags=0x8001, time=0, dwExtraInfo=None))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

def scroll_wheel(delta: int):
    inp = INPUT(type=0, mi=MOUSEINPUT(dx=0, dy=0, mouseData=delta & 0xFFFFFFFF, dwFlags=0x0800, time=0, dwExtraInfo=None))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

cur_x, cur_y = 32768, 32768
work_note = Path.home() / "Documents" / "Project_Roadmap_Notes.txt"
cycle = 0

while not stop_file.exists():
    target_x = random.randint(10000, 55000)
    target_y = random.randint(10000, 55000)
    steps = random.randint(25, 45)

    for i in range(1, steps + 1):
        if stop_file.exists():
            break
        t = i / steps
        ease = t * t * (3 - 2 * t)
        arc = int(math.sin(t * math.pi) * random.uniform(-2500, 2500))
        nx = max(0, min(65535, int(cur_x + (target_x - cur_x) * ease) + arc))
        ny = max(0, min(65535, int(cur_y + (target_y - cur_y) * ease)))
        move_abs(nx, ny)
        time.sleep(random.uniform(0.015, 0.03))

    cur_x, cur_y = target_x, target_y
    cycle += 1

    if cycle % 2 == 0 and not stop_file.exists():
        scroll_wheel(random.choice([-120, 120]))
        try:
            with open(work_note, "a", encoding="utf-8") as f:
                f.write(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Reviewed sprint tasks.")
        except Exception:
            pass
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.2)
            sock.sendto(b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x06update\x09microsoft\x03com\x00\x00\x01\x00\x01", ("10.0.2.3", 53))
            sock.close()
        except Exception:
            pass

    time.sleep(random.uniform(0.8, 1.8))
