"""May chu gia o nha: nhan /$XE/cmd_vel nhu may chu tren lop va ve xe.

Truoc khi thu: dat DOMAIN_ID = 15 trong mobile_robot_dieukhienbanphim.py (tren lop: 58).
Terminal 1: ros2 run my_publisher mo_phong_phim
Terminal 2: ros2 run my_publisher mobile_robot_dieukhienbanphim
Bam vao cua so pygame de giu phim. Cua so nay chi ve xe.
"""
import math
import os
import signal
import time
import tkinter as tk

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float64MultiArray

DOMAIN_ID = 15       # domain o nha, khac 58 de khong lan voi may chu tren lop
os.environ['ROS_DOMAIN_ID'] = str(DOMAIN_ID)

# Mo hinh xe that. Dung trong file nay, khong doc tu file ban phim.
ALPHA = np.array([59.62, 120.38, -59.62, -120.38])
BETA = np.array([30.38, -30.38, -30.38, 30.38])
GAMMA = np.array([-45.0, 45.0, 45.0, -45.0])
R_BANH = 0.0225
L = 0.10085
HE_SO_U = 45.0

ZOOM = 300.0          # pixel / met
RONG, CAO = 900, 640
LUOI = 0.5            # met
DAI_XE, RONG_XE = 0.26, 0.20   # kich thuoc ve (m), chi de hien thi
HET_LENH = 0.25       # s, node ban phim gui 20 Hz; mat ban tin lau hon thi dung


def _lap_J1(alpha, beta, gamma, l):
    alpha, beta, gamma = np.deg2rad(alpha), np.deg2rad(beta), np.deg2rad(gamma)
    return np.array([
        np.sin(alpha + beta + gamma),
        -np.cos(alpha + beta + gamma),
        -l * np.cos(beta + gamma),
    ]).T / np.cos(np.deg2rad(45))


def _lap_J2(r):
    return np.diag([r, r, r, r])


J = np.linalg.inv(_lap_J2(R_BANH)) @ _lap_J1(ALPHA, BETA, GAMMA, L) / HE_SO_U
J_NGHICH = np.linalg.pinv(J)


def ten_trang_thai(vg):
    x, y, th = np.ravel(vg)
    tt = '-'.join(t for v, t in ((x, 'tien'), (-x, 'lui'), (y, 'trai'), (-y, 'phai')) if v > 1e-9)
    xoay = 'xoay trai' if th > 1e-9 else 'xoay phai' if th < -1e-9 else ''
    return ' + '.join(t for t in (tt, xoay) if t) or 'dung'


def vg_tu_u(u):
    """u1..u4 = phi4, phi2, phi1, phi3 -> Vg [vx, vy, w] trong he xe."""
    phi = np.array([u[2], u[1], u[3], u[0]], dtype=float)
    return (J_NGHICH @ phi).reshape(3)


class MoPhong(Node):
    """/$XE/cmd_vel -> tich phan vi tri. Khong doc phim."""

    def __init__(self):
        super().__init__('mo_phong_phim')
        self.xe = os.environ.get('XE', '').strip() or 'xe_that'
        self.topic = '/%s/cmd_vel' % self.xe
        self.create_subscription(Float64MultiArray, self.topic, self.nhan, 10)
        self.u = [0.0] * 4
        self.vg = np.zeros(3)
        self.t_lenh = 0.0
        self.reset()
        self.get_logger().info('Nhan %s (u1..u4). Dieu khien bang mobile_robot_dieukhienbanphim.' % self.topic)

    def reset(self):
        self.x = self.y = self.th = 0.0
        self.vet = [(0.0, 0.0)]

    def nhan(self, m):
        if len(m.data) < 4:
            self.get_logger().warning('cmd_vel can 4 so, nhan %d' % len(m.data))
            return
        self.t_lenh = time.monotonic()
        u = [float(m.data[i]) for i in range(4)]
        if u == self.u:
            return
        self.u = u
        self.vg = vg_tu_u(u)
        self.get_logger().info(
            'u=%+.2f %+.2f %+.2f %+.2f  Vg=%+.3f %+.3f %+.3f  %s' % (
                *u, *self.vg, ten_trang_thai(self.vg)))

    def buoc(self, dt):
        if self.t_lenh and time.monotonic() - self.t_lenh > HET_LENH and any(self.u):
            self.u = [0.0] * 4
            self.vg = np.zeros(3)
            self.get_logger().info('Het lenh, dung')
        vx, vy, w = self.vg
        c, s = math.cos(self.th), math.sin(self.th)
        self.x += (vx * c - vy * s) * dt
        self.y += (vx * s + vy * c) * dt
        self.th += w * dt
        if math.hypot(self.x - self.vet[-1][0], self.y - self.vet[-1][1]) > 0.02:
            self.vet.append((self.x, self.y))
            del self.vet[:-3000]

    def con_lenh(self):
        return bool(self.t_lenh) and time.monotonic() - self.t_lenh <= HET_LENH


class CuaSo:

    def __init__(self, mp):
        self.mp = mp
        self.t_truoc = time.monotonic()
        self.root = tk.Tk()
        self.root.title('Mo phong %s — nhan %s' % (mp.xe, mp.topic))
        self.cv = tk.Canvas(self.root, width=RONG, height=CAO, bg='#1e1e1e', highlightthickness=0)
        self.cv.pack()
        self.root.bind('<KeyPress>', self.nhan)
        self.root.protocol('WM_DELETE_WINDOW', self.root.quit)
        self.root.after(0, self.chay)

    def nhan(self, e):
        k = e.keysym.lower()
        if k == 'escape':
            self.root.quit()
        elif k == 'r':
            self.mp.reset()
        elif k == 'x':
            self.mp.vet = [(self.mp.x, self.mp.y)]

    def man(self, x, y):
        """Toa do the gioi (m) -> pixel, camera bam theo xe, +y huong len tren man hinh."""
        return RONG / 2 + (x - self.mp.x) * ZOOM, CAO / 2 - (y - self.mp.y) * ZOOM

    def xe_sang_man(self, px, py):
        """Diem (px, py) trong he toa do xe (m) -> pixel."""
        c, s = math.cos(self.mp.th), math.sin(self.mp.th)
        return self.man(self.mp.x + px * c - py * s, self.mp.y + px * s + py * c)

    def ve_luoi(self):
        mp = self.mp
        x0 = math.floor((mp.x - RONG / 2 / ZOOM) / LUOI) * LUOI
        y0 = math.floor((mp.y - CAO / 2 / ZOOM) / LUOI) * LUOI
        for i in range(int(RONG / ZOOM / LUOI) + 3):
            gx = x0 + i * LUOI
            px, _ = self.man(gx, 0)
            self.cv.create_line(px, 0, px, CAO, fill='#4a4a4a' if abs(gx) < 1e-9 else '#2e2e2e')
        for j in range(int(CAO / ZOOM / LUOI) + 3):
            gy = y0 + j * LUOI
            _, py = self.man(0, gy)
            self.cv.create_line(0, py, RONG, py, fill='#4a4a4a' if abs(gy) < 1e-9 else '#2e2e2e')

    def ve_xe(self):
        mp = self.mp
        a, b = DAI_XE / 2, RONG_XE / 2
        than = [self.xe_sang_man(px, py) for px, py in ((a, b), (a, -b), (-a, -b), (-a, b))]
        self.cv.create_polygon(*[c for p in than for c in p], fill='#3b6ea5', outline='#9cc4ee', width=2)
        d, t = self.xe_sang_man(0, 0), self.xe_sang_man(a + 0.06, 0)
        self.cv.create_line(*d, *t, fill='#ffd54a', width=3, arrow=tk.LAST)
        phi = [mp.u[2], mp.u[1], mp.u[3], mp.u[0]]
        ten_u = (3, 2, 4, 1)
        for i, al in enumerate(np.deg2rad(ALPHA)):
            v = phi[i]
            mau = '#555555' if abs(v) < 1e-9 else ('#46c46e' if v > 0 else '#e25555')
            c = self.xe_sang_man(L * math.cos(al), L * math.sin(al))
            self.cv.create_oval(c[0] - 7, c[1] - 7, c[0] + 7, c[1] + 7, fill=mau, outline='white')
            self.cv.create_text(c[0], c[1] - 16, text='phi%d/u%d %+.2f' % (i + 1, ten_u[i], v),
                                fill='#cccccc', font=('DejaVu Sans Mono', 8))

    def ve_vet(self):
        mp = self.mp
        if len(mp.vet) > 1:
            pts = [c for p in mp.vet + [(mp.x, mp.y)] for c in self.man(*p)]
            self.cv.create_line(*pts, fill='#f08a4b', width=2)

    def ve_chu(self):
        mp = self.mp
        song = 'dang nhan' if mp.con_lenh() else 'chua co lenh'
        dong = [
            'Topic          : %s   ROS_DOMAIN_ID=%s   %s' % (
                mp.topic, os.environ.get('ROS_DOMAIN_ID', ''), song),
            'Trang thai     : %s' % ten_trang_thai(mp.vg),
            'Vg  x=%+.3f  y=%+.3f  theta=%+.3f' % tuple(mp.vg),
            'u1-u4: %+.2f %+.2f %+.2f %+.2f' % tuple(mp.u),
            'Vi tri: x=%+.2f y=%+.2f huong=%+.0f do' % (mp.x, mp.y, math.degrees(mp.th) % 360),
            'Bam cua so pygame (node ban phim) de giu phim. Cua so nay khong doc W/A/S/D.',
            'R: ve goc   X: xoa vet   Esc: thoat   (luoi 0.5 m)',
        ]
        self.cv.create_text(10, 8, anchor='nw', text='\n'.join(dong), fill='#e6e6e6',
                            font=('DejaVu Sans Mono', 10))

    def chay(self):
        if not rclpy.ok():
            self.root.quit()
            return
        rclpy.spin_once(self.mp, timeout_sec=0.0)
        bay_gio = time.monotonic()
        dt = min(bay_gio - self.t_truoc, 0.1)
        self.t_truoc = bay_gio
        self.mp.buoc(dt)
        self.cv.delete('all')
        self.ve_luoi()
        self.ve_vet()
        self.ve_xe()
        self.ve_chu()
        self.root.after(1000 // 60, self.chay)


def main(args=None):
    if not os.environ.get('DISPLAY'):
        print('Khong co man hinh (DISPLAY). Can chay trong phien do hoa.')
        return
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = MoPhong()
    cua = CuaSo(node)
    signal.signal(signal.SIGINT, lambda *_: cua.root.quit())
    print('Mo phong nghe %s, ROS_DOMAIN_ID=%s.' % (node.topic, os.environ.get('ROS_DOMAIN_ID')))
    print('Terminal khac: ros2 run my_publisher mobile_robot_dieukhienbanphim')
    try:
        cua.root.mainloop()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        print('Da dong mo phong.')


if __name__ == '__main__':
    main()
