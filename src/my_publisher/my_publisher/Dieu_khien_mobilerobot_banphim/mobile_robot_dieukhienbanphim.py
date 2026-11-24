import os
import warnings

import numpy as np
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
warnings.filterwarnings('ignore', message='Your system is avx2 capable')
import pygame
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float64MultiArray

DOMAIN_ID = 60      
os.environ['ROS_DOMAIN_ID'] = str(DOMAIN_ID)

ALPHA = np.array([59.62, 120.38, -59.62, -120.38])   
BETA = np.array([30.38, -30.38, -30.38, 30.38])      #
GAMMA = np.array([-45.0, 45.0, 45.0, -45.0])        
R_BANH = 0.0225      
L = 0.10085          

HZ = 20             
FPS = 100           
MUC_DAU = [100, 25]  
MUC_BUOC = 5        
DAO_XOAY_KHI_LUI = True

def lap_J1(alpha, beta, gamma, l):
    alpha = np.deg2rad(alpha)
        -l * np.cos(beta + gamma),
    ]).T / np.cos(np.deg2rad(45))

def lap_J2(r):
    return np.array([
        [r, 0, 0, 0],
        [0, r, 0, 0],
        [0, 0, r, 0],
        [0, 0, 0, r],
    ])

J1 = lap_J1(ALPHA, BETA, GAMMA, L)
J2 = lap_J2(R_BANH)

def thu_tu_gui(phi):
    return [float(phi[3]), float(phi[1]), float(phi[0]), float(phi[2])]

VX, VY, XOAY = 0, 1, 2
MUC_THANG, MUC_XOAY = 0, 1

PHIM = {'w': (VX, +1), 's': (VX, -1), 'a': (XOAY, +1), 'd': (XOAY, -1)}
PHIM_MUC = {'t': (MUC_THANG, +1), 'f': (MUC_THANG, -1), 'i': (MUC_XOAY, +1), 'j': (MUC_XOAY, -1)}
TEN = (('TIEN', 'LUI'), ('SANG TRAI', 'SANG PHAI'), ('XOAY TRAI', 'XOAY PHAI'))

def huong_tu_phim(giu):
    huong = np.zeros(3)   
    for c in giu:
        truc, chieu = PHIM[c]
        huong[truc] += chieu
    if DAO_XOAY_KHI_LUI and huong[VX] < 0:
        huong[XOAY] = -huong[XOAY]
    return huong

V_MAX = 1.0 / np.abs(np.linalg.inv(J2) @ J1 / 45).max(axis=0)
def xu_ly_toc_do(huong, muc):
    mt, mx = muc[0] / 100.0, muc[1] / 100.0
    vg = huong * V_MAX * np.array([mt, mt, mx])
    phi = np.linalg.inv(J2) @ J1 @ vg / 45
    k = min(1.0, 1.0 / max(np.abs(phi).max(), 1e-12))
    return vg * k, phi * k

def ten_lenh(vg):
    return ' + '.join(t[0] if v > 0 else t[1] for v, t in zip(vg, TEN) if abs(v) > 1e-9) or 'DUNG'

class XeTeleop(Node):

    def __init__(self):
        super().__init__('mobile_robot')
        self.topic = '/%s/cmd_vel' % (os.environ.get('XE', '').strip() or 'xe_that')
        self.pub = self.create_publisher(Float64MultiArray, self.topic, 10)

        self.muc = list(MUC_DAU)                 
        self.giu = set()
        self.vg, self.phi = np.zeros(3), np.zeros(4)
        self.u = [0.0, 0.0, 0.0, 0.0]
        self.dong_cuoi = None
        self.chay = True
        pygame.init()
        self.man = pygame.display.set_mode((640, 175))
        pygame.display.set_caption('mobile_robot')
        self.font = pygame.font.Font(None, 24)
        self.create_timer(1.0 / FPS, self.doc_phim)
        self.create_timer(1.0 / HZ, self.nhip)

    def gui_len(self, u):
        msg = Float64MultiArray()
        msg.data = u
        self.pub.publish(msg)

    def gui(self):
        self.gui_len(self.u)

    def dung(self):
        self.gui_len([0.0, 0.0, 0.0, 0.0])

    def doc_phim(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                self.chay = False
            elif e.type == pygame.KEYDOWN:
                c = e.unicode.lower()
                if c in PHIM_MUC:
                    i, dau = PHIM_MUC[c]
                    self.muc[i] = min(100, max(0, self.muc[i] + dau * MUC_BUOC))
        bam = pygame.key.get_pressed()
        self.giu = {c for c in PHIM if bam[getattr(pygame, 'K_' + c)]}
        self.cap_nhat()

    def cap_nhat(self):
        vg, phi = xu_ly_toc_do(huong_tu_phim(self.giu), self.muc)
        doi = not np.allclose(phi, self.phi)
        self.vg, self.phi, self.u = vg, phi, thu_tu_gui(phi)
        if doi:
            self.gui()
        dong = '%-22s vx=%+.3f vy=%+.3f theta=%+.3f | thang %d%% xoay %d%%' % (
            ten_lenh(vg), *vg, *self.muc)
        if dong != self.dong_cuoi:
            print(dong, flush=True)
            self.dong_cuoi = dong
            self.ve()

    def nhip(self):
        self.gui()
        self.ve()

    def ve(self):
        dong = [
            'Lenh: %s' % ten_lenh(self.vg),
            'vx = %+.3f m/s   vy = %+.3f m/s   theta = %+.3f rad/s' % tuple(self.vg),
            'phi1..phi4 = %s' % '  '.join('%+.2f' % p for p in self.phi),
            'Muc thang (T/F): %d%%     Muc xoay (I/J): %d%%' % tuple(self.muc),
            'W/S tien/lui   A/D xoay',
            'T/F, I/J chinh muc   Esc thoat',
        ]
        self.man.fill((30, 30, 30))
        for i, s in enumerate(dong):
            mau = (255, 213, 74) if i == 0 else (150, 150, 150) if i >= 4 else (230, 230, 230)
            self.man.blit(self.font.render(s, True, mau), (10, 10 + 26 * i))
        pygame.display.flip()


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = XeTeleop()
    try:
        while node.chay:
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        node.dung()
        node.destroy_node()
        rclpy.try_shutdown()
        pygame.quit()
        print('\nDa dung, da gui lenh 0.')

if __name__ == '__main__':
    main()
