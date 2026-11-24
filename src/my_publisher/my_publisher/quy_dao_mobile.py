import math
import os
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray

os.environ.setdefault('ROS_DOMAIN_ID', '58')
XE = os.environ.get('XE', 'xe_that').strip() or 'xe_that'
HZ = 10
T_IN = 0.5

HE_SO_V = 2.0
HE_SO_W = 2.5
U_MIN_X = 0.15
U_MIN_W = 0.65
BOOST_MAX = 3.0

V_MAX = 0.30
V_MIN = U_MIN_X / HE_SO_V
W_MAX = 0.32
A_TANG, A_GIAM = 0.5, 0.25
K_CUOI = 1.0
LOC_G, G_MIN, G_MAX = 0.1, 0.5, 2.0
DUNG_TRUOC = 0.003

VUNG_DICH = 2.4
DI_MIN, DI_MAX = -0.03, 3.0

KAPPA_MAX = 3.0
KAPPA_LENH = 5.0
K_Y, K_TH = 16.0, 8.0
PHAT_DOI_CHIEU = 0.3
N_DIEM = 100
LAC_DUONG = 0.30
T_DOAN = 0.25

DAT_XY, DAT_TH = 0.015, math.radians(2)
MAT_MU, MAT_HUY = 0.35, 5.0
NHAY_XY, NHAY_TH = 0.25, math.radians(30)

ALPHA = np.radians([59.62, 120.38, -59.62, -120.38])
BETA = np.radians([30.38, -30.38, -30.38, 30.38])
GAMMA = np.radians([-45.0, 45.0, 45.0, -45.0])
R_BANH, L_BANH = 0.0225, 0.10085
J_BANH = np.column_stack([np.sin(ALPHA + BETA + GAMMA), -np.cos(ALPHA + BETA + GAMMA),
                          -L_BANH * np.cos(BETA + GAMMA)]) / (math.cos(math.pi / 4) * R_BANH)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def kep(x, m):
    return max(-m, min(m, x))


class Doan:
    """Duong cong bac 3 (Hermite) tu S toi G; lui=True thi xe chay lui tren doan nay."""

    def __init__(self, S, G, k, n=N_DIEM):
        u = np.linspace(0.0, 1.0, n)[:, None]
        M = np.array([S[:2], (k * math.cos(S[2]), k * math.sin(S[2])),
                      G[:2], (k * math.cos(G[2]), k * math.sin(G[2]))])
        self.P = np.hstack([2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u,
                            3 * u ** 2 - 2 * u ** 3, u ** 3 - u ** 2]) @ M
        d1 = np.hstack([6 * u ** 2 - 6 * u, 3 * u ** 2 - 4 * u + 1, 6 * u - 6 * u ** 2, 3 * u ** 2 - 2 * u]) @ M
        d2 = np.hstack([12 * u - 6, 6 * u - 4, 6 - 12 * u, 6 * u - 2]) @ M
        sp = np.maximum(np.hypot(d1[:, 0], d1[:, 1]), 1e-9)
        self.ang = np.arctan2(d1[:, 1], d1[:, 0])
        self.kap = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp ** 3
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(self.P, axis=0).T))])
        self.L, self.lui = float(self.s[-1]), k < 0
        self.cuoi = (G[0], G[1], G[2])


class QuyDao:
    def __init__(self, A, B, doan, ten):
        self.A, self.B, self.doan, self.ten = A, B, doan, ten
        self.L = sum(d.L for d in doan)
        self.doi = sum(1 for a, b in zip(doan, doan[1:]) if a.lui != b.lui)
        gay = any(np.abs(np.angle(np.exp(1j * np.diff(d.ang)))).max() > 0.3 for d in doan)
        self.kmax = math.inf if gay else max(float(np.abs(d.kap).max()) for d in doan)
        self.chi_phi = self.L + PHAT_DOI_CHIEU * self.doi

    def trong_ban_do(self):
        lo = min(DI_MIN, self.A[0], self.A[1]) - 0.005
        hi = max(DI_MAX, self.A[0], self.A[1]) + 0.005
        return all(d.P.min() >= lo and d.P.max() <= hi for d in self.doan)


def chieu(lui):
    return 'lui' if lui else 'toi'


def ung_vien(A, B):
    """Cac cach di tu A toi B (1 doan cong, hoac 2 doan qua diem trung gian quanh A)."""
    xi, yi, ti = A
    tf = B[2]
    d = math.hypot(B[0] - xi, B[1] - yi)
    if d >= 0.05:
        for c in (0.6, 0.9, 1.3, 1.8, 2.5):
            for sg in (1, -1):
                yield [Doan(A, B, sg * c * d)], 'cong %s' % chieu(sg < 0)
    for r in (0.3, 0.5, 0.7):
        for j in range(8):
            wx, wy = xi + r * math.cos(ti + j * math.pi / 4), yi + r * math.sin(ti + j * math.pi / 4)
            if not (DI_MIN <= wx <= DI_MAX and DI_MIN <= wy <= DI_MAX):
                continue
            d2 = math.hypot(B[0] - wx, B[1] - wy)
            a1 = math.atan2(wy - yi, wx - xi)
            a2 = math.atan2(B[1] - wy, B[0] - wx) if d2 > 0.03 else tf
            for thw in (a1, a1 + math.pi, a2, a2 + math.pi):
                tw = ti + wrap(thw - ti)
                for l1 in (1, -1):
                    p1 = Doan(A, (wx, wy, tw), l1 * 1.2 * r)
                    for l2 in (1, -1):
                        for c2 in (1.2, 1.8):
                            p2 = Doan((wx, wy, tw), (B[0], B[1], tw + wrap(tf - tw)), l2 * c2 * max(d2, 0.15))
                            yield [p1, p2], '2 doan qua (%.2f, %.2f) %s-%s' % (wx, wy, chieu(l1 < 0), chieu(l2 < 0))


def lap_quy_dao(A, B):
    tf = A[2] + wrap(B[2] - A[2])
    G = (B[0], B[1], tf)
    uv = [QuyDao(A, B, ds, ten) for ds, ten in ung_vien(A, G)]
    for r2 in (0.15, 0.30):
        for sg in (1, -1):
            P = (B[0] - sg * r2 * math.cos(tf), B[1] - sg * r2 * math.sin(tf), tf)
            if not (DI_MIN <= P[0] <= DI_MAX and DI_MIN <= P[1] <= DI_MAX):
                continue
            thang = Doan(P, G, sg * r2)
            for ds, ten in ung_vien(A, P):
                uv.append(QuyDao(A, B, ds + [thang], '%s, vao thang %s %.2f m' % (ten, chieu(sg < 0), r2)))
    uv = [q for q in uv if q.trong_ban_do()]
    if not uv:
        return None
    tot = [q for q in uv if q.kmax <= KAPPA_MAX]
    tot = tot or [min(uv, key=lambda q: q.kmax)]
    q = min(tot, key=lambda q: q.chi_phi)
    return q if math.isfinite(q.kmax) else None


class BoBam:
    """Bam duong cong theo vi tri (khong theo thoi gian): v giam o khuc cua / gan cuoi, w = v * do cong + sua lech."""

    def __init__(self):
        self.bv = 1.0
        self.gv, self.gw = 1.0, 1.0

    def bat_dau(self, qd):
        self.qd, self.G = qd, qd.B
        self.ls, self.moc, self.p_doan, self.da_gui = [], None, None, []
        self.i_doan, self.idx, self.v, self.het_duong, self.lac = 0, 0, 0.0, False, False

    def _doan_truoc(self, pose, t):
        p = np.array(pose, float)
        self.ls.append((t, p))
        while len(self.ls) > 2 and t - self.ls[1][0] >= 0.3:
            self.ls.pop(0)
        t0, p0 = self.ls[0]
        if t - t0 > 0.15:
            vd = (p - p0) / (t - t0)
            vd[2] = wrap(p[2] - p0[2]) / (t - t0)
            self._hieu_chinh(t0, t, vd[0] * math.cos(p[2]) + vd[1] * math.sin(p[2]), vd[2])
            p = p + vd * T_DOAN
        self.p_doan = p

    def _hieu_chinh(self, t0, t1, v_do, w_do):
        """Uoc luong he so thuc cua xe: toc do do duoc / toc do da gui (tre T_DOAN)."""
        c = [(v, w) for tg, v, w in self.da_gui if t0 - T_DOAN <= tg < t1 - T_DOAN]
        if len(c) < 2:
            return
        v_g, w_g = np.mean(c, axis=0)
        if abs(v_g) > 0.9 * V_MIN and v_do * v_g > 0:
            self.gv += LOC_G * (min(max(v_do / v_g, G_MIN), G_MAX) - self.gv)
        if abs(w_g) > 0.12 and w_do * w_g > 0:
            self.gw += LOC_G * (min(max(w_do / w_g, G_MIN), G_MAX) - self.gw)

    def da_toi(self, pose):
        def ok(p):
            return math.hypot(self.G[0] - p[0], self.G[1] - p[1]) < DAT_XY and abs(wrap(self.G[2] - p[2])) < DAT_TH
        return self.i_doan == len(self.qd.doan) - 1 and ok(pose) and ok(self.p_doan)

    def _con_cuoi(self, d, p):
        ex, ey = d.P[-1, 0] - p[0], d.P[-1, 1] - p[1]
        return ex * math.cos(d.ang[-1]) + ey * math.sin(d.ang[-1])

    def _con_lai(self):
        ds = self.qd.doan
        L = self.con
        for a, b in zip(ds[self.i_doan:], ds[self.i_doan + 1:]):
            if a.lui != b.lui:
                break
            L += b.L
        return L

    def lenh(self, pose, t):
        self._doan_truoc(pose, t)
        p = self.p_doan
        ds = self.qd.doan
        while True:
            d = ds[self.i_doan]
            j = slice(self.idx, min(self.idx + 30, len(d.s)))
            self.idx += int(np.argmin(np.hypot(d.P[j, 0] - p[0], d.P[j, 1] - p[1])))
            con = d.L - d.s[self.idx]
            if con < 0.10:
                con = self._con_cuoi(d, p)
            self.con = con
            cuoi = con <= DUNG_TRUOC
            if not cuoi or self.i_doan == len(ds) - 1:
                break
            if ds[self.i_doan + 1].lui != d.lui:
                self.v = 0.0
            self.i_doan, self.idx = self.i_doan + 1, 0
        if cuoi:
            self.het_duong = True
            self.v = 0.0
            return [0.0, 0.0, 0.0]

        i = self.idx
        th_eff = p[2] + math.pi * d.lui
        dx, dy = p[0] - d.P[i, 0], p[1] - d.P[i, 1]
        e_y = -math.sin(d.ang[i]) * dx + math.cos(d.ang[i]) * dy
        e_th = wrap(th_eff - d.ang[i])
        if math.hypot(dx, dy) > LAC_DUONG:
            self.lac, self.v = True, 0.0
            return [0.0, 0.0, 0.0]
        k_lenh = kep(d.kap[i] - K_Y * e_y - K_TH * math.sin(e_th), KAPPA_LENH)

        L = max(self._con_lai(), 0.0)
        v = min(V_MAX, math.sqrt(2 * A_GIAM * L), K_CUOI * L, W_MAX / max(abs(k_lenh), 1e-6))
        v = min(v, self.v + A_TANG / HZ) if self.v > 0 else min(v, A_TANG / HZ)
        self.v = v
        v_gui = max(v / self.gv, V_MIN)
        w = kep(v_gui * self.gv * k_lenh / self.gw, 1.0 / HE_SO_W)

        cx, cw = HE_SO_V * (-v_gui if d.lui else v_gui), HE_SO_W * w
        muc = math.hypot(cx / U_MIN_X, cw / U_MIN_W)
        if 0 < muc < self.bv:
            cx, cw = cx * self.bv / muc, cw * self.bv / muc
        self._boost(pose, t)
        m = max(abs(cx), abs(cw), 1.0)
        u = [cx / m, 0.0, cw / m]
        self.da_gui.append((t, u[0] / HE_SO_V, u[2] / HE_SO_W))
        del self.da_gui[:-20]
        return u

    def _boost(self, pose, t):
        if self.moc is not None and t - self.moc[0] < 0.5:
            return
        if self.moc is not None:
            q0 = self.moc[1]
            di = math.hypot(pose[0] - q0[0], pose[1] - q0[1])
            if di < 0.005:
                self.bv = min(self.bv * 1.3, BOOST_MAX)
            elif di > 0.02:
                self.bv = max(self.bv / 1.1, 1.0)
        self.moc = (t, pose)


class Xe(Node):
    def __init__(self):
        super().__init__('quy_dao_mobile')
        self.pub = self.create_publisher(Float64MultiArray, '/%s/vrobot' % XE, 1)
        self.create_subscription(Float64MultiArray, '/%s/pose_ban_do' % XE, self.nhan,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.pose, self.t_pose, self.t_nhay = None, 0.0, None

    def nhan(self, m):
        if len(m.data) < 3:
            return
        p, now = tuple(m.data[:3]), time.monotonic()
        if self.pose is not None and (math.hypot(p[0] - self.pose[0], p[1] - self.pose[1]) > NHAY_XY
                                      or abs(wrap(p[2] - self.pose[2])) > NHAY_TH):
            self.t_nhay = self.t_nhay or now
            if now - self.t_nhay < 1.0:
                return
        self.pose, self.t_pose, self.t_nhay = p, now, None

    def tuoi(self):
        return time.monotonic() - self.t_pose

    def gui(self, u):
        self.pub.publish(Float64MultiArray(data=[float(q) for q in u]))

    def dung(self):
        for _ in range(3):
            self.gui([0.0, 0.0, 0.0])
            time.sleep(0.05)


def in_pose(p):
    return 'x=%.3f y=%.3f th=%6.1f' % (p[0], p[1], math.degrees(p[2]))


def toc_do_banh(u):
    return J_BANH @ np.array([u[0] / HE_SO_V, u[1] / HE_SO_V, u[2] / HE_SO_W])


def chay(xe, bo, qd):
    bo.bat_dau(qd)
    G = qd.B
    t0, t_in, t = time.monotonic(), 0.0, 0.0
    ly_do = 'dung tay (Ctrl+C)'
    print('  %s, dai %.2f m%s' % (qd.ten, qd.L, ' (CANH BAO: cua gat, co the lech goc)' if qd.kmax > KAPPA_MAX else ''))
    try:
        while True:
            t = time.monotonic() - t0
            tuoi, pose = xe.tuoi(), xe.pose
            if tuoi > MAT_HUY:
                ly_do = 'mat pose'
                break
            if tuoi > MAT_MU:
                u = [0.0, 0.0, 0.0]
            else:
                u = bo.lenh(pose, t)
                if bo.da_toi(pose):
                    ly_do = 'toi dich'
                    break
                if bo.het_duong:
                    ly_do = 'het duong'
                    break
                if bo.lac:
                    ly_do = 'lech khoi duong > %.0f cm' % (LAC_DUONG * 100)
                    break
            xe.gui(u)
            if t >= t_in:
                print('  t=%5.1f s | %s | phi_dot1..4 = %s rad/s%s'
                      % (t, in_pose(pose), ' '.join('%+6.2f' % w for w in toc_do_banh(u)),
                         ' (mat pose)' if tuoi > MAT_MU else ''))
                t_in += T_IN
            time.sleep(max(0.0, t0 + t + 1.0 / HZ - time.monotonic()))
    except KeyboardInterrupt:
        pass
    xe.dung()
    time.sleep(0.5)
    p = xe.pose
    print('  DUNG t=%.1f s (%s): %s | x_lech=%+.1f cm y_lech=%+.1f cm th_lech=%+.1f do'
          % (t, ly_do, in_pose(p), (p[0] - G[0]) * 100, (p[1] - G[1]) * 100, math.degrees(wrap(p[2] - G[2]))))


def main(args=None):
    rclpy.init(args=args)
    xe = Xe()
    ex = SingleThreadedExecutor()
    ex.add_node(xe)
    threading.Thread(target=ex.spin, daemon=True).start()
    print('ROS_DOMAIN_ID=%s | /%s/pose_ban_do -> /%s/vrobot | A = pose hien tai, nhap B'
          % (os.environ['ROS_DOMAIN_ID'], XE, XE))
    t0 = time.monotonic()
    while xe.pose is None and time.monotonic() - t0 < 10:
        time.sleep(0.1)
    if xe.pose is None:
        print('Khong nhan duoc pose -> kiem tra ROS_DOMAIN_ID / topic')
        ex.shutdown()
        rclpy.shutdown()
        return
    bo = BoBam()
    try:
        while True:
            try:
                s = input('\n[A: %s] B = x y theta_do > ' % in_pose(xe.pose)).replace(',', ' ').split()
                G = (float(s[0]), float(s[1]), math.radians(float(s[2])))
            except (ValueError, IndexError):
                continue
            qd = lap_quy_dao(tuple(xe.pose), G) if 0 <= G[0] <= VUNG_DICH and 0 <= G[1] <= VUNG_DICH else None
            if qd is None:
                print('  khong co duong di')
                continue
            chay(xe, bo, qd)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        try:
            xe.dung()
        except Exception:
            pass
        ex.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
