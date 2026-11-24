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
LOG_CHI_TIET = os.environ.get('LOG_CHI_TIET', '').strip().lower() in ('1', 'true', 'yes')
HZ = 10
T_IN = 0.5

HE_SO_V = 2.0
HE_SO_W = 2.5
U_MIN_X = 0.15
U_MIN_W = 0.65
BOOST_MAX = 3.0

V_MAX = 0.30
V_MIN = U_MIN_X / HE_SO_V
VTB_MIN = 1.4 * V_MIN   # v_tb toi thieu de xe chay lien tuc (thuc te xe cham nhat ~0.1 m/s), duoi muc nay thi doi quy dao dai hon
W_MAX = 0.32
A_TANG, A_GIAM = 0.5, 0.25
K_CUOI = 1.0
LOC_G, G_MIN, G_MAX = 0.1, 0.5, 2.0
DUNG_TRUOC = 0.003

VUNG_DICH = 2.4
DI_MIN, DI_MAX = -0.03, 3.0
LE_A = 0.6   # le an toan quanh A khi A nam ngoai/sat bien ban do

KAPPA_MAX = 3.0
KAPPA_LENH = 5.0
K_Y, K_TH = 16.0, 8.0
PHAT_DOI_CHIEU = 0.3
N_DIEM = 100
LAC_DUONG = 0.30
T_DOAN = 0.25

DAT_XY, DAT_TH = 0.015, math.radians(2)
TRE_CHO_PHEP = 5.0   # tran thoi gian tinh chinh sau T (khong phai muc tieu): tinh chinh de sai so nho nhat, dung som neu da dat nguong chinh xac
TINH_XY, TINH_TH = 0.03, math.radians(5)          # nghiem thu (gioi han de bai: 5 cm, 10 do)
TINH_XY_VAO, TINH_TH_VAO = 0.015, math.radians(2)  # duoi muc nay thi khong chinh nua
MAT_MU, MAT_HUY = 0.35, 5.0
MAT_GIU = 1.0    # pose tre <= MAT_GIU: giu lenh cu (khong dung giat), qua nguong moi dung
CHO_XA = 0.06    # dung cho khi xe som hon moc > 6 cm (chi khi toc do moc < V_MIN)
NHAY_XY, NHAY_TH = 0.25, math.radians(30)

DU_TRU = 0.85
K_S = 1.5
K_I, EI_MAX = 0.5, 0.1   # tich phan sai lech s: toi da dong gop K_I*EI_MAX = 0.05 m/s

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
        lo, hi = gioi_han(self.A)
        return all(d.P.min() >= lo and d.P.max() <= hi for d in self.doan)


def gioi_han(A):
    """Vung cho phep: ban do + le LE_A quanh A (A co the nam ngoai ban do, duong cong can vuot ra mot chut)."""
    return min(DI_MIN, A[0] - LE_A, A[1] - LE_A), max(DI_MAX, A[0] + LE_A, A[1] + LE_A)


def chieu(lui):
    return 'lui' if lui else 'toi'


def ung_vien(A, B):
    """Cac cach di tu A toi B (1 doan cong, hoac 2 doan qua diem trung gian quanh A)."""
    xi, yi, ti = A
    tf = B[2]
    lo, hi = gioi_han(A)
    d = math.hypot(B[0] - xi, B[1] - yi)
    if d >= 0.05:
        for c in (0.6, 0.9, 1.3, 1.8, 2.5):
            for sg in (1, -1):
                yield [Doan(A, B, sg * c * d)], 'cong %s' % chieu(sg < 0)
    for r in (0.3, 0.5, 0.7):
        for j in range(8):
            wx, wy = xi + r * math.cos(ti + j * math.pi / 4), yi + r * math.sin(ti + j * math.pi / 4)
            if not (lo <= wx <= hi and lo <= wy <= hi):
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


def lap_quy_dao(A, B, T=None):
    """Chon quy dao ngan nhat; neu co T thi chi nhan quy dao du dai de v_tb >= VTB_MIN (khong phai cau gio)."""
    ds = danh_sach(A, B)
    if not ds or T is None:
        return min(ds, key=lambda q: q.chi_phi) if ds else None
    ds.sort(key=lambda q: q.chi_phi)
    if T < LichTrinh(ds[0]).T_min:
        return quy_dao_nhanh(ds, T)
    vua = [q for q in ds if q.L >= VTB_MIN * T and LichTrinh(q).T_min <= T]
    if vua:
        return vua[0]
    # duong thuong khong du dai: sinh duong luon cung chieu qua 2 diem trung gian (khong doi chieu, khong dung)
    dai = danh_sach_dai(A, B, VTB_MIN * T)
    vua = [q for q in dai if q.L >= VTB_MIN * T and LichTrinh(q).T_min <= T]
    if vua:
        return min(vua, key=lambda q: (q.L, q.kmax))
    kha = [q for q in ds + dai if LichTrinh(q).T_min <= T]
    return max(kha, key=lambda q: q.L) if kha else None


def quy_dao_nhanh(ds, T):
    """T nho hon T_min cua duong ngan nhat: chon duong ngan nhat van di kip T; neu khong co thi duong co T_min nho nhat.
    Can duoi T_min >= L / (DU_TRU * V_MAX) de bo som cac ung vien khong the thang."""
    can = sorted(((q.L / (DU_TRU * V_MAX), q) for q in ds), key=lambda x: x[0])
    tot, tm_tot = None, math.inf
    kha = []
    for lb, q in can:
        if lb >= tm_tot and lb > T:
            break
        tm = LichTrinh(q).T_min
        if tm <= T:
            kha.append(q)
        if tm < tm_tot:
            tot, tm_tot = q, tm
    if kha:
        return min(kha, key=lambda q: (q.kmax > KAPPA_MAX, q.chi_phi))
    return tot


def danh_sach_dai(A, B, L_can):
    """Duong tron cung chieu (toi het hoac lui het) A -> W1 -> W2 -> B, G1 lien tuc, de keo dai quang duong."""
    lo, hi = gioi_han(A)
    tf = A[2] + wrap(B[2] - A[2])
    luoi = [(x, y) for x in np.arange(0.2, 2.9, 0.4) for y in np.arange(0.2, 2.9, 0.4)
            if lo <= x <= hi and lo <= y <= hi]
    ra = []
    for sg in (1, -1):
        off = math.pi if sg < 0 else 0.0
        for W1 in luoi:
            a1 = math.hypot(W1[0] - A[0], W1[1] - A[1])
            if a1 < 0.3:
                continue
            for W2 in luoi:
                a2 = math.hypot(W2[0] - W1[0], W2[1] - W1[1])
                a3 = math.hypot(B[0] - W2[0], B[1] - W2[1])
                if a2 < 0.3 or a3 < 0.3 or a1 + a2 + a3 < L_can * 0.9 or a1 + a2 + a3 > L_can * 1.8:
                    continue
                u1 = ((W1[0] - A[0]) / a1, (W1[1] - A[1]) / a1)
                u2 = ((W2[0] - W1[0]) / a2, (W2[1] - W1[1]) / a2)
                u3 = ((B[0] - W2[0]) / a3, (B[1] - W2[1]) / a3)
                b1 = (u1[0] + u2[0], u1[1] + u2[1])
                b2 = (u2[0] + u3[0], u2[1] + u3[1])
                if math.hypot(*b1) < 0.4 or math.hypot(*b2) < 0.4:
                    continue
                h1 = math.atan2(b1[1], b1[0]) + off
                h2 = math.atan2(b2[1], b2[0]) + off
                ds = [Doan(A, (W1[0], W1[1], h1), sg * 1.2 * a1),
                      Doan((W1[0], W1[1], h1), (W2[0], W2[1], h2), sg * 1.2 * a2),
                      Doan((W2[0], W2[1], h2), (B[0], B[1], tf), sg * 1.2 * a3)]
                ra.append(QuyDao(A, B, ds, '3 doan lien tuc %s qua (%.1f, %.1f) (%.1f, %.1f)'
                                 % (chieu(sg < 0), W1[0], W1[1], W2[0], W2[1])))
    ra = [q for q in ra if q.kmax <= KAPPA_MAX and q.trong_ban_do()]
    return ra


def danh_sach(A, B):
    tf = A[2] + wrap(B[2] - A[2])
    G = (B[0], B[1], tf)
    uv = [QuyDao(A, B, ds, ten) for ds, ten in ung_vien(A, G)]
    for r2 in (0.15, 0.30):
        for sg in (1, -1):
            P = (B[0] - sg * r2 * math.cos(tf), B[1] - sg * r2 * math.sin(tf), tf)
            if not (DI_MIN - LE_A <= P[0] <= DI_MAX and DI_MIN - LE_A <= P[1] <= DI_MAX):
                continue
            thang = Doan(P, G, sg * r2)
            for ds, ten in ung_vien(A, P):
                uv.append(QuyDao(A, B, ds + [thang], '%s, vao thang %s %.2f m' % (ten, chieu(sg < 0), r2)))
    uv = [q for q in uv if q.trong_ban_do()]
    if not uv:
        return []
    tot = [q for q in uv if q.kmax <= KAPPA_MAX]
    tot = tot or [min(uv, key=lambda q: q.kmax)]
    return [q for q in tot if math.isfinite(q.kmax)]


class LichTrinh:
    """s(t) tren duong: profile nhanh nhat (V_MAX, W_MAX/|k|, A_TANG, A_GIAM), keo gian cho dung T."""

    def __init__(self, qd, T=None):
        ds_ = qd.doan
        self.off = np.concatenate([[0.0], np.cumsum([d.L for d in ds_])[:-1]])
        s = np.concatenate([o + d.s for o, d in zip(self.off, ds_)])
        k = np.concatenate([np.abs(d.kap) for d in ds_])

        dung = np.zeros(len(s), bool)
        dung[[0, -1]] = True
        for o, a_, b_ in zip(self.off[1:], ds_, ds_[1:]):
            if a_.lui != b_.lui:
                dung[np.isclose(s, o)] = True

        s_dung = np.empty(len(s))
        nxt = s[-1]
        for i in range(len(s) - 1, -1, -1):
            if dung[i]:
                nxt = s[i]
            s_dung[i] = nxt

        v0 = np.minimum(DU_TRU * V_MAX, DU_TRU * W_MAX / np.maximum(k, 1e-6))
        v0 = np.minimum(v0, np.maximum(K_CUOI * (s_dung - s), V_MIN))
        h = np.diff(s)

        def profile(cap):
            v = np.minimum(v0, cap)
            v[dung] = 0.0
            for i in range(len(s) - 1):
                v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * DU_TRU * A_TANG * h[i]))
            for i in range(len(s) - 2, -1, -1):
                v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * DU_TRU * A_GIAM * h[i]))
            dt = np.where(h > 0, 2 * h / np.maximum(v[:-1] + v[1:], 1e-9), 0.0)
            return v, np.concatenate([[0.0], np.cumsum(dt)])

        v, t = profile(np.inf)
        self.T_min = float(t[-1])
        self.T = max(T, self.T_min) if T else self.T_min
        if T and T > self.T_min:
            # tran toc do dong deu (khong bao gio duoi V_MIN) sao cho tong thoi gian = T
            lo, hi = V_MIN, DU_TRU * V_MAX
            v_c, t_c = profile(lo)
            if t_c[-1] <= T:
                v, t = v_c, t_c   # T dai hon kha nang cham nhat: chay cham nhat
            else:
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    v_m, t_m = profile(mid)
                    if t_m[-1] > T:
                        lo = mid
                    else:
                        hi = mid
                v, t = profile(hi)
        self.t, self.s, self.v = t, s, v
        self.L = float(s[-1])

    def tai(self, t):
        return float(np.interp(t, self.t, self.s)), float(np.interp(t, self.t, self.v))


class BoBam:
    """Bam duong cong (co the lui) theo moc thoi gian: v = v_ref(t) + K_S * (s_ref(t) - s), som thi dung cho; w = v * do cong + sua lech."""

    def __init__(self):
        self.bv = 1.0
        self.gv, self.gw = 1.0, 1.0

    def bat_dau(self, qd, lt):
        self.qd, self.G, self.lt = qd, qd.B, lt
        self.ls, self.moc, self.p_doan, self.da_gui = [], None, None, []
        self.i_doan, self.idx, self.v, self.het_duong, self.lac = 0, 0, 0.0, False, False
        self.s_now, self.s_ref, self.cho, self.ei = 0.0, 0.0, False, 0.0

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

    def _ghi(self, t, u):
        self.da_gui.append((t, u[0] / HE_SO_V, u[2] / HE_SO_W))
        del self.da_gui[:-20]
        return u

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
        dx, dy = p[0] - d.P[i, 0], p[1] - d.P[i, 1]
        e_y = -math.sin(d.ang[i]) * dx + math.cos(d.ang[i]) * dy
        th_eff = p[2] + math.pi * d.lui
        e_th = wrap(th_eff - d.ang[i])
        if math.hypot(dx, dy) > LAC_DUONG:
            self.lac, self.v = True, 0.0
            return [0.0, 0.0, 0.0]
        k_lenh = kep(d.kap[i] - K_Y * e_y - K_TH * math.sin(e_th), KAPPA_LENH)

        self.s_now = self.lt.off[self.i_doan] + d.L - self.con
        self.s_ref, v_ref = self.lt.tai(t + T_DOAN)
        L = max(self._con_lai(), 0.0)
        e_s = self.s_ref - self.s_now
        self.ei = kep(self.ei + e_s / HZ, EI_MAX)   # tich phan: khu lech thoi gian ton du (xe cham/nhanh deu)
        v = v_ref + K_S * e_s + K_I * self.ei
        # Chay lien tuc, khong dung giua duong: chi giam toc do, san V_MIN toi khi ve dich
        v = min(max(v, V_MIN), V_MAX, W_MAX / max(abs(k_lenh), 1e-6))
        self.cho = False
        v = min(v, max(self.v + A_TANG / HZ, V_MIN))
        self.v = v
        v_gui = max(v / self.gv, V_MIN)
        w = kep(v_gui * self.gv * k_lenh / self.gw, 1.0 / HE_SO_W)

        cx, cw = HE_SO_V * (-v_gui if d.lui else v_gui), HE_SO_W * w
        muc = math.hypot(cx / U_MIN_X, cw / U_MIN_W)
        if 0 < muc < self.bv:
            cx, cw = cx * self.bv / muc, cw * self.bv / muc
        self._boost(pose, t)
        m = max(abs(cx), abs(cw), 1.0)
        return self._ghi(t, [cx / m, 0.0, cw / m])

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
        super().__init__('quy_dao_mobile_thoi_gian')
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
    return 'x=%6.3f y=%6.3f th=%6.1f' % (p[0], p[1], math.degrees(p[2]))


def _co_baocao(*nhan):
    return ' '.join('[%s]' % n for n in nhan if n)


def log_tien_do(t, lt, pose, bo, tuoi, u):
    pct = 100.0 * t / lt.T if lt.T > 0 else 0.0
    lech_cm = (bo.s_ref - bo.s_now) * 100
    fl = _co_baocao('CHO' if bo.cho else '', 'mat pose' if tuoi > MAT_MU else '')
    dong = '  | %5.1f / %5.1f s | %3.0f%% T | %s | lech moc %+5.1f cm%s' % (
        t, lt.T, pct, in_pose(pose), lech_cm, ('  ' + fl) if fl else '')
    if LOG_CHI_TIET:
        dong += ' | s=%.3f s_ref=%.3f | banh %s' % (
            bo.s_now, bo.s_ref, ' '.join('%+.2f' % w for w in toc_do_banh(u)))
    print(dong)


def toc_do_banh(u):
    return J_BANH @ np.array([u[0] / HE_SO_V, u[1] / HE_SO_V, u[2] / HE_SO_W])


def sai_lech(p, G):
    dx, dy = G[0] - p[0], G[1] - p[1]
    return (math.cos(p[2]) * dx + math.sin(p[2]) * dy,
            -math.sin(p[2]) * dx + math.cos(p[2]) * dy, wrap(G[2] - p[2]))


def tinh_chinh(xe, G, t0, t_max):
    """Het duong ma chua dat sai so cho phep -> tinh chinh x, y, theta (di ngang duoc), uu tien do chinh xac; toi da t_max."""
    xe.dung()
    time.sleep(0.6)
    t_in, n = 0.0, 0
    while True:
        t = time.monotonic() - t0
        p = xe.pose
        bx, by, eth = sai_lech(p, G)
        d = math.hypot(bx, by)
        if d <= TINH_XY_VAO and abs(eth) <= TINH_TH_VAO:
            return t, 'toi dich (tinh chinh, sai so nho nhat)'
        if t > t_max:
            if d < TINH_XY and abs(eth) < TINH_TH:
                return t, 'het gio T+%.0f s, sai so %.1f cm %.1f do (dat nghiem thu)' % (TRE_CHO_PHEP, d * 100, math.degrees(abs(eth)))
            return t, 'het gio cho phep T+%.0f s, chua dat sai so' % TRE_CHO_PHEP
        if t_in == 0.0 or t >= t_in:
            if t_in == 0.0:
                print('  >>> TINH CHINH | sai so hien tai %.1f cm, %.1f do (nghiem thu <= %.0f cm, %.0f do)'
                      % (d * 100, math.degrees(abs(eth)), TINH_XY * 100, math.degrees(TINH_TH)))
            dong = '  | tinh chinh %5.1f s | %s | lech dich %+.1f cm, %+5.1f do' % (
                t, in_pose(p), d * 100, math.degrees(eth))
            if LOG_CHI_TIET:
                dong += ' | dx=%+.1f dy=%+.1f' % (bx * 100, by * 100)
            print(dong)
            t_in = (t_in or t) + T_IN
        u = [0.0, 0.0, 0.0]
        if n % 4 == 0 and xe.tuoi() <= MAT_MU:   # xung ngan, doi pose on dinh roi do lai
            vx = vy = w = 0.0
            if d > TINH_XY_VAO:
                v = min(max(2.0 * d, V_MIN), 0.12)
                vx, vy = v * bx / d, v * by / d
            if abs(eth) > TINH_TH_VAO:
                w = math.copysign(min(max(2.0 * abs(eth), U_MIN_W / HE_SO_W + 0.02), 0.35), eth)
            cx, cy, cw = HE_SO_V * vx, HE_SO_V * vy, HE_SO_W * w
            m = max(abs(cx), abs(cy), abs(cw), 1.0)
            u = [cx / m, cy / m, cw / m]
        xe.gui(u)
        n += 1
        time.sleep(1.0 / HZ)


def chay(xe, bo, qd, lt):
    bo.bat_dau(qd, lt)
    G = qd.B
    t0, t_in, t = time.monotonic(), 0.0, 0.0
    t0_gio = time.time()
    ly_do = 'dung tay (Ctrl+C)'
    u_cu = [0.0, 0.0, 0.0]
    print('  Duong: %s | dai %.2f m%s' % (
        qd.ten, qd.L, ' | CANH BAO: cua gat' if qd.kmax > KAPPA_MAX else ''))
    vtb = lt.L / lt.T
    print('  Thoi gian: T_min %.1f s | muc T %.1f s | v_tb %.3f m/s%s' % (
        lt.T_min, lt.T, vtb,
        ' (thap -> xe co the dung-cho giu moc)' if vtb < V_MIN else ''))
    print('  --- BAT DAU %s | muc T = %.1f s | log moi %.1f s ---'
          % (time.strftime('%H:%M:%S', time.localtime(t0_gio)), lt.T, T_IN))
    if LOG_CHI_TIET:
        print('  (LOG_CHI_TIET: them s, s_ref, toc do banh)')
    try:
        while True:
            t = time.monotonic() - t0
            tuoi, pose = xe.tuoi(), xe.pose
            if tuoi > MAT_HUY:
                ly_do = 'mat pose'
                break
            if tuoi > MAT_MU:
                u = u_cu if tuoi <= MAT_GIU else [0.0, 0.0, 0.0]
            else:
                u = u_cu = bo.lenh(pose, t)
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
                log_tien_do(t, lt, pose, bo, tuoi, u)
                t_in += T_IN
            time.sleep(max(0.0, t0 + t + 1.0 / HZ - time.monotonic()))
    except KeyboardInterrupt:
        ly_do = 'dung tay (Ctrl+C)'
    xe.dung()
    time.sleep(0.5)
    p = xe.pose
    t_ket = time.time()
    pct = 100.0 * t / lt.T if lt.T > 0 else 0.0
    print('')
    print('  ========== KET THUC CHUYEN ==========')
    print('  %s | thuc %.2f s / muc T %.1f s (%+.0f%%)' % (
        time.strftime('%H:%M:%S', time.localtime(t_ket)), t, lt.T, pct))
    print('  Ly do dung: %s' % ly_do)
    print('  %s' % in_pose(p))
    print('  Sai so dich: x %+5.1f cm  y %+5.1f cm  th %+5.1f do' % (
        (p[0] - G[0]) * 100, (p[1] - G[1]) * 100, math.degrees(wrap(p[2] - G[2]))))
    print('  (T_min vat ly %.1f s, lech thoi gian %+5.2f s)' % (lt.T_min, t - lt.T))
    print('  =====================================')


def main(args=None):
    rclpy.init(args=args)
    xe = Xe()
    ex = SingleThreadedExecutor()
    ex.add_node(xe)
    threading.Thread(target=ex.spin, daemon=True).start()
    print('ROS_DOMAIN_ID=%s | /%s/pose_ban_do -> /%s/vrobot | A = pose hien tai, nhap B va thoi gian T'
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
            lt0 = LichTrinh(qd)
            t_max_de_xuat = max(qd.L / V_MIN, 2 * lt0.T_min)
            print('  Duong: %s | dai %.2f m' % (qd.ten, qd.L))
            try:
                tin = input('  Nhap T (s), nen tu %.1f den %.1f s, Enter = %.1f > '
                           % (lt0.T_min, t_max_de_xuat, lt0.T_min)).strip().replace(',', '.')
                T = float(tin) if tin else None
            except ValueError:
                print('  T khong hop le')
                continue
            if T is not None and (T > qd.L / VTB_MIN or T < lt0.T_min):
                q2 = lap_quy_dao(tuple(xe.pose), G, T)
                if q2 is not None and q2 is not qd:
                    qd = q2
                    print('  T %s -> doi quy dao: %s | dai %.2f m'
                          % ('ngan' if T < lt0.T_min else 'dai', qd.ten, qd.L))
                    if qd.L < VTB_MIN * T:
                        print('  CANH BAO: khong co duong du dai, xe se ve som hon T')
            lt = LichTrinh(qd, T)
            if T is not None and T < lt.T_min:
                print('  T = %.1f s nho hon T_min = %.1f s (gioi han V_MAX/W_MAX/gia toc) -> dung T_min' % (T, lt.T_min))
            chay(xe, bo, qd, lt)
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
