#!/usr/bin/env bash
# goi xe_den_diem v10 (= v9 + bi chan giua chung van duoi kip): bash ~/setup_xe_den_diem_v10.sh
#   den_diem_xe_T : CHI x_dot, theta_dot; TINH TRUOC quy dao hop voi T roi BAM quy dao -> toi dich luc T
#   v9: gui lenh 10 Hz (truoc 20), nhan pose kieu best-effort; mat pose ngan -> chay tiep theo quy dao da tinh
#       (khong dung giua chung); bo mau pose nhay; kiem tra vi tri xe ngoai ban do; lenh 'xem' ve quy dao truoc khi
#       chay; lenh 'kb' chay kich ban ~/kich_ban_xe_T.txt; luu them quy_dao_XX.csv
set -e
source /opt/ros/${ROS_DISTRO:-humble}/setup.bash
P=~/mecanum_ws/src/xe_den_diem
rm -rf $P ~/mecanum_ws/build/xe_den_diem ~/mecanum_ws/install/xe_den_diem
mkdir -p $P/xe_den_diem $P/resource
touch $P/resource/xe_den_diem
cat > $P/package.xml <<'EOF_XD'
<?xml version="1.0"?>
<package format="3">
  <name>xe_den_diem</name>
  <version>1.6.1</version>
  <description>Xe mecanum di toi diem dat (x, y, theta) theo pose_ban_do</description>
  <maintainer email="amelie@example.com">Amelie</maintainer>
  <license>MIT</license>
  <exec_depend>rclpy</exec_depend>
  <exec_depend>std_msgs</exec_depend>
  <exec_depend>python3-numpy</exec_depend>
  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
EOF_XD
cat > $P/setup.py <<'EOF_XD'
from setuptools import setup

setup(
    name='xe_den_diem',
    version='1.6.1',
    packages=['xe_den_diem'],
    data_files=[('share/ament_index/resource_index/packages', ['resource/xe_den_diem']),
                ('share/xe_den_diem', ['package.xml'])],
    install_requires=['setuptools'],
    entry_points={'console_scripts': ['den_diem = xe_den_diem.den_diem:main',
                                      'den_diem_xe = xe_den_diem.den_diem_xe:main',
                                      'den_diem_T = xe_den_diem.den_diem_T:main',
                                      'den_diem_xe_T = xe_den_diem.den_diem_xe_T:main']},
)
EOF_XD
cat > $P/setup.cfg <<'EOF_XD'
[develop]
script_dir=$base/lib/xe_den_diem
[install]
install_scripts=$base/lib/xe_den_diem
EOF_XD
cat > $P/xe_den_diem/__init__.py <<'EOF_XD'
EOF_XD
cat > $P/xe_den_diem/dieu_khien.py <<'EOF_XD'
# LUAT DIEU KHIEN VI TRI (khong phu thuoc ROS) - xe mecanum toan huong
#   e = [x_d - x, y_d - y, wrap(theta_d - theta)]                 (he ban do)
#   v_I = K e (gioi han tren)  ->  v_R = R(theta) v_I  (PT 3.2: ban do -> he xe)
#   VUNG CHET: chua toi dich thi lenh khong nho hon muc toi thieu (di ngang can manh hon di toi);
#   xe dung im du dang co lenh -> tu tang 'boost' cho toi khi xe nhuc nhich.
import math
import numpy as np

K_XY = 1.5          # 1/s
K_TH = 2.0          # 1/s
V_MAX = 0.35        # vrobot toi da khi di
W_MAX = 1.0         # vrobot toi da khi xoay
U_MIN_X = 0.12      # muc toi thieu khi di toi / lui
U_MIN_Y = 0.18      # muc toi thieu khi di ngang (con lan truot -> can manh hon)
U_MIN_W = 0.35      # muc toi thieu khi xoay
BOOST_MAX = 3.0     # tang toi da 3 lan muc toi thieu khi xe ket
A_MAX = 1.0         # gioi han tang/giam toc (don vi/s)
T_TRE = 0.25        # s: do tre lenh + pose -> doan truoc vi tri de phanh som, khong vot lo
DUNG_XY = 0.025     # m   (yeu cau < 5 cm)
DUNG_TH = math.radians(4.0)   # (yeu cau < 10 do)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def sai_so(pose, dich):
    return dich[0] - pose[0], dich[1] - pose[1], wrap(dich[2] - pose[2])


def muc_toi_thieu(vx, vy):
    """muc toi thieu theo huong di trong he xe: elip U_MIN_X (di toi) .. U_MIN_Y (di ngang)."""
    n = math.hypot(vx, vy)
    c, s = vx / n, vy / n
    return 1.0 / math.sqrt((c / U_MIN_X) ** 2 + (s / U_MIN_Y) ** 2)


class BoDieuKhien:
    def __init__(self):
        self.v = np.zeros(3)                      # lenh vong truoc
        self.boost = 1.0
        self.moc = None                           # (t, pose, co_lenh) de phat hien xe ket
        self.ls = []                              # lich su (t, pose) de uoc luong van toc that
        self.toi = False

    def lenh(self, pose, dich, t, dt):
        """Tra ve (vrobot [vx, vy, w] he xe trong [-1, 1], ex, ey, eth)."""
        # ---- doan truoc vi tri sau T_TRE giay (bu tre) tu van toc do duoc
        self.ls.append((t, np.array(pose, float)))
        while len(self.ls) > 2 and t - self.ls[1][0] >= 0.3:
            self.ls.pop(0)
        t0, p0 = self.ls[0]
        p = np.array(pose, float)
        if t - t0 > 0.15:
            vd = (p - p0) / (t - t0)
            vd[2] = wrap(p[2] - p0[2]) / (t - t0)
            p = p + vd * T_TRE
        ex, ey, eth = sai_so(p, dich)
        rx, ry, rth = sai_so(pose, dich)
        # toi noi: ca vi tri doan truoc lan vi tri do duoc deu da gan dich
        self.toi = (math.hypot(ex, ey) < DUNG_XY and abs(eth) < DUNG_TH
                    and math.hypot(rx, ry) < 1.6 * DUNG_XY and abs(rth) < 1.6 * DUNG_TH)
        d = math.hypot(ex, ey)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        # ---- tinh tien
        vt = np.zeros(2)
        if d >= DUNG_XY:
            vI = np.array([ex, ey]) / d * min(K_XY * d, V_MAX)
            vt = np.array([c * vI[0] + s * vI[1], -s * vI[0] + c * vI[1]])     # v_R = R(theta) v_I
            m = muc_toi_thieu(*vt) * self.boost
            n = np.linalg.norm(vt)
            if n < m:
                vt *= m / n
        # ---- xoay
        w = 0.0
        if abs(eth) >= DUNG_TH:
            w = math.copysign(max(min(K_TH * abs(eth), W_MAX), U_MIN_W * self.boost), eth)
        v = np.array([vt[0], vt[1], w])
        # ---- xe ket? (da co lenh tu dau cua so 0.5 s ma xe khong nhuc nhich) -> tang boost;
        #      xe chay duoc -> giam boost nhanh (ma sat nghi > ma sat truot, tranh vot lo)
        co_lenh = bool(np.abs(v).max() > 0 and np.abs(self.v).max() > 0)
        if self.moc is None or t - self.moc[0] >= 0.5:
            if self.moc is not None:
                p0 = self.moc[1]
                di = math.hypot(pose[0] - p0[0], pose[1] - p0[1])
                quay = abs(wrap(pose[2] - p0[2]))
                if self.moc[2] and co_lenh and di < 0.005 and quay < math.radians(1.0):
                    self.boost = min(self.boost * 1.3, BOOST_MAX)
                elif di > 0.015 or quay > math.radians(3.0):
                    self.boost = max(self.boost / 1.3, 1.0)
            self.moc = (t, tuple(pose), co_lenh)
        # ---- gioi han tang toc (giam toc / dung thi cho phep ngay)
        buoc = A_MAX * dt
        dv = v - self.v
        tang = np.abs(v) > np.abs(self.v)
        dv = np.where(tang, np.clip(dv, -buoc, buoc), dv)
        v = self.v + dv
        m = np.abs(v).max()
        if m > 1.0:
            v = v / m
        self.v = v
        return v, ex, ey, eth

    def dat_lai(self):
        self.v = np.zeros(3)
        self.moc = None
        self.ls = []
EOF_XD
cat > $P/xe_den_diem/dieu_khien_xe.py <<'EOF_XD'
# LUAT DIEU KHIEN "NHU XE THAT": CHI DIEU KHIEN x_dot (toi/lui) VA theta_dot, y_dot = 0 LUON
#   Luat toa do cuc (Siegwart, muc 3.6 - dieu khien vong kin xe 2 banh):
#     rho   = khoang cach toi dich
#     alpha = goc tu huong xe toi duong noi xe-dich      = wrap(atan2(dy, dx) - theta)
#     beta  = goc tu duong noi xe-dich toi huong dich    = wrap(theta_dich - atan2(dy, dx))
#     v = K_RHO * rho ,  w = K_ALPHA * alpha + K_BETA * beta
#     on dinh khi K_RHO > 0, K_BETA < 0, K_ALPHA - K_RHO > 0
#   Dich nam phia sau (|alpha| > 90 do) -> chay LUI: v = -v, alpha, beta + 180 do.
#   Gan dich (< DUNG_XY) -> dung tai cho, xoay tai cho ve theta_dich.
#   VUNG CHET: giu nguyen do cong w/v cua luat tren, chi phong to toc do cho du muc toi thieu;
#   xe ket -> tu tang 'boost'. Bu tre: doan truoc vi tri sau T_TRE giay.
import math
import numpy as np

MO_TA = 'nhu xe that: chi x_dot, theta_dot (y_dot = 0)'

K_RHO = 2.0         # 1/s
K_ALPHA = 5.0       # 1/s
K_BETA = -1.5       # 1/s
K_TH = 2.0          # 1/s  xoay tai cho o cuoi
V_MAX = 0.4         # x_dot toi da
W_MAX = 1.0         # theta_dot toi da
U_MIN_X = 0.12      # muc toi thieu khi chi di toi/lui
U_MIN_W = 0.35      # muc toi thieu khi chi xoay tai cho
BOOST_MAX = 3.0
A_MAX = 3.0         # gioi han tang toc (don vi/s), giam toc cho phep ngay
CHE_DO = 'cuc'     # 'cuc': luat toa do cuc Siegwart (mac dinh) | 'xdx': xoay-di-xoay
GOC_DI = math.radians(35)   # xdx: lech huong > goc nay thi xoay tai cho truoc khi di
T_TRE = 0.25        # s
DUNG_XY = 0.02      # m: vao giai doan xoay tai cho
DAT_XY = 0.04       # m: xoay xong ma vi tri do duoc con xa hon muc nay -> chay lai cho gan
RA_XY = 0.045       # m: dang xoay ma troi xa hon muc nay -> chay lai
DUNG_TH = math.radians(4.0)
LUI_VAO, LUI_RA = math.radians(100), math.radians(80)   # tre doi chieu toi <-> lui (tranh rung)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def sai_so(pose, dich):
    return dich[0] - pose[0], dich[1] - pose[1], wrap(dich[2] - pose[2])


class BoDieuKhien:
    def __init__(self):
        self.dat_lai()
        self.bv = 1.0            # boost khi di (nho qua cac lan chay)
        self.bw = 1.0            # boost khi xoay tai cho

    @property
    def boost(self):
        return self.bw if 'xoay' in self.pha else self.bv

    def dat_lai(self):
        self.v = np.zeros(3)
        self.moc = None
        self.ls = []
        self.lui = None          # None: chua chon chieu
        self.xoay_cuoi = False
        self.toi = False
        self.pha = ''

    def _doan_truoc(self, pose, t):
        self.ls.append((t, np.array(pose, float)))
        while len(self.ls) > 2 and t - self.ls[1][0] >= 0.3:
            self.ls.pop(0)
        t0, p0 = self.ls[0]
        p = np.array(pose, float)
        if t - t0 > 0.15:
            vd = (p - p0) / (t - t0)
            vd[2] = wrap(p[2] - p0[2]) / (t - t0)
            p = p + vd * T_TRE
        return p

    def lenh(self, pose, dich, t, dt):
        """Tra ve (vrobot [x_dot, 0, theta_dot] trong [-1, 1], ex, ey, eth)."""
        p = self._doan_truoc(pose, t)
        ex, ey, eth = sai_so(p, dich)
        rho = math.hypot(ex, ey)
        rx, ry, rth = sai_so(pose, dich)
        rho_that = math.hypot(rx, ry)

        if self.xoay_cuoi and (rho_that > RA_XY or (abs(eth) < DUNG_TH and rho_that >= DAT_XY)):
            self.xoay_cuoi = False
        if not self.xoay_cuoi and rho < DUNG_XY:
            self.xoay_cuoi = True

        if self.xoay_cuoi:
            # ---- giai doan cuoi: dung yen, xoay tai cho ve theta_dich
            self.pha = 'xoay cuoi'
            v = 0.0
            w = 0.0
            if abs(eth) >= DUNG_TH:
                w = math.copysign(max(min(K_TH * abs(eth), W_MAX), U_MIN_W * self.bw), eth)
        else:
            # ---- luat toa do cuc
            phi = math.atan2(ey, ex)
            alpha = wrap(phi - p[2])
            beta = wrap(dich[2] - phi)
            if self.lui is None:
                self.lui = abs(alpha) > math.pi / 2
            elif not self.lui and abs(alpha) > LUI_VAO:
                self.lui = True
            elif self.lui and abs(alpha) < LUI_RA:
                self.lui = False
            if self.lui:
                alpha, beta = wrap(alpha + math.pi), wrap(beta + math.pi)
            self.pha = 'lui' if self.lui else 'toi'
            if CHE_DO == 'cuc':
                v = K_RHO * rho
                w = K_ALPHA * alpha + K_BETA * beta
            else:
                # xoay - di - xoay: lech huong nhieu thi xoay tai cho, it thi vua di vua nan huong
                self.pha += ' xoay' if abs(alpha) > GOC_DI else ''
                v = K_RHO * rho * max(0.0, 1 - abs(alpha) / GOC_DI)
                w = K_ALPHA * alpha
                if v == 0.0:
                    w = math.copysign(max(min(abs(w), W_MAX), U_MIN_W * self.bw), w)
            # gioi han tren, giu nguyen do cong w/v
            k = min(1.0, V_MAX / max(v, 1e-9), W_MAX / max(abs(w), 1e-9))
            v, w = v * k, w * k
            # vung chet: "muc luc" theo elip (v/U_MIN_X, w/U_MIN_W) phai >= boost; phong to ca hai
            e = math.hypot(v / U_MIN_X, w / U_MIN_W)
            if 0 < e < self.bv:
                k = self.bv / e
                k = min(k, 1.0 / max(abs(v), 1e-9), 1.0 / max(abs(w), 1e-9))
                v, w = v * k, w * k
            if self.lui:
                v = -v
        cmd = np.array([v, 0.0, w])

        self.toi = (self.xoay_cuoi and abs(eth) < DUNG_TH
                    and rho_that < DAT_XY and abs(rth) < 1.6 * DUNG_TH)

        # ---- xe ket (co lenh suot 0.5 s ma khong nhuc nhich) -> tang boost cua kieu chay do;
        #      chay tot -> giam tu tu. 'di' = co x_dot, 'xoay' = chi xoay tai cho
        kieu = 'di' if cmd[0] != 0 and self.v[0] != 0 else ('xoay' if cmd[2] != 0 and self.v[2] != 0 else None)
        if self.moc is None or t - self.moc[0] >= 0.5:
            if self.moc is not None and kieu is not None and self.moc[2] == kieu:
                p0 = self.moc[1]
                di = math.hypot(pose[0] - p0[0], pose[1] - p0[1])
                quay = abs(wrap(pose[2] - p0[2]))
                ket = di < 0.005 and quay < math.radians(1.0)
                tot = di > 0.02 if kieu == 'di' else quay > math.radians(5.0)
                b = self.bv if kieu == 'di' else self.bw
                b = min(b * 1.3, BOOST_MAX) if ket else (max(b / 1.1, 1.0) if tot else b)
                if kieu == 'di':
                    self.bv = b
                else:
                    self.bw = b
            self.moc = (t, tuple(pose), kieu)

        # ---- gioi han tang toc
        buoc = A_MAX * dt
        dv = cmd - self.v
        tang = np.abs(cmd) > np.abs(self.v)
        dv = np.where(tang, np.clip(dv, -buoc, buoc), dv)
        cmd = self.v + dv
        cmd[1] = 0.0
        m = np.abs(cmd).max()
        if m > 1.0:
            cmd = cmd / m
        self.v = cmd
        return cmd, ex, ey, eth
EOF_XD
cat > $P/xe_den_diem/quy_dao_T.py <<'EOF_XD'
# DI TOI (x, y, theta) DUNG THOI GIAN T - XE TOAN HUONG (x_dot, y_dot, theta_dot)
#   1) Quy dao mau tu vi tri luc bat dau toi dich, het dung T giay:  p_d(t) = p0 + s(t/T) * (p_dich - p0)
#      'hinh_thang' (mac dinh, LSPB): tang toc deu 20% T -> chay deu -> giam toc deu 20% T
#                   van toc dinh = 1.25 * quang_duong / T  (bac 5 la 1.875) -> cung toc do toi da thi T ngan hon ~1/3,
#                   va it thoi gian chay "rat cham" (duoi vung chet) o dau/cuoi
#      'bac5'     : s = 10 tau^3 - 15 tau^4 + 6 tau^5 (muot nhat, cham hon)
#   2) Bam quy dao (he ban do):  v_I = p_d'(t) + K * (p_d(t) - p)     (truyen thang + phan hoi)
#   3) Doi sang he xe (PT 3.2):  v_R = R(theta) v_I  -> /xe_that/vrobot
#   Bu tre (doan truoc vi tri, lay tham chieu som T_TRE), bu vung chet (muc toi thieu + boost khi ket).
import math
import numpy as np

BAN_DO = 2.4          # m: ban do 0..2.4 x 0..2.4, goc (0,0) o goc ban do
LE_AN_TOAN = 0.12     # m: dich gan bien hon muc nay -> canh bao (than xe co the cham tuong)

# doi don vi: vrobot = HE_SO * (m/s hoac rad/s). Do duoc: vrobot 0.3 trong 2 s ~ 55 cm -> 1 don vi ~ 0.92 m/s
HE_SO_V = 1.0 / 0.92
HE_SO_W = 1.0         # chua do: xoay vrobot 0.5 trong 2 s, do goc (rad) -> HE_SO_W = 1.0 / goc

KIEU_QD = 'hinh_thang'   # 'hinh_thang' | 'bac5'
TI_LE_TANG = 0.2      # hinh thang: phan thoi gian tang toc (va giam toc)
U_QD_MAX = 0.85       # vrobot dinh cua quy dao (chua 15% cho phan hoi)
V_QD_MAX = 0.7        # m/s    toc do dinh toi da (ban do nho)
A_QD_MAX = 1.0        # m/s^2  gia toc toi da
AL_QD_MAX = 3.0       # rad/s^2
T_MIN = 1.0           # s

K_XY = 1.5            # 1/s  phan hoi vi tri
K_TH = 1.5            # 1/s  phan hoi goc
T_POSE = 0.15         # s    pose_ban_do den tre so voi thuc te
T_SOM = 0.15          # s    lenh co hieu luc tre -> van toc truyen thang lay som hon
T_TRE = 0.25          # s    (sau T) doan truoc vi tri de dung khong vot lo

U_MIN_X = 0.12        # vrobot toi thieu khi di toi/lui (vung chet)
U_MIN_Y = 0.18        # khi di ngang
U_MIN_W = 0.35        # khi xoay
BOOST_MAX = 3.0
BAM_XY = 0.012        # m: lech quy dao hon muc nay moi ep muc toi thieu (tranh giat khi quy dao con cham)
BAM_TH = math.radians(3.0)
DUNG_XY = 0.03        # m: sau T, gan dich hon muc nay -> ngung day
DUNG_TH = math.radians(4.0)
DAT_XY = 0.045        # m: vi tri do duoc VA vi tri doan truoc (tinh ca doan xe troi khi phanh) deu < 4.5 cm
DAT_TH = math.radians(9.0)    #    va < 9 do -> DUNG NGAY (yeu cau 5 cm / 10 do)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def bien_dang(tau):
    """s(tau), ds/dtau cua quy dao mau (tau = t/T trong 0..1)."""
    tau = min(max(tau, 0.0), 1.0)
    if KIEU_QD == 'bac5':
        return tau ** 3 * (10 - 15 * tau + 6 * tau * tau), 30 * tau ** 2 * (1 - tau) ** 2
    a = TI_LE_TANG
    v = 1.0 / (1.0 - a)                        # van toc dinh (theo tau)
    if tau < a:
        return v * tau * tau / (2 * a), v * tau / a
    if tau <= 1 - a:
        return v * (tau - a / 2), v
    return 1 - v * (1 - tau) ** 2 / (2 * a), v * (1 - tau) / a


def he_so_dinh():
    """(van toc dinh, gia toc dinh) = he_so * quang_duong / T  (va / T^2)."""
    if KIEU_QD == 'bac5':
        return 1.875, 5.774
    a = TI_LE_TANG
    return 1.0 / (1 - a), 1.0 / ((1 - a) * a)


def kiem_tra(pose, dich, T, kv=1.0, kw=1.0):
    """Tra ve (loi, canh_bao, T_toi_thieu, ly_do). loi != '' -> khong chay. T = None -> lay T toi thieu.
    kv, kw: he so da hoc (xe yeu -> can T dai hon)."""
    x, y, th = dich
    loi, cb = '', []
    if not (0.0 <= x <= BAN_DO and 0.0 <= y <= BAN_DO):
        loi = 'dich (%.2f, %.2f) nam ngoai ban do 0..%.1f m' % (x, y, BAN_DO)
    elif min(x, y, BAN_DO - x, BAN_DO - y) < LE_AN_TOAN:
        cb.append('dich cach bien ban do < %.0f cm, than xe co the cham tuong' % (LE_AN_TOAN * 100))
    d = math.hypot(x - pose[0], y - pose[1])
    dth = abs(wrap(th - pose[2]))
    v_max = min(V_QD_MAX, U_QD_MAX * kv / HE_SO_V)        # m/s xe dat duoc voi lenh U_QD_MAX
    w_max = U_QD_MAX * kw / HE_SO_W                       # rad/s
    kv_, ka = he_so_dinh()
    gh = [(T_MIN, 'toi thieu'),
          (kv_ * d / v_max, 'toc do di %.2f m/s' % v_max),
          (kv_ * dth / w_max, 'toc do xoay %.2f rad/s' % w_max),
          (math.sqrt(ka * d / A_QD_MAX), 'gia toc di'),
          (math.sqrt(ka * dth / AL_QD_MAX), 'gia toc xoay')]
    t_min, ly_do = max(gh)
    t_min = math.ceil(t_min * 10) / 10
    if T is None:
        T = t_min
    if not loi and T < t_min:
        loi = 'T = %.1f s qua ngan cho %.2f m / %.0f do -> T toi thieu %.1f s (vuong: %s)' % (
            T, d, math.degrees(dth), t_min, ly_do)
    if not loi and kv_ * d / T < 0.05 and d > 0.03:
        cb.append('T dai -> xe chay rat cham (< 5 cm/s), co the nhuc nhich tung nac vi vung chet')
    return loi, cb, t_min, ly_do


def muc_toi_thieu(vx, vy):
    n = math.hypot(vx, vy)
    c, s = vx / n, vy / n
    return 1.0 / math.sqrt((c / U_MIN_X) ** 2 + (s / U_MIN_Y) ** 2)


class BoDieuKhienT:
    def __init__(self):
        self.bv, self.bw = 1.0, 1.0       # boost vung chet (nho qua cac lan chay)
        self.kv, self.kw = 1.0, 1.0       # hoc: toc do that / toc do mong muon (nho qua cac lan chay)
        self.bat_dau((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)

    def bat_dau(self, pose0, dich, T):
        self.p0 = np.array(pose0, float)
        self.dp = np.array([dich[0] - pose0[0], dich[1] - pose0[1], wrap(dich[2] - pose0[2])])
        self.dich = np.array([dich[0], dich[1], self.p0[2] + self.dp[2]])
        self.T = float(T)
        self.v = np.zeros(3)
        self.ls = []
        self.lenh_cu = []                 # (t, lenh) de so voi van toc that (tre)
        self.vd = None
        self.moc = None
        self.toi = False

    def tham_chieu(self, t):
        s, ds = bien_dang(t / self.T)
        return self.p0 + s * self.dp, ds / self.T * self.dp

    def _doan_truoc(self, pose, t):
        """Van toc that tu pose (0.3 s gan nhat) va vi tri doan truoc T_TRE giay."""
        self.ls.append((t, np.array(pose, float)))
        while len(self.ls) > 2 and t - self.ls[1][0] >= 0.3:
            self.ls.pop(0)
        t0, p0 = self.ls[0]
        p = np.array(pose, float)
        self.vd = None
        if t - t0 > 0.15:
            vd = (p - p0) / (t - t0)
            vd[2] = wrap(p[2] - p0[2]) / (t - t0)
            self.vd, self.t_vd, self.th_vd = vd, (t + t0) / 2, wrap(p0[2] + p[2] - p0[2]) - vd[2] * (t - t0) / 2
            p = p + vd * T_TRE
        return p

    def _hoc_he_so(self, pose):
        """So van toc that (tu pose) voi lenh da gui truoc do -> kv, kw = xe that nhanh/cham hon du tinh bao nhieu."""
        if self.vd is None:
            return
        tc = self.t_vd - T_POSE - T_SOM                   # lenh gay ra van toc do
        cu = [c for (tt, c) in self.lenh_cu if tt <= tc]
        if not cu:
            return
        c = cu[-1]
        th = pose[2] - self.vd[2] * (T_POSE + 0.15)       # goc xe giua cua so do
        cs, sn = math.cos(th), math.sin(th)
        vr = np.array([cs * self.vd[0] + sn * self.vd[1], -sn * self.vd[0] + cs * self.vd[1]])   # van toc that, he xe
        n = math.hypot(c[0], c[1])
        if n > 0.15:
            g = float(vr @ (c[:2] / n)) * HE_SO_V / n          # toc do that / toc do theo HE_SO_V
            self.kv = min(max(self.kv + 0.03 * (g - self.kv), 0.6), 1.5)
        if abs(c[2]) > 0.3:
            g = self.vd[2] * HE_SO_W / c[2]
            self.kw = min(max(self.kw + 0.03 * (g - self.kw), 0.5), 1.6)

    def lenh(self, pose, t, dt):
        """Tra ve (vrobot [vx, vy, w] he xe trong [-1, 1], tham chieu p_d(t), sai so that p_d(t) - pose)."""
        pr_now, _ = self.tham_chieu(t)
        e_that = np.array([pr_now[0] - pose[0], pr_now[1] - pose[1], wrap(pr_now[2] - pose[2])])

        p = self._doan_truoc(pose, t)
        self._hoc_he_so(pose)
        pa, vr = self.tham_chieu(t + T_SOM)                 # van toc truyen thang: lay som T_SOM (bu tre lenh)
        if t < self.T:
            # bam quy dao: pose den tre T_POSE -> so voi tham chieu cung thoi diem
            pr, _ = self.tham_chieu(t - T_POSE)
            e = np.array([pr[0] - pose[0], pr[1] - pose[1], wrap(pr[2] - pose[2])])
            th = pose[2] + wrap(pa[2] - pr[2])               # goc xe luc lenh co hieu luc
        else:
            # het T: ve dich, dung vi tri doan truoc de khong vot lo
            e = np.array([self.dich[0] - p[0], self.dich[1] - p[1], wrap(self.dich[2] - p[2])])
            th = p[2]
        vI = vr[:2] + K_XY * e[:2]
        w = vr[2] + K_TH * e[2]
        c, s = math.cos(th), math.sin(th)
        vt = np.array([c * vI[0] + s * vI[1], -s * vI[0] + c * vI[1]]) * HE_SO_V / self.kv   # v_R = R(theta) v_I
        w = w * HE_SO_W / self.kw

        # vua lot vao vung sai so (ca vi tri do duoc lan vi tri doan truoc) -> dung ngay, ke ca truoc T
        exy = math.hypot(e[0], e[1])
        do_ = (math.hypot(self.dich[0] - pose[0], self.dich[1] - pose[1]), abs(wrap(self.dich[2] - pose[2])))
        dt_ = (math.hypot(self.dich[0] - p[0], self.dich[1] - p[1]), abs(wrap(self.dich[2] - p[2])))
        self.toi = do_[0] < DAT_XY and do_[1] < DAT_TH and dt_[0] < DAT_XY and dt_[1] < DAT_TH
        if t >= self.T:
            if exy < DUNG_XY:
                vt[:] = 0.0
            if abs(e[2]) < DUNG_TH:
                w = 0.0

        # vung chet: xe tut lai sau quy dao -> lenh khong nho hon muc toi thieu
        n = np.linalg.norm(vt)
        gan_san = [False, False]                           # lenh dang o gan muc toi thieu? (moi duoc giam boost)
        if n > 0:
            m = muc_toi_thieu(*vt) * self.bv
            gan_san[0] = n < 1.3 * m
            if exy > BAM_XY and n < m:
                vt *= m / n
        if w != 0:
            gan_san[1] = abs(w) < 1.3 * U_MIN_W * self.bw
            if abs(e[2]) > BAM_TH:
                w = math.copysign(max(abs(w), U_MIN_W * self.bw), w)
        cmd = np.array([vt[0], vt[1], w])

        # xe ket (co lenh 0.5 s ma khong nhuc nhich) -> tang boost; chay tot -> giam dan
        kieu = 'di' if (cmd[0] or cmd[1]) and (self.v[0] or self.v[1]) else ('xoay' if cmd[2] and self.v[2] else None)
        if self.moc is None or t - self.moc[0] >= 0.5:
            if self.moc is not None and kieu is not None and self.moc[2] == kieu:
                q0 = self.moc[1]
                di = math.hypot(pose[0] - q0[0], pose[1] - q0[1])
                quay = abs(wrap(pose[2] - q0[2]))
                ket = di < 0.005 and quay < math.radians(1.0)
                tot = (di > 0.02 and gan_san[0]) if kieu == 'di' else (quay > math.radians(5.0) and gan_san[1])
                b = self.bv if kieu == 'di' else self.bw
                b = min(b * 1.3, BOOST_MAX) if ket else (max(b / 1.1, 1.0) if tot else b)
                if kieu == 'di':
                    self.bv = b
                else:
                    self.bw = b
            self.moc = (t, tuple(pose), kieu)

        m = np.abs(cmd).max()
        if m > 1.0:
            cmd = cmd / m                                    # giu huong, chi thu nho
        self.v = cmd
        self.lenh_cu.append((t, cmd.copy()))
        while len(self.lenh_cu) > 2 and t - self.lenh_cu[0][0] > 1.0:
            self.lenh_cu.pop(0)
        return cmd, pr_now, e_that
EOF_XD
cat > $P/xe_den_diem/quy_dao_xe_T.py <<'EOF_XD'
# DI TOI (x, y, theta) DUNG SAU T GIAY - CHI DIEU KHIEN x_dot VA theta_dot (y_dot = 0, nhu xe that)
#
# 1) LAP DUONG DI (nhieu ung vien, chon cai nhanh nhat ma nam trong ban do):
#    a) Duong cong bac 3 (phang vi phan - Siciliano, Robotics, muc 11.5):
#         x(s) = s^3 x_f - (s-1)^3 x_i + ax s^2 (s-1) + bx s (s-1)^2      (y tuong tu), s: 0 -> 1
#         ax = k cos(th_f) - 3 x_f ,  bx = k cos(th_i) + 3 x_i            (ay, by dung sin)
#       -> dau/cuoi tiep tuyen dung huong xe; k > 0 chay toi, k < 0 chay lui; thu nhieu k.
#    b) Xoay tai cho - di thang (toi hoac lui) - xoay tai cho.
#    c) 2 doan bac 3 qua 1 diem trung gian, moi doan toi HOAC lui (vd quay dau kieu xe that: tien - lui).
#    "Do dai" cua duong tinh bang thoi gian toi thieu Q = tong max(ds / v_max, dth / w_max); doan nao
#    cong gat hon KAPPA_MAX coi nhu xoay tai cho (xe nay xoay tai cho rat yeu) -> tinh bang toc do xoay tai cho.
# 2) LUAT THOI GIAN: hinh thang (tang toc 20% - deu - giam toc 20%) sao cho HET DUONG DUNG T GIAY
#    -> T lon thi chay cham, T nho thi chay nhanh; T < 1.25 Q thi xe khong kip -> bao T toi thieu.
# 3) BAM QUY DAO (Kanayama), sai so trong he xe:
#       e1 = cos(th) dx + sin(th) dy ,  e2 = -sin(th) dx + cos(th) dy ,  e3 = th_d - th
#       v = v_d cos(e3) + K1 e1 ,   w = w_d + K2 v_d e2 + K3 sin(e3)   -> vrobot [x_dot, 0, theta_dot]
#    Bu tre (pose den tre, lenh co hieu luc tre), bu vung chet (muc toi thieu + boost khi ket),
#    tu hoc ti le toc do that / du tinh (kv, kw).
import math
import numpy as np


# ---- ban do (goc (0,0) o goc ban do, xe dat o do la x=0 y=0 theta=0)
BAN_DO = 3.2          # m: ban do 3.2 x 3.2
VUNG_DICH = 2.4       # m: diem dich phai nam trong 0..2.4
DI_MIN = -0.03        # m: tam xe duoc phep di trong [DI_MIN, DI_MAX] (chua cho than xe khong cham tuong)
DI_MAX = 3.0

# ---- doi don vi: vrobot = HE_SO * (m/s hoac rad/s)   (do tu du lieu xe that 11/11, domain 58)
HE_SO_V = 2.0         # x_dot 0.2 -> 0.11 m/s ; 0.85 -> 0.40 m/s   => ~0.5 m/s moi don vi
HE_SO_W = 2.5         # theta_dot KHI DANG CHAY: 0.8 -> ~0.33 rad/s => ~0.4 rad/s moi don vi
W_TAI_CHO = 0.22      # rad/s: xoay TAI CHO rat yeu (duoi 0.65 khong quay; 0.85 -> 0.28; 1.0 -> 0.39 rad/s)
KAPPA_MAX = 5.0       # rad/m: doan cong gat hon (ban kinh < 20 cm) coi nhu xoay tai cho

# ---- gioi han khi lap quy dao
U_QD_MAX_V = 0.65     # x_dot dinh cua quy dao (chua phan con lai cho phan hoi)
U_QD_MAX_W = 0.8      # theta_dot dinh khi dang chay
V_QD_MAX = 0.6        # m/s
A_QD_MAX = 1.0        # m/s^2
AL_QD_MAX = 3.0       # rad/s^2
TI_LE_TANG = 0.2      # hinh thang: 20% tang toc, 20% giam toc
T_MIN = 1.0           # s
PHAT_DOAN = 0.3       # s: moi lan dung lai doi chieu (tien <-> lui) tinh them khi chon duong

# ---- bam quy dao
K1 = 1.5              # 1/s    sai so doc duong
K2 = 15.0             # 1/m^2  sai so ngang
K3 = 2.0              # 1/s    sai so goc
TRE_BAN_DAU = 0.4     # s  do tre tong (lenh -> xe chay -> pose ve) gia dinh ban dau; TU HOC sau moi lan chay
#  tu do tre tong 'tre':  T_POSE = T_SOM = 0.6 tre  (pose den tre / lenh co hieu luc tre)
#                         T_TRE = max(0.2, tre)      (doan truoc vi tri de dung dung luc)
#                         tre > 0.3 s -> K1, K3 nhan 0.3/tre, K2 nhan (0.3/tre)^2 (tranh dao dong)

# ---- vung chet
U_MIN_X = 0.15        # x_dot duoi muc nay xe dung im (do: 0.10 -> 0, 0.19 -> 0.11 m/s)
U_MIN_W = 0.65        # theta_dot duoi muc nay xe KHONG xoay tai cho (do)
BOOST_MAX = 3.0
BAM_XY = 0.015        # m: tut sau quy dao hon muc nay moi ep muc toi thieu
BAM_TH = math.radians(3.0)

# ---- dung
DAT_XY = 0.045        # m: vi tri do duoc VA doan truoc deu < 4.5 cm, < 9 do -> dung ngay (yeu cau 5 cm, 10 do)
DAT_TH = math.radians(9.0)
NGANG_MAX = 0.043     # m: het T ma con lech NGANG hon muc nay (hoac qua T + 1 s chua toi) -> xe khong di
                      #    ngang duoc nen chinh TUNG NAC: xoay/di 1 nac -> dung -> cho do lai -> nac tiep
TU_LUC = 0.3          # s: chi dung khi t >= T - TU_LUC (den dung T, khong som)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def bien_dang(tau):
    """Luat thoi gian hinh thang (LSPB): s(tau), ds/dtau, tau = t/T trong 0..1."""
    tau = min(max(tau, 0.0), 1.0)
    a = TI_LE_TANG
    v = 1.0 / (1.0 - a)
    if tau < a:
        return v * tau * tau / (2 * a), v * tau / a
    if tau <= 1 - a:
        return v * (tau - a / 2), v
    return 1 - v * (1 - tau) ** 2 / (2 * a), v * (1 - tau) / a


# ===================================================================== duong di
class Doan:
    """Mot doan duong: mau P (N x 3: x, y, theta lien tuc), lui = chay lui."""

    def __init__(self, P, lui=False, ten=''):
        self.P = np.asarray(P, float)
        self.lui = lui
        self.ten = ten
        d = np.diff(self.P, axis=0)
        self.ds = np.hypot(d[:, 0], d[:, 1]) * (-1.0 if lui else 1.0)    # quang duong co dau
        self.dth = d[:, 2]
        self.xoay_tai_cho = float(np.abs(self.ds).sum()) < 1e-6

    def tinh_Q(self, v_lim, w_lim, w_ip):
        a_ds, a_th = np.abs(self.ds), np.abs(self.dth)
        tai_cho = a_th > KAPPA_MAX * a_ds                   # cong qua gat -> nhu xoay tai cho
        self.dq = np.maximum(np.where(tai_cho, a_ds / v_lim + a_th / w_ip,
                                      np.maximum(a_ds / v_lim, a_th / w_lim)), 1e-9)
        self.qc = np.concatenate([[0.0], np.cumsum(self.dq)])
        Q = self.qc[-1]
        # gia toc: hinh thang can T_i >= sqrt(6.25 L / A) ; T_i = 1.25 Q_i khi chay nhanh nhat
        L, R = float(np.abs(self.ds).sum()), float(np.abs(self.dth).sum())
        Q = max(Q, math.sqrt(4 * L / A_QD_MAX), math.sqrt(4 * R / AL_QD_MAX))
        self.Q = Q
        return Q


def doan_xoay(x, y, th0, th1):
    return Doan([[x, y, th0], [x, y, th1]], ten='xoay')


def doan_thang(x0, y0, x1, y1, th, lui):
    return Doan([[x0, y0, th], [x1, y1, th]], lui=lui, ten='thang')


def doan_bac3(S, G, k, n=150):
    """Duong cong bac 3 (Siciliano 11.5); k < 0 -> chay lui."""
    s = np.linspace(0.0, 1.0, n)
    xi, yi, ti = S
    xf, yf, tf = G
    ax, ay = k * math.cos(tf) - 3 * xf, k * math.sin(tf) - 3 * yf
    bx, by = k * math.cos(ti) + 3 * xi, k * math.sin(ti) + 3 * yi
    x = s ** 3 * xf - (s - 1) ** 3 * xi + ax * s ** 2 * (s - 1) + bx * s * (s - 1) ** 2
    y = s ** 3 * yf - (s - 1) ** 3 * yi + ay * s ** 2 * (s - 1) + by * s * (s - 1) ** 2
    dx = 3 * s ** 2 * xf - 3 * (s - 1) ** 2 * xi + ax * (3 * s ** 2 - 2 * s) + bx * (3 * s ** 2 - 4 * s + 1)
    dy = 3 * s ** 2 * yf - 3 * (s - 1) ** 2 * yi + ay * (3 * s ** 2 - 2 * s) + by * (3 * s ** 2 - 4 * s + 1)
    th = np.unwrap(np.arctan2(dy, dx) + (math.pi if k < 0 else 0.0))
    th += 2 * math.pi * round((ti - th[0]) / (2 * math.pi))
    return Doan(np.column_stack([x, y, th]), lui=k < 0, ten='cong bac 3')


class QuyDao:
    def __init__(self, cac_doan, ten):
        self.doan = [d for d in cac_doan if np.abs(d.ds).sum() > 1e-4 or np.abs(d.dth).sum() > 1e-3]
        self.ten = ten
        self.T = None

    def tinh(self, v_lim, w_lim, w_ip):
        self.Q = sum(d.tinh_Q(v_lim, w_lim, w_ip) for d in self.doan)
        so_doi_chieu = sum(1 for a, b in zip(self.doan, self.doan[1:])
                           if not a.xoay_tai_cho and not b.xoay_tai_cho and a.lui != b.lui)
        self.chi_phi = self.Q + PHAT_DOAN * so_doi_chieu
        return self.Q

    def trong_ban_do(self, S, G):
        lo = [min(DI_MIN, S[i], G[i]) - 0.005 for i in (0, 1)]
        hi = [max(DI_MAX, S[i], G[i]) + 0.005 for i in (0, 1)]
        for d in self.doan:
            for i in (0, 1):
                if d.P[:, i].min() < lo[i] or d.P[:, i].max() > hi[i]:
                    return False
        return True

    def dat_T(self, T):
        self.T = float(T)
        self.Ti = [T * d.Q / self.Q for d in self.doan]
        self.t0 = np.concatenate([[0.0], np.cumsum(self.Ti)])

    def tai(self, t):
        """Tham chieu tai thoi diem t: ((x, y, th), v [m/s co dau], w [rad/s])."""
        if not self.doan:
            return self.diem_cuoi(), 0.0, 0.0
        if t <= 0:
            return tuple(self.doan[0].P[0]), 0.0, 0.0
        if t >= self.T:
            return self.diem_cuoi(), 0.0, 0.0
        i = min(int(np.searchsorted(self.t0, t, side='right')) - 1, len(self.doan) - 1)
        d, Ti = self.doan[i], self.Ti[i]
        s, ds = bien_dang((t - self.t0[i]) / Ti)
        q = s * d.qc[-1]
        qd = ds * d.qc[-1] / Ti
        j = min(max(int(np.searchsorted(d.qc, q, side='right')) - 1, 0), len(d.dq) - 1)
        f = (q - d.qc[j]) / d.dq[j]
        p = d.P[j] + f * (d.P[j + 1] - d.P[j])
        return (p[0], p[1], p[2]), d.ds[j] / d.dq[j] * qd, d.dth[j] / d.dq[j] * qd

    def diem_cuoi(self):
        return tuple(self.doan[-1].P[-1]) if self.doan else (0.0, 0.0, 0.0)

    def bang(self, dt=0.05):
        """Quy dao da tinh truoc theo thoi gian: mang (t, x, y, th, v, w)."""
        ts = np.arange(0.0, self.T + 1e-9, dt)
        out = []
        for t in ts:
            p, v, w = self.tai(t)
            out.append((t, p[0], p[1], p[2], v, w))
        return np.array(out)

    def thong_tin(self):
        """(quang duong m, tong goc quay rad, |v| max m/s, |w| max rad/s, so lan doi chieu)."""
        B = self.bang()
        L = float(sum(np.abs(d.ds).sum() for d in self.doan))
        R = float(sum(np.abs(d.dth).sum() for d in self.doan))
        doi = sum(1 for a, b in zip(self.doan, self.doan[1:])
                  if not a.xoay_tai_cho and not b.xoay_tai_cho and a.lui != b.lui)
        return L, R, float(np.abs(B[:, 4]).max()), float(np.abs(B[:, 5]).max()), doi


def gioi_han(kv, kw):
    """(v_lim m/s, w_lim rad/s khi dang chay, w_ip rad/s xoay tai cho) theo he so da hoc."""
    return min(V_QD_MAX, U_QD_MAX_V * kv / HE_SO_V), U_QD_MAX_W * kw / HE_SO_W, W_TAI_CHO * kw


def trong(x, y):
    return DI_MIN <= x <= DI_MAX and DI_MIN <= y <= DI_MAX


def ung_vien_2_doan(S, G):
    """Duong 2 doan bac 3 qua diem trung gian W (8 huong x 2 khoang cach quanh xe), moi doan toi hoac lui."""
    out = []
    for r in (0.3, 0.45, 0.6):
        for j in range(8):
            phi = S[2] + j * math.pi / 4
            wx, wy = S[0] + r * math.cos(phi), S[1] + r * math.sin(phi)
            if not trong(wx, wy):
                continue
            d2 = math.hypot(G[0] - wx, G[1] - wy)
            a1 = math.atan2(wy - S[1], wx - S[0])
            a2 = math.atan2(G[1] - wy, G[0] - wx) if d2 > 0.03 else G[2]
            for thw in (a1, a1 + math.pi, a2, a2 + math.pi):
                W = (wx, wy, thw)
                for lui1 in (False, True):
                    for c1 in (0.9, 1.6):
                        d_1 = doan_bac3(S, W, c1 * r * (-1 if lui1 else 1), n=60)
                        tw = d_1.P[-1, 2]
                        for lui2 in (False, True):
                            for c2 in (0.9, 1.6):
                                k2 = c2 * max(d2, 0.15) * (-1 if lui2 else 1)
                                d_2 = doan_bac3((wx, wy, tw), (G[0], G[1], tw + wrap(G[2] - tw)), k2, n=60)
                                out.append(QuyDao([d_1, d_2], '2 doan qua (%.2f, %.2f): %s roi %s'
                                                  % (wx, wy, 'LUI' if lui1 else 'toi', 'LUI' if lui2 else 'toi')))
    return out


def ke_hoach(S, G, kv=1.0, kw=1.0):
    """Tra ve (quy dao tot nhat, T toi thieu, danh sach ung vien hop le) ; quy dao = None neu khong co."""
    S = (float(S[0]), float(S[1]), float(S[2]))
    v_lim, w_lim, w_ip = gioi_han(kv, kw)
    xi, yi, ti = S
    xf, yf = G[0], G[1]
    tf = ti + wrap(G[2] - ti)
    dx, dy = xf - xi, yf - yi
    d = math.hypot(dx, dy)
    ung_vien = []
    # b) xoay - di thang - xoay (toi / lui)
    if d < 0.02:
        ung_vien.append(QuyDao([doan_xoay(xi, yi, ti, tf)], 'xoay tai cho'))
    else:
        for lui in (False, True):
            phi = math.atan2(dy, dx) + (math.pi if lui else 0.0)
            t1 = ti + wrap(phi - ti)
            t2 = t1 + wrap(tf - t1)
            ung_vien.append(QuyDao([doan_xoay(xi, yi, ti, t1), doan_thang(xi, yi, xf, yf, t1, lui),
                                    doan_xoay(xf, yf, t1, t2)], 'xoay - di thang %s - xoay' % ('LUI' if lui else 'toi')))
    # a) duong cong bac 3
    if d >= 0.05:
        for c in (0.5, 0.7, 1.0, 1.3, 1.7, 2.2, 3.0):
            for lui in (False, True):
                k = c * d * (-1.0 if lui else 1.0)
                q = QuyDao([doan_bac3(S, (xf, yf, tf), k)], 'cong bac 3 %s (k = %.2f)' % ('LUI' if lui else 'toi', k))
                ung_vien.append(q)
    # c) 2 doan qua diem trung gian (quay dau kieu xe that)
    ung_vien += ung_vien_2_doan(S, (xf, yf, tf))
    hop_le = []
    for q in ung_vien:
        q.tinh(v_lim, w_lim, w_ip)
        if q.trong_ban_do(S, G):
            hop_le.append(q)
    if not hop_le:
        return None, None, []
    hop_le.sort(key=lambda q: q.chi_phi)
    tot = hop_le[0]
    t_min = math.ceil(max(T_MIN, tot.Q / (1 - TI_LE_TANG)) * 10) / 10
    return tot, t_min, hop_le


def kiem_tra_dich(G):
    x, y = G[0], G[1]
    if not (0.0 <= x <= VUNG_DICH and 0.0 <= y <= VUNG_DICH):
        return 'dich (%.2f, %.2f) nam ngoai vung 0..%.1f m' % (x, y, VUNG_DICH)
    return ''


# ===================================================================== bam quy dao
class BoBamXe:
    def __init__(self):
        self.kv, self.kw = 1.0, 1.0       # hoc: toc do that / du tinh
        self.bv, self.bw = 1.0, 1.0       # boost vung chet
        self.dat_tre(TRE_BAN_DAU)
        self.qd = None

    def dat_tre(self, tre):
        self.tre = min(max(tre, 0.0), 0.9)
        self.t_pose = self.t_som = min(max(0.6 * self.tre, 0.1), 0.5)
        self.t_tre = max(0.2, self.tre)                    # sau khi dung, xe con troi ~ tre giay
        self.ks = min(1.0, 0.3 / max(self.tre, 0.3))      # tre lon -> giam he so phan hoi (tranh dao dong)

    def hoc_tre(self):
        """Sau moi lan chay: uoc luong do tre tu du lieu vua chay, cap nhat dan. Tra ve (tre uoc luong, tin cay)."""
        L, tc = uoc_luong_tre(self.ghi, self.ghi_lenh)
        if L is not None:
            self.dat_tre(0.6 * self.tre + 0.4 * L)
        return L, tc

    def bat_dau(self, qd, dich):
        self.qd = qd
        self.dich = (dich[0], dich[1], dich[2])
        self.v = np.zeros(3)
        self.ls = []
        self.lenh_cu = []
        self.vd = None
        self.moc = None
        self.toi = False
        self.p_doan = None
        self.sua = None                   # chinh tung nac khi het T ma con lech ngang
        self.ghi = []                     # (t, pose moi) ca lan chay  -> uoc luong do tre
        self.ghi_lenh = []                # (t, lenh) ca lan chay

    def _doan_truoc(self, pose, t):
        self.ls.append((t, np.array(pose, float)))
        while len(self.ls) > 2 and t - self.ls[1][0] >= 0.3:
            self.ls.pop(0)
        t0, p0 = self.ls[0]
        p = np.array(pose, float)
        self.vd = None
        if t - t0 > 0.15:
            vd = (p - p0) / (t - t0)
            vd[2] = wrap(p[2] - p0[2]) / (t - t0)
            self.vd, self.t_vd = vd, (t + t0) / 2
            p = p + vd * self.t_tre
        self.p_doan = p
        return p

    def _hoc_he_so(self, pose):
        if self.vd is None:
            return
        cu = [c for (tt, c) in self.lenh_cu if tt <= self.t_vd - self.t_pose - self.t_som]
        if not cu:
            return
        c = cu[-1]
        th = pose[2] - self.vd[2] * (self.t_pose + 0.15)
        v_that = math.cos(th) * self.vd[0] + math.sin(th) * self.vd[1]
        # chi hoc khi ti le hop ly: xe bi tay giu / bi day (ti le ~0 hoac rat lon) thi KHONG hoc
        if abs(c[0]) > 0.15:
            g = v_that * HE_SO_V / c[0]
            if 0.4 < g < 2.5:
                self.kv = min(max(self.kv + 0.03 * (g - self.kv), 0.3), 2.0)
        if abs(c[2]) > 0.3 and abs(c[0]) > U_MIN_X:          # chi hoc luc dang chay (xoay tai cho phi tuyen)
            g = self.vd[2] * HE_SO_W / c[2]
            if 0.4 < g < 2.5:
                self.kw = min(max(self.kw + 0.03 * (g - self.kw), 0.3), 2.0)

    def lenh_mu(self, t):
        """MAT POSE tam thoi (lidar chap chon): chay theo quy dao mau, khong phan hoi (van toc truyen thang)."""
        qd = self.qd
        cmd = np.zeros(3)
        if self.sua is None and t < qd.T:
            _, v_d, w_d = qd.tai(t + self.t_som)
            cmd = np.array([v_d * HE_SO_V / self.kv, 0.0, w_d * HE_SO_W / self.kw])
            m = np.abs(cmd).max()
            if m > 1.0:
                cmd = cmd / m
        self.v = cmd
        self.ghi_lenh.append((t, cmd.copy()))
        self.lenh_cu.append((t, cmd.copy()))
        return cmd

    def luu_trang_thai(self):
        return (self.kv, self.kw, self.bv, self.bw, self.tre)

    def khoi_phuc(self, st):
        self.kv, self.kw, self.bv, self.bw = st[:4]
        self.dat_tre(st[4])

    def lenh_mu(self, t):
        """Mat pose tam thoi: chay theo quy dao da tinh (truyen thang, khong phan hoi)."""
        _, v_d, w_d = self.qd.tai(t + self.t_som)
        cmd = np.array([v_d * HE_SO_V / self.kv, 0.0, w_d * HE_SO_W / self.kw])
        m = np.abs(cmd).max()
        if m > 1.0:
            cmd = cmd / m
        self.v = cmd
        self.ghi_lenh.append((t, cmd.copy()))
        self.lenh_cu.append((t, cmd.copy()))
        return cmd

    def da_toi(self, pose):
        """Vi tri do duoc va vi tri doan truoc deu da trong vung sai so."""
        def ok(p):
            return (math.hypot(self.dich[0] - p[0], self.dich[1] - p[1]) < DAT_XY
                    and abs(wrap(self.dich[2] - p[2])) < DAT_TH)
        return ok(pose) and (self.p_doan is None or ok(self.p_doan))

    def lenh(self, pose, t, dt):
        """Tra ve (vrobot [x_dot, 0, theta_dot], tham chieu p_d(t), sai so p_d(t) - pose)."""
        qd = self.qd
        if not self.ghi or self.ghi[-1][1] != tuple(pose):
            self.ghi.append((t, tuple(pose)))
        pr_now, _, _ = qd.tai(t)
        e_that = np.array([pr_now[0] - pose[0], pr_now[1] - pose[1], wrap(pr_now[2] - pose[2])])
        self._doan_truoc(pose, t)
        self._hoc_he_so(pose)
        self.toi = t >= qd.T - TU_LUC and self.da_toi(pose)

        _, v_d, w_d = qd.tai(t + self.t_som)               # truyen thang: lay som (bu tre lenh)
        pr, _, _ = qd.tai(t - self.t_pose)                 # pose den tre: so voi tham chieu cung luc
        dx, dy = pr[0] - pose[0], pr[1] - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        e1, e2, e3 = c * dx + s * dy, -s * dx + c * dy, wrap(pr[2] - pose[2])
        # het T ma con lech ngang nhieu: xe khong di ngang duoc -> chinh tung nac
        # (chi khi da gan dich; con xa - vd vua bi chan, dang duoi theo - thi cu bam ve dich)
        d_dich = math.hypot(self.dich[0] - pose[0], self.dich[1] - pose[1])
        if (t >= qd.T and not self.toi and self.sua is None
                and ((d_dich < 0.15 and (abs(e2) > NGANG_MAX or t > qd.T + 1.0)) or t > qd.T + 3.0)):
            self.sua = SuaTungNac(self, t)
        if self.sua is not None and not self.toi:
            cmd = self.sua.lenh(pose, t)
            self.toi = self.sua.toi
            self.v = cmd
            self.ghi_lenh.append((t, cmd.copy()))
            self.lenh_cu.append((t, cmd.copy()))
            return cmd, pr_now, e_that
        k = self.ks
        v = v_d * math.cos(e3) + K1 * k * e1
        w = w_d + K2 * k * k * v_d * e2 + K3 * k * math.sin(e3)
        if v_d != 0.0 and v * v_d < 0 and abs(e1) < 0.05:
            v = 0.0                                       # xe chay truoc quy dao chut it: doi, khong de lui
        # gan dich thi khong chay nhanh hon muc kip phanh (vd vua bi chan, dang duoi theo quy dao)
        v_tran = max(abs(v_d) + 0.03, d_dich / (self.tre + 0.5))
        if abs(v) > v_tran:
            v = math.copysign(v_tran, v)
        cx = v * HE_SO_V / self.kv
        cw = w * HE_SO_W / self.kw

        # vung chet: tut sau quy dao -> phong to (giu ti le x_dot : theta_dot = giu do cong)
        kieu = 'xoay' if abs(cx) / U_MIN_X < 0.3 * abs(cw) / U_MIN_W else 'di'
        b = self.bw if kieu == 'xoay' else self.bv
        muc = math.hypot(cx / U_MIN_X, cw / U_MIN_W)
        gan_san = 0 < muc < 1.3 * b
        if (math.hypot(dx, dy) > BAM_XY or abs(e3) > BAM_TH) and 0 < muc < b:
            cx, cw = cx * b / muc, cw * b / muc
        cmd = np.array([cx, 0.0, cw])
        m = np.abs(cmd).max()
        if m > 1.0:
            cmd = cmd / m

        # xe ket -> tang boost; chay tot o gan muc toi thieu -> giam
        k_now = kieu if np.abs(cmd).max() > 0 and np.abs(self.v).max() > 0 else None
        if self.moc is None or t - self.moc[0] >= 0.5:
            if self.moc is not None and k_now is not None and self.moc[2] == k_now:
                q0 = self.moc[1]
                di = math.hypot(pose[0] - q0[0], pose[1] - q0[1])
                quay = abs(wrap(pose[2] - q0[2]))
                # dung im ma lenh dang o gan muc toi thieu -> vung chet -> tang boost;
                # lenh da lon ma van dung im -> xe bi chan (tay giu...) -> KHONG tang
                ket = di < 0.005 and quay < math.radians(1.0) and gan_san
                tot = gan_san and (di > 0.02 if k_now == 'di' else quay > math.radians(5.0))
                b = min(b * 1.3, BOOST_MAX) if ket else (max(b / 1.1, 1.0) if tot else b)
                if k_now == 'di':
                    self.bv = b
                else:
                    self.bw = b
            self.moc = (t, tuple(pose), k_now)

        self.v = cmd
        self.ghi_lenh.append((t, cmd.copy()))
        self.lenh_cu.append((t, cmd.copy()))
        while len(self.lenh_cu) > 2 and t - self.lenh_cu[0][0] > 1.0:
            self.lenh_cu.pop(0)
        return cmd, pr_now, e_that


def uoc_luong_tre(ghi, lenh):
    """Do tre tong (lenh -> xe chay -> pose ve) bang tuong quan cheo giua lenh da gui va van toc do tu pose.
    ghi: [(t, pose)] cac mau pose MOI ; lenh: [(t, cmd)] lenh da gui. Tra ve (tre_s, do_tin_cay) hoac (None, 0)."""
    if len(ghi) < 15 or len(lenh) < 15:
        return None, 0.0
    tg = np.array([g[0] for g in ghi])
    P = np.array([g[1] for g in ghi])
    tm = (tg[1:] + tg[:-1]) / 2
    dtt = np.diff(tg)
    ok = dtt > 1e-3
    thm = P[:-1, 2] + np.array([wrap(a) for a in np.diff(P[:, 2])]) / 2
    vm = (np.cos(thm) * np.diff(P[:, 0]) + np.sin(thm) * np.diff(P[:, 1]))[ok] / dtt[ok]
    wm = np.array([wrap(a) for a in np.diff(P[:, 2])])[ok] / dtt[ok]
    tm = tm[ok]
    tl = np.array([c[0] for c in lenh])
    C = np.array([c[1] for c in lenh])

    def tuong_quan(a, b):
        a, b = a - a.mean(), b - b.mean()
        n = math.sqrt(float((a * a).sum() * (b * b).sum()))
        return float((a * b).sum()) / n if n > 1e-9 else 0.0

    tot, L_tot = -2.0, None
    for L in np.arange(0.0, 0.801, 0.025):
        idx = np.clip(np.searchsorted(tl, tm - L, side='right') - 1, 0, len(tl) - 1)
        r = 0.0
        n = 0
        for kenh, meas in ((0, vm), (2, wm)):
            cmd = C[idx, kenh]
            if np.abs(cmd).max() > 0.05:
                r += tuong_quan(cmd, meas)
                n += 1
        if n and r / n > tot:
            tot, L_tot = r / n, float(L)
    return (L_tot, tot) if tot > 0.45 else (None, tot)


class SuaTungNac:
    """Het T ma chua vao vung sai so: xoay (hoac di) MOT NAC voi lenh khong doi, ngat khi vi tri DOAN TRUOC
    da toi muc tieu nac do, dung han cho pose on dinh roi do lai -> nac tiep. Khong phan hoi lien tuc
    nen khong bi dao dong vi do tre."""

    def __init__(self, bo, t):
        self.bo = bo
        self.toi = False
        self.nac = None                   # (kieu, dau, muc_tieu, t_bat_dau, lenh)
        self.t_cho = t + bo.tre + 0.2
        self.p_nac = None

    def lenh(self, pose, t):
        bo, G = self.bo, self.bo.dich
        p = bo.p_doan if bo.p_doan is not None else np.array(pose, float)
        if self.nac is not None:
            kieu, dau, muc, t0, c = self.nac
            if kieu == 'xoay':
                con = dau * wrap(muc - p[2])
            else:
                con = dau * (math.cos(pose[2]) * (muc[0] - p[0]) + math.sin(pose[2]) * (muc[1] - p[1]))
            if con <= 0 or t - self.t_nac > 3.0:
                self.nac = None
                self.t_cho = t + bo.tre + 0.2
                return np.zeros(3)
            if t - t0 > 0.4 + bo.tre:                         # het thoi gian cho phan hoi ma xe chua nhuc nhich
                q0 = self.p_nac
                if math.hypot(pose[0] - q0[0], pose[1] - q0[1]) < 0.003 and abs(wrap(pose[2] - q0[2])) < math.radians(1):
                    c = np.clip(c * 1.25, -0.6, 0.6)            # xe ket: tang lenh tu tu (toi da 0.6)
                self.nac = (kieu, dau, muc, t, c)
                self.p_nac = tuple(pose)
            return c
        if t < self.t_cho:
            return np.zeros(3)
        # do lai va chon nac tiep theo
        ex, ey = G[0] - pose[0], G[1] - pose[1]
        d = math.hypot(ex, ey)
        eth = wrap(G[2] - pose[2])
        if d < DAT_XY * 0.85 and abs(eth) < DAT_TH * 0.85:
            self.toi = True
            return np.zeros(3)
        self.p_nac = tuple(pose)
        self.t_nac = t
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        doc, ngang = c * ex + sn * ey, -sn * ex + c * ey          # sai so doc / ngang huong xe
        cmd_w = min(U_MIN_W * 1.1 * bo.bw, 0.6)
        cmd_v = min(U_MIN_X * 1.1 * bo.bv, 0.6)
        if d >= DAT_XY * 0.85:
            if abs(ngang) < 0.7 * DAT_XY:
                # lech ngang it: chi can tien/lui thang toi diem gan dich nhat, khong can xoay
                dau = 1.0 if doc > 0 else -1.0
                muc = (pose[0] + doc * c, pose[1] + doc * sn)
                self.nac = ('di', dau, muc, t, np.array([dau * cmd_v, 0.0, 0.0]))
            else:
                # xoay VUA DU de duong thang di qua vung dich (con lech ngang ~ 0.5 vung), toi hoac lui
                a = wrap(math.atan2(ey, ex) - pose[2])
                if abs(a) > math.pi / 2:
                    a = wrap(a + math.pi)
                quay = a - math.copysign(math.asin(min(1.0, 0.5 * DAT_XY / d)), a)
                dau = 1.0 if quay > 0 else -1.0
                self.nac = ('xoay', dau, pose[2] + quay, t, np.array([0.0, 0.0, dau * cmd_w]))
        else:
            dau = 1.0 if eth > 0 else -1.0
            self.nac = ('xoay', dau, G[2], t, np.array([0.0, 0.0, dau * cmd_w]))
        return self.nac[4]
EOF_XD
cat > $P/xe_den_diem/den_diem.py <<'EOF_XD'
# DI TOI DIEM DAT (x, y, theta) TREN BAN DO - VONG KIN THEO /XE/pose_ban_do
#   ros2 run xe_den_diem den_diem      -> dung ca x_dot, y_dot, theta_dot (toan huong)
#   ros2 run xe_den_diem den_diem_xe   -> chi x_dot, theta_dot (y_dot = 0, chay nhu xe that)
#   nhap: x y theta_do   (m, m, do; he ban do)
import csv
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64MultiArray

from xe_den_diem import dieu_khien as dk

XE = os.environ.get('XE', 'xe_that')
TAN_SO = 20.0
YEU_CAU_XY, YEU_CAU_TH = 0.05, math.radians(10.0)
LOG = os.path.expanduser('~/den_diem_log.csv')


class Xe(Node):
    def __init__(self):
        super().__init__('xe_den_diem')
        # lenh: tin cay, chi giu 1 lenh moi nhat (mang nghen thi khong don lenh cu)
        self.pub = self.create_publisher(Float64MultiArray, '/%s/vrobot' % XE,
                                         QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                                    history=HistoryPolicy.KEEP_LAST))
        # vi tri: best effort, chi lay ban moi nhat (mat 1 goi thi bo qua, khong cho gui lai -> it bi khung)
        self.create_subscription(Float64MultiArray, '/%s/pose_ban_do' % XE, self.on_pose,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                            history=HistoryPolicy.KEEP_LAST))
        self.lock = threading.Lock()
        self.pose, self.t_pose = None, 0.0

    def on_pose(self, m):
        if len(m.data) >= 3:
            with self.lock:
                self.pose, self.t_pose = (m.data[0], m.data[1], m.data[2]), time.monotonic()

    def lay_pose(self):
        with self.lock:
            return self.pose, time.monotonic() - self.t_pose

    def gui(self, v):
        self.pub.publish(Float64MultiArray(data=[float(q) + 0.0 for q in np.round(v, 4)]))

    def dung(self):
        for _ in range(3):
            self.gui(np.zeros(3))
            time.sleep(0.05)


def chay_toi(xe, dich, log, dk, bo):
    """Vong kin toi dich. Tra ve True neu dat yeu cau (< 5 cm, < 10 do)."""
    dt = 1.0 / TAN_SO
    bo.dat_lai()
    t0, t_in, lan = time.monotonic(), 0.0, 0
    while True:
        pose, tuoi = xe.lay_pose()
        if tuoi > 0.5:                                    # mat vi tri -> dung
            xe.gui(np.zeros(3))
            bo.dat_lai()
            print('  !!! mat /pose_ban_do %.1f s -> dung cho' % tuoi, flush=True)
            time.sleep(0.2)
            continue
        t = time.monotonic() - t0
        cmd, ex, ey, eth = bo.lenh(pose, dich, t, dt)
        xe.gui(cmd)
        log.writerow(['%.3f' % t, *('%.4f' % q for q in pose), *('%.4f' % q for q in dich), *('%.4f' % q for q in cmd)])
        if t >= t_in:
            print('  t=%5.1f  x=%.3f y=%.3f th=%6.1f do | con %.3f m %+6.1f do | vrobot=[%+.3f %+.3f %+.3f] boost %.2f %s'
                  % (t, pose[0], pose[1], math.degrees(pose[2]), math.hypot(ex, ey), math.degrees(eth), *cmd, bo.boost,
                     getattr(bo, 'pha', '')), flush=True)
            t_in += 0.5
        if bo.toi:
            xe.dung()
            time.sleep(0.8)                               # cho xe dung han, doc lai vi tri
            pose, _ = xe.lay_pose()
            ex, ey, eth = dk.sai_so(pose, dich)
            d = math.hypot(ex, ey)
            print('  dung tai x=%.3f y=%.3f th=%.1f do -> lech %.1f cm, %.1f do'
                  % (pose[0], pose[1], math.degrees(pose[2]), d * 100, math.degrees(eth)), flush=True)
            if d < YEU_CAU_XY and abs(eth) < YEU_CAU_TH:
                return True
            lan += 1
            if lan >= 3:
                return False
            print('  chua dat -> chinh lai (lan %d)' % lan, flush=True)
            bo.dat_lai()
        time.sleep(dt)


def main(dk=dk):
    rclpy.init(args=sys.argv)
    xe = Xe()
    ex_ = SingleThreadedExecutor()
    ex_.add_node(xe)
    threading.Thread(target=ex_.spin, daemon=True).start()
    print('Xe: /%s/vrobot, /%s/pose_ban_do   ROS_DOMAIN_ID=%s   | %s'
          % (XE, XE, os.environ.get('ROS_DOMAIN_ID', '0'), getattr(dk, 'MO_TA', 'toan huong: x_dot, y_dot, theta_dot')))
    bo = dk.BoDieuKhien()                                 # giu qua cac lan chay (nho muc 'boost' da hoc)
    t0 = time.monotonic()
    while xe.lay_pose()[0] is None and time.monotonic() - t0 < 10:
        time.sleep(0.1)
    if xe.lay_pose()[0] is None:
        print('Khong nhan duoc /%s/pose_ban_do -> kiem tra ROS_DOMAIN_ID' % XE)
        return
    if xe.count_publishers('/%s/vrobot' % XE) > 1:
        print('!!! Co %d node dang gui /%s/vrobot (co the cua nhom khac) -> xe se chay sai'
              % (xe.count_publishers('/%s/vrobot' % XE), XE))
    print('Nhap: x y theta   (m, m, do - he ban do)   |  p: xem vi tri  |  q: thoat  |  Ctrl+C khi dang chay: dung')
    f = open(LOG, 'a', newline='')
    log = csv.writer(f)
    try:
        while True:
            pose, _ = xe.lay_pose()
            s = input('\n[x=%.3f y=%.3f th=%.1f do] dich > ' % (pose[0], pose[1], math.degrees(pose[2]))).replace(',', ' ').split()
            if not s or s[0] == 'p':
                continue
            if s[0] == 'q':
                break
            try:
                x, y = float(s[0]), float(s[1])
                th = math.radians(float(s[2])) if len(s) > 2 else pose[2]
            except (ValueError, IndexError):
                print('  nhap: x y theta_do, vd 1.5 1.2 90')
                continue
            print('  DICH: x=%.3f y=%.3f th=%.1f do' % (x, y, math.degrees(th)))
            log.writerow(['t', 'x', 'y', 'th', 'x_dat', 'y_dat', 'th_dat', 'vx', 'vy', 'w'])
            try:
                ok = chay_toi(xe, (x, y, th), log, dk, bo)
                print('  ===> %s' % ('DAT (< 5 cm, < 10 do)' if ok else 'CHUA DAT'))
            except KeyboardInterrupt:
                print('\n  da dung.')
            finally:
                xe.dung()
                f.flush()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        xe.dung()
        f.close()
        print('\nDa dung xe. Log: %s' % LOG)
        if rclpy.ok():
            rclpy.shutdown()
EOF_XD
cat > $P/xe_den_diem/den_diem_xe.py <<'EOF_XD'
# DI TOI DIEM DAT CHI BANG x_dot VA theta_dot (y_dot = 0) - chay nhu xe that
#   ros2 run xe_den_diem den_diem_xe   -> nhap: x y theta_do   (m, m, do; he ban do)
from xe_den_diem import den_diem, dieu_khien_xe


def main():
    den_diem.main(dieu_khien_xe)


if __name__ == '__main__':
    main()
EOF_XD
cat > $P/xe_den_diem/den_diem_T.py <<'EOF_XD'
# DI TOI (x, y, theta) TRONG DUNG THOI GIAN T - xe toan huong (x_dot, y_dot, theta_dot)
#   ros2 run xe_den_diem den_diem_T   -> nhap: x y theta_do T   (m, m, do, giay; he ban do 0..2.4 m)
#                                        bo T (chi nhap x y theta) -> chay nhanh nhat co the (T = T toi thieu)
#   Xe vua lot vao vung sai so (< 4 cm, < 8 do; yeu cau 5 cm / 10 do) la dung ngay.
#   p: xem vi tri | v: ve do thi lan chay cuoi | k: xem he so da hoc | q: thoat | Ctrl+C khi dang chay: dung
import csv
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor

from xe_den_diem import quy_dao_T as qd
from xe_den_diem.den_diem import XE, Xe

TAN_SO = 20.0
YEU_CAU_XY, YEU_CAU_TH = 0.05, math.radians(10.0)
CHO_THEM = 3.0                                   # s: sau T toi da chinh them chung nay roi dung
LOG = os.path.expanduser('~/den_diem_T_lan_cuoi.csv')
HINH = os.path.expanduser('~/den_diem_T_lan_cuoi.png')
FILE_HOC = os.path.expanduser('~/.xe_den_diem_T.json')


def doc_hoc(bo):
    try:
        with open(FILE_HOC) as f:
            d = json.load(f)
        bo.kv, bo.kw, bo.bv, bo.bw = (float(d[k]) for k in ('kv', 'kw', 'bv', 'bw'))
    except (OSError, ValueError, KeyError):
        pass


def luu_hoc(bo):
    try:
        with open(FILE_HOC, 'w') as f:
            json.dump({'kv': bo.kv, 'kw': bo.kw, 'bv': bo.bv, 'bw': bo.bw}, f)
    except OSError:
        pass


def lech(pose, dich):
    return math.hypot(dich[0] - pose[0], dich[1] - pose[1]), qd.wrap(dich[2] - pose[2])


def chay(xe, bo, dich, T):
    pose0, _ = xe.lay_pose()
    bo.bat_dau(pose0, dich, T)
    dt = 1.0 / TAN_SO
    f = open(LOG, 'w', newline='')
    log = csv.writer(f)
    log.writerow(['t', 'x', 'y', 'th', 'x_d', 'y_d', 'th_d', 'vx', 'vy', 'w', 'T'])
    t0 = time.monotonic()
    t_in, t_dat, luc_T, ly_do = 0.0, None, None, ''
    try:
        while True:
            t = time.monotonic() - t0
            pose, tuoi = xe.lay_pose()
            if tuoi > 0.5:
                ly_do = 'MAT /pose_ban_do %.1f s -> dung' % tuoi
                break
            if not (-0.15 <= pose[0] <= qd.BAN_DO + 0.15 and -0.15 <= pose[1] <= qd.BAN_DO + 0.15):
                ly_do = 'XE RA NGOAI BAN DO -> dung'
                break
            cmd, pr, e = bo.lenh(pose, t, dt)
            xe.gui(cmd)
            log.writerow(['%.3f' % t, *('%.4f' % q for q in pose), *('%.4f' % q for q in pr),
                          *('%.4f' % q for q in cmd), '%.2f' % T])
            d, dth = lech(pose, dich)
            if t_dat is None and d < YEU_CAU_XY and abs(dth) < YEU_CAU_TH:
                t_dat = t
            if luc_T is None and t >= T:
                luc_T = (d, dth)
                print('  ---- t = T = %.1f s: x=%.3f y=%.3f th=%.1f do -> lech dich %.1f cm, %.1f do'
                      % (T, pose[0], pose[1], math.degrees(pose[2]), d * 100, math.degrees(dth)), flush=True)
            if t >= t_in:
                print('  t=%5.1f | xe x=%.3f y=%.3f th=%6.1f | mau x=%.3f y=%.3f th=%6.1f | lech mau %4.1f cm %+5.1f do'
                      ' | vrobot=[%+.2f %+.2f %+.2f]'
                      % (t, pose[0], pose[1], math.degrees(pose[2]), pr[0], pr[1], math.degrees(pr[2]),
                         math.hypot(e[0], e[1]) * 100, math.degrees(e[2]), *cmd), flush=True)
                t_in += 0.5
            if bo.toi:
                print('  >>> lot vao vung sai so luc t = %.2f s -> DUNG' % t, flush=True)
                break
            if t > T + CHO_THEM:
                ly_do = 'qua T + %.0f s van chua toi -> dung' % CHO_THEM
                break
            time.sleep(dt)
    finally:
        xe.dung()
        f.close()
    if ly_do:
        print('  !!! ' + ly_do)
    time.sleep(0.8)
    pose, _ = xe.lay_pose()
    d, dth = lech(pose, dich)
    if t_dat is None and d < YEU_CAU_XY and abs(dth) < YEU_CAU_TH:
        t_dat = time.monotonic() - t0
    print('  ===== KET QUA  (T dat = %.1f s)' % T)
    if luc_T:
        print('    tai t = T      : lech %.1f cm, %.1f do' % (luc_T[0] * 100, math.degrees(luc_T[1])))
    print('    toi noi (<5 cm, <10 do) luc: %s' % ('%.1f s  (%+.1f s so voi T)' % (t_dat, t_dat - T) if t_dat else 'CHUA'))
    print('    dung han       : x=%.3f y=%.3f th=%.1f do -> lech %.1f cm, %.1f do  %s'
          % (pose[0], pose[1], math.degrees(pose[2]), d * 100, math.degrees(dth),
             'DAT' if d < YEU_CAU_XY and abs(dth) < YEU_CAU_TH else 'CHUA DAT'))
    print('    hoc duoc: toc do that/du tinh  di %.2f  xoay %.2f  (log: %s, ve: go v)' % (bo.kv, bo.kw, LOG))
    luu_hoc(bo)


def ve():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  can matplotlib: sudo apt install python3-matplotlib')
        return
    try:
        a = np.genfromtxt(LOG, delimiter=',', names=True)
    except OSError:
        print('  chua co lan chay nao')
        return
    T = float(a['T'][0])
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for k, (ten, m, dv) in enumerate([('x', 'x_d', 'm'), ('y', 'y_d', 'm'), ('th', 'th_d', 'do')]):
        g = ax.flat[k]
        q, qd_ = a[ten], a[m]
        if ten == 'th':
            q, qd_ = np.degrees(np.unwrap(q)), np.degrees(np.unwrap(qd_))
        g.plot(a['t'], qd_, '--', label='quy dao mau')
        g.plot(a['t'], q, label='xe that')
        g.axvline(T, color='r', lw=0.8, label='T')
        g.set_xlabel('t (s)')
        g.set_ylabel('%s (%s)' % (ten, dv))
        g.grid(alpha=0.3)
        g.legend()
    g = ax.flat[3]
    g.plot(a['x_d'], a['y_d'], '--', label='quy dao mau')
    g.plot(a['x'], a['y'], label='xe that')
    g.plot(a['x_d'][-1], a['y_d'][-1], 'r*', ms=12, label='dich')
    g.set_xlim(0, qd.BAN_DO)
    g.set_ylim(0, qd.BAN_DO)
    g.set_aspect('equal')
    g.set_xlabel('x (m)')
    g.set_ylabel('y (m)')
    g.grid(alpha=0.3)
    g.legend()
    fig.suptitle('Di toi diem dat trong T = %.1f s' % T)
    fig.tight_layout()
    fig.savefig(HINH, dpi=120)
    print('  da luu do thi: %s' % HINH)


def main():
    rclpy.init(args=sys.argv)
    xe = Xe()
    ex_ = SingleThreadedExecutor()
    ex_.add_node(xe)
    threading.Thread(target=ex_.spin, daemon=True).start()
    print('Xe: /%s/vrobot, /%s/pose_ban_do   ROS_DOMAIN_ID=%s   | ban do 0..%.1f m'
          % (XE, XE, os.environ.get('ROS_DOMAIN_ID', '0'), qd.BAN_DO))
    t0 = time.monotonic()
    while xe.lay_pose()[0] is None and time.monotonic() - t0 < 10:
        time.sleep(0.1)
    if xe.lay_pose()[0] is None:
        print('Khong nhan duoc /%s/pose_ban_do -> kiem tra ROS_DOMAIN_ID' % XE)
        return
    if xe.count_publishers('/%s/vrobot' % XE) > 1:
        print('!!! Co %d node dang gui /%s/vrobot (co the cua nhom khac) -> xe se chay sai'
              % (xe.count_publishers('/%s/vrobot' % XE), XE))
    bo = qd.BoDieuKhienT()
    doc_hoc(bo)
    print('Nhap: x y theta T   (m, m, do, giay; bo T = nhanh nhat)  |  p: vi tri  |  v: ve do thi  |  k: he so hoc'
          '  |  q: thoat')
    try:
        while True:
            pose, _ = xe.lay_pose()
            s = input('\n[x=%.3f y=%.3f th=%.1f do] x y theta T > '
                      % (pose[0], pose[1], math.degrees(pose[2]))).replace(',', ' ').split()
            if not s or s[0] == 'p':
                continue
            if s[0] == 'q':
                break
            if s[0] == 'v':
                ve()
                continue
            if s[0] == 'k':
                print('  toc do that/du tinh: di %.2f, xoay %.2f | boost vung chet: di %.2f, xoay %.2f'
                      % (bo.kv, bo.kw, bo.bv, bo.bw))
                continue
            try:
                x, y, th = float(s[0]), float(s[1]), math.radians(float(s[2]))
                T = float(s[3]) if len(s) > 3 else None
            except (ValueError, IndexError):
                print('  nhap: x y theta_do T   vd: 1.5 1.2 90 6   (bo T -> chay nhanh nhat)')
                continue
            loi, canh_bao, t_min, ly_do = qd.kiem_tra(pose, (x, y, th), T, bo.kv, bo.kw)
            if loi:
                print('  KHONG CHAY: ' + loi)
                continue
            if T is None:
                T = t_min
            for c in canh_bao:
                print('  canh bao: ' + c)
            print('  DICH: x=%.3f y=%.3f th=%.1f do trong T=%.1f s  (T toi thieu %.1f s do %s)'
                  % (x, y, math.degrees(th), T, t_min, ly_do))
            try:
                chay(xe, bo, (x, y, th), T)
            except KeyboardInterrupt:
                print('\n  da dung.')
            finally:
                xe.dung()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        xe.dung()
        print('\nDa dung xe.')
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
EOF_XD
cat > $P/xe_den_diem/den_diem_xe_T.py <<'EOF_XD'
# DI TOI (x, y, theta) DUNG SAU T GIAY - CHI x_dot VA theta_dot (y_dot = 0, nhu xe that)
#   ros2 run xe_den_diem den_diem_xe_T
#   B1: TINH TRUOC QUY DAO hop voi T (duong di + luat thoi gian het dung T giay)
#   B2: BAM QUY DAO do (vong kin theo /XE/pose_ban_do) -> toi dich luc t = T
#   Lenh:  x y theta_do T     chay (bo T -> nhanh nhat)       xem x y theta_do T   chi tinh + ve quy dao, KHONG chay
#          kb [file]          chay kich ban (moi buoc bam Enter)   p | v | k | n <ghi chu> | q
#   Ban do 3.2 x 3.2 m, goc (0,0) o goc ban do (xe dat o goc: x=0 y=0 theta=0); dich trong 0..2.4 m
#   MOI LAN CHAY TU LUU vao ~/khao_sat_xe_T/: lan_XX.csv, quy_dao_XX.csv, tong_hop.csv, ghi_chu.txt
import csv
import json
import math
import os
import shutil
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor

from xe_den_diem import quy_dao_xe_T as qx
from xe_den_diem.den_diem import XE, Xe

TAN_SO = 10.0                                    # Hz: gui lenh 10 lan/s (= tan so pose_ban_do)
YEU_CAU_XY, YEU_CAU_TH = 0.05, math.radians(10.0)
CHO_THEM = 5.0                                   # s: het T toi da chinh them chung nay roi dung
# mat pose (lidar chap chon):
MAT_MU = 0.35                                    # s: pose cu hon -> chay tiep theo quy dao da tinh (khong phan hoi)
MAT_CHO = 1.5                                    # s: cu hon nua -> dung xe, cho pose ve
MAT_HUY = 5.0                                    # s: van chua co -> huy lan chay
NHAY_XY, NHAY_TH = 0.25, math.radians(30)        # pose nhay xa hon muc nay trong 1 mau -> coi la loi dinh vi, bo qua
LOG = os.path.expanduser('~/den_diem_xe_T_lan_cuoi.csv')
LOG_QD = os.path.expanduser('~/den_diem_xe_T_quy_dao.csv')
HINH = os.path.expanduser('~/den_diem_xe_T_lan_cuoi.png')
HINH_QD = os.path.expanduser('~/den_diem_xe_T_quy_dao.png')
FILE_HOC = os.path.expanduser('~/.xe_den_diem_xe_T_%s_d%s.json' % (XE, os.environ.get('ROS_DOMAIN_ID', '0')))  # moi xe 1 file
KHAO_SAT = os.path.expanduser('~/khao_sat_xe_T')
KICH_BAN = os.path.expanduser('~/kich_ban_xe_T.txt')
KICH_BAN_MAU = """# KICH BAN THU: moi dong  x y theta_do T   (bo T = nhanh nhat). Dong bat dau bang # bi bo qua.
# Xe bat dau o goc ban do (0, 0, 0). Sua cac diem cho tranh vat can trong phong.
0.8 0.3 0 12
1.6 0.3 0 6
1.0 0.3 0 5
1.6 0.3 0 5
1.0 0.3 0 10
1.6 0.3 0 10
2.0 1.0 90 10
1.4 1.6 180 10
0.6 1.2 -90 12
0.6 0.6 -90 8
1.2 0.6 0 10
"""
COT_TONG_HOP = ['lan', 'gio', 'x0', 'y0', 'th0_do', 'x', 'y', 'th_do', 'T', 'T_min', 'duong',
                'quang_duong_m', 'tong_goc_quay_do', 'v_max_ms', 'w_max_rads',
                'lech_tai_T_cm', 'lech_tai_T_do', 't_vao_s', 't_dung_s', 'x_cuoi', 'y_cuoi', 'th_cuoi_do',
                'lech_cuoi_cm', 'lech_cuoi_do', 'dat', 'chinh_tung_nac', 'kv', 'kw', 'bv', 'bw', 'tre_s',
                'tre_lan_nay_s', 'mat_pose_s', 'so_lan_mat_pose', 'ly_do_dung']


# ===================================================================== luu tru
def so_lan_da_luu():
    th = os.path.join(KHAO_SAT, 'tong_hop.csv')
    return sum(1 for _ in open(th)) - 1 if os.path.exists(th) else 0


def ghi_chu(dong):
    try:
        os.makedirs(KHAO_SAT, exist_ok=True)
        n = so_lan_da_luu()
        with open(os.path.join(KHAO_SAT, 'ghi_chu.txt'), 'a') as f:
            f.write('sau lan %02d [%s]: %s\n' % (n, time.strftime('%H:%M:%S'), dong))
        return n
    except OSError as e:
        print('  khong ghi duoc: %s' % e)
        return None


def luu_khao_sat(dong):
    """Chep log + quy dao lan nay thanh lan_XX.csv, quy_dao_XX.csv va them 1 dong vao tong_hop.csv."""
    try:
        os.makedirs(KHAO_SAT, exist_ok=True)
        th = os.path.join(KHAO_SAT, 'tong_hop.csv')
        moi = not os.path.exists(th)
        n = so_lan_da_luu() + 1
        shutil.copy(LOG, os.path.join(KHAO_SAT, 'lan_%02d.csv' % n))
        shutil.copy(LOG_QD, os.path.join(KHAO_SAT, 'quy_dao_%02d.csv' % n))
        with open(th, 'a', newline='') as f:
            w = csv.writer(f)
            if moi:
                w.writerow(COT_TONG_HOP)
            w.writerow([n] + dong)
        if os.path.exists(FILE_HOC):
            shutil.copy(FILE_HOC, os.path.join(KHAO_SAT, 'he_so_hoc.json'))
        return n
    except OSError as e:
        print('  (khong luu duoc khao sat: %s)' % e)
        return None


def doc_hoc(bo):
    try:
        with open(FILE_HOC) as f:
            d = json.load(f)
        bo.kv, bo.kw, bo.bv, bo.bw = (float(d[k]) for k in ('kv', 'kw', 'bv', 'bw'))
        bo.dat_tre(float(d['tre']))
    except (OSError, ValueError, KeyError):
        pass


def luu_hoc(bo):
    try:
        with open(FILE_HOC, 'w') as f:
            json.dump({'kv': bo.kv, 'kw': bo.kw, 'bv': bo.bv, 'bw': bo.bw, 'tre': bo.tre}, f)
    except OSError:
        pass


def dung_an_toan(xe):
    try:
        xe.dung()
    except Exception:                                  # rclpy da tat (Ctrl+C) -> bo qua
        pass


def lech(pose, dich):
    return math.hypot(dich[0] - pose[0], dich[1] - pose[1]), qx.wrap(dich[2] - pose[2])


# ===================================================================== loc pose
class LocPose:
    """Bo pose nhay bat thuong (lidar dinh vi sai 1 mau) va do tuoi cua pose tot cuoi cung."""

    def __init__(self, xe):
        self.xe = xe
        self.p_tho = None
        self.p_tot, self.t_tot = None, time.monotonic()
        self.t_nhay = None

    def lay(self):
        p, tuoi = self.xe.lay_pose()
        bay_gio = time.monotonic()
        if p is not None and p != self.p_tho:
            self.p_tho = p
            moi = True
            if self.p_tot is not None:
                nhay = (math.hypot(p[0] - self.p_tot[0], p[1] - self.p_tot[1]) > NHAY_XY
                        or abs(qx.wrap(p[2] - self.p_tot[2])) > NHAY_TH)
                if nhay:
                    self.t_nhay = self.t_nhay or bay_gio
                    moi = bay_gio - self.t_nhay > 1.0              # nhay ma giu nguyen > 1 s -> chap nhan
            if moi:
                self.p_tot, self.t_tot, self.t_nhay = p, bay_gio - tuoi, None
        return self.p_tot, bay_gio - self.t_tot


# ===================================================================== chay
def chay(xe, bo, qd, dich, t_min):
    T = qd.T
    loc = LocPose(xe)
    pose0, _ = loc.lay()
    L, R, vmax, wmax, doi = qd.thong_tin()
    bo.bat_dau(qd, dich)
    dt = 1.0 / TAN_SO
    f = open(LOG, 'w', newline='')
    log = csv.writer(f)
    log.writerow(['t', 'x', 'y', 'th', 'x_d', 'y_d', 'th_d', 'vx', 'vy', 'w', 'T', 'nac', 'tuoi_pose'])
    t0 = time.monotonic()
    t_in, t_dat, luc_T, ly_do, t = 0.0, None, None, '', 0.0
    mat_tong, mat_lan, dang_mat = 0.0, 0, False
    try:
        while True:
            t = time.monotonic() - t0
            pose, tuoi = loc.lay()
            if tuoi > MAT_HUY:
                ly_do = 'MAT /pose_ban_do %.1f s -> huy' % tuoi
                break
            if not (-0.2 <= pose[0] <= qx.BAN_DO and -0.2 <= pose[1] <= qx.BAN_DO):
                ly_do = 'XE RA NGOAI BAN DO -> dung'
                break
            if tuoi > MAT_MU:
                if not dang_mat:
                    mat_lan += 1
                    dang_mat = True
                    print('  ... mat pose luc t=%.1f s -> %s' % (t, 'chay theo quy dao da tinh'), flush=True)
                mat_tong += dt
                if tuoi > MAT_CHO:
                    cmd = np.zeros(3)                              # mat lau: dung cho pose ve
                else:
                    cmd = bo.lenh_mu(t)                            # mat ngan: chay theo quy dao da tinh
                pr, _, _ = qd.tai(t)
                e = np.array([pr[0] - pose[0], pr[1] - pose[1], qx.wrap(pr[2] - pose[2])])
            else:
                if dang_mat:
                    dang_mat = False
                    print('  ... co pose lai luc t=%.1f s' % t, flush=True)
                cmd, pr, e = bo.lenh(pose, t, dt)
                if bo.toi:
                    xe.dung()
                    print('  >>> vao vung sai so luc t = %.2f s (T = %.1f s) -> DUNG' % (t, T), flush=True)
                    ly_do = 'vao vung sai so'
                    break
            cmd[1] = 0.0                                           # y_dot luon = 0
            xe.gui(cmd)
            log.writerow(['%.3f' % t, *('%.4f' % q for q in pose), *('%.4f' % q for q in pr),
                          *('%.4f' % q for q in cmd), '%.2f' % T, 1 if bo.sua is not None else 0, '%.2f' % tuoi])
            d, dth = lech(pose, dich)
            if t_dat is None and tuoi <= MAT_MU and d < YEU_CAU_XY and abs(dth) < YEU_CAU_TH:
                t_dat = t
            if luc_T is None and t >= T:
                luc_T = (d, dth)
                print('  ---- t = T = %.1f s: x=%.3f y=%.3f th=%.1f do -> lech dich %.1f cm, %.1f do'
                      % (T, pose[0], pose[1], math.degrees(pose[2]), d * 100, math.degrees(dth)), flush=True)
            if t >= t_in:
                print('  t=%5.1f | xe x=%.3f y=%.3f th=%6.1f | mau x=%.3f y=%.3f th=%6.1f | lech mau %4.1f cm %+5.1f do'
                      ' | vrobot=[%+.2f %+.2f %+.2f]%s'
                      % (t, pose[0], pose[1], math.degrees(pose[2]), pr[0], pr[1], math.degrees(pr[2]),
                         math.hypot(e[0], e[1]) * 100, math.degrees(e[2]), *cmd,
                         '  (chinh tung nac)' if bo.sua is not None else ('  (mat pose)' if dang_mat else '')),
                      flush=True)
                t_in += 0.5
            if t > T + CHO_THEM:
                ly_do = 'qua T + %.0f s van chua vao vung sai so -> dung' % CHO_THEM
                break
            time.sleep(max(0.0, t0 + t + dt - time.monotonic()))
    finally:
        dung_an_toan(xe)
        f.close()
    t_dung = t
    if ly_do and ly_do != 'vao vung sai so':
        print('  !!! ' + ly_do)
    time.sleep(0.8)
    pose, _ = loc.lay()
    d, dth = lech(pose, dich)
    if luc_T is None:
        luc_T = (d, dth)
    Lt, tc = bo.hoc_tre()
    dat = d < YEU_CAU_XY and abs(dth) < YEU_CAU_TH
    print('  ===== KET QUA  (T dat = %.1f s, duong: %s)' % (T, qd.ten))
    print('    tai t = T          : lech %.1f cm, %.1f do' % (luc_T[0] * 100, math.degrees(luc_T[1])))
    print('    vao (<5 cm, <10 do): %s' % ('luc %.1f s  (%+.1f s so voi T)' % (t_dat, t_dat - T) if t_dat else '-'))
    print('    dung han           : x=%.3f y=%.3f th=%.1f do -> lech %.1f cm, %.1f do  %s'
          % (pose[0], pose[1], math.degrees(pose[2]), d * 100, math.degrees(dth), 'DAT' if dat else 'CHUA DAT'))
    if mat_lan:
        print('    mat pose           : %d lan, tong %.1f s' % (mat_lan, mat_tong))
    print('    hoc duoc: toc do that/du tinh di %.2f xoay %.2f | do tre %.2f s%s'
          % (bo.kv, bo.kw, bo.tre, ' (lan nay do duoc %.2f s)' % Lt if Lt is not None else ''))
    luu_hoc(bo)
    n = luu_khao_sat([
        time.strftime('%H:%M:%S'), '%.3f' % pose0[0], '%.3f' % pose0[1], '%.1f' % math.degrees(pose0[2]),
        '%.3f' % dich[0], '%.3f' % dich[1], '%.1f' % math.degrees(dich[2]), '%.2f' % T, '%.2f' % t_min, qd.ten,
        '%.3f' % L, '%.1f' % math.degrees(R), '%.3f' % vmax, '%.3f' % wmax,
        '%.1f' % (luc_T[0] * 100), '%.1f' % math.degrees(luc_T[1]), '%.2f' % t_dat if t_dat is not None else '',
        '%.2f' % t_dung, '%.3f' % pose[0], '%.3f' % pose[1], '%.1f' % math.degrees(pose[2]),
        '%.1f' % (d * 100), '%.1f' % math.degrees(dth), int(dat), int(bo.sua is not None),
        '%.3f' % bo.kv, '%.3f' % bo.kw, '%.3f' % bo.bv, '%.3f' % bo.bw, '%.3f' % bo.tre,
        '%.3f' % Lt if Lt is not None else '', '%.1f' % mat_tong, mat_lan, ly_do or 'dung'])
    if n:
        print('    >>> da luu lan %02d vao %s  (co gi la thi go:  n <ghi chu>)' % (n, KHAO_SAT))


def luu_quy_dao(qd):
    B = qd.bang()
    with open(LOG_QD, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'x_d', 'y_d', 'th_d', 'v_d', 'w_d'])
        for r in B:
            w.writerow(['%.3f' % r[0]] + ['%.4f' % q for q in r[1:]])


def lap_quy_dao(xe, bo, x, y, th_do, T, hoi=True):
    """B1: tinh truoc quy dao hop voi T. Tra ve (qd, t_min) hoac (None, None)."""
    dich = (x, y, math.radians(th_do))
    loi = qx.kiem_tra_dich(dich)
    if loi:
        print('  KHONG CHAY: ' + loi)
        return None, None
    pose, tuoi = LocPose(xe).lay()
    if pose is None or tuoi > 1.0:
        print('  KHONG CHAY: chua co /%s/pose_ban_do (%.1f s) -> doi lidar' % (XE, tuoi))
        return None, None
    if not (-0.15 <= pose[0] <= qx.BAN_DO and -0.15 <= pose[1] <= qx.BAN_DO):
        print('  KHONG CHAY: vi tri xe bao ve (%.2f, %.2f) NAM NGOAI BAN DO -> lidar dang dinh vi sai.'
              ' Doi pose on dinh roi go p de xem lai.' % (pose[0], pose[1]))
        return None, None
    qd, t_min, _ = qx.ke_hoach(pose, dich, bo.kv, bo.kw)
    if qd is None:
        print('  KHONG CHAY: khong tim duoc duong di nam trong ban do')
        return None, None
    if T is None:
        T = t_min
    if T < t_min:
        print('  T = %.1f s qua ngan voi xe nay -> T toi thieu %.1f s (duong: %s)' % (T, t_min, qd.ten))
        if not hoi:
            return None, t_min
        if t_min > 30:
            print('  !!! T toi thieu rat lon (%.0f s) - kiem tra lai vi tri xe (lidar?) truoc khi chay.' % t_min)
            tl = input('  go T moi (so) hoac n de bo qua : ').strip()
        else:
            tl = input('  Enter = chay voi T = %.1f s | go so khac = T moi | n = bo qua : ' % t_min).strip()
        try:
            T2 = t_min if tl == '' and t_min <= 30 else float(tl)
        except ValueError:
            T2 = None
        ghi_chu('dich %.2f %.2f %.0f T=%.1f bi tu choi (T_min %.1f) -> %s'
                % (x, y, th_do, T, t_min, 'chay T=%.1f' % T2 if T2 and T2 >= t_min else 'bo qua'))
        if T2 is None or T2 < t_min:
            print('  bo qua.')
            return None, t_min
        T = T2
    qd.dat_T(T)
    L, R, vmax, wmax, doi = qd.thong_tin()
    print('  QUY DAO (tinh truoc): %s | dai %.2f m, quay %.0f do%s | v max %.2f m/s, w max %.2f rad/s | T = %.1f s'
          ' (toi thieu %.1f s)' % (qd.ten, L, math.degrees(R), ', %d lan doi chieu' % doi if doi else '', vmax, wmax,
                                    T, t_min))
    luu_quy_dao(qd)
    return qd, t_min


def chay_mot_lan(xe, bo, x, y, th_do, T):
    qd, t_min = lap_quy_dao(xe, bo, x, y, th_do, T)
    if qd is None:
        return
    try:
        chay(xe, bo, qd, (x, y, math.radians(th_do)), t_min)
    except KeyboardInterrupt:
        dung_an_toan(xe)
        print('\n  da dung (Ctrl+C) - lan nay khong luu.')
        ghi_chu('dich %.2f %.2f %.0f T=%.1f: dung bang Ctrl+C' % (x, y, th_do, qd.T))
    finally:
        dung_an_toan(xe)


def kich_ban(xe, bo, ten_file):
    if not os.path.exists(ten_file):
        with open(ten_file, 'w') as f:
            f.write(KICH_BAN_MAU)
        print('  da tao kich ban mau: %s (sua bang: nano %s)' % (ten_file, ten_file))
    buoc = []
    for dong in open(ten_file):
        dong = dong.split('#')[0].replace(',', ' ').split()
        if len(dong) >= 3:
            try:
                buoc.append((float(dong[0]), float(dong[1]), float(dong[2]), float(dong[3]) if len(dong) > 3 else None))
            except ValueError:
                pass
    print('  KICH BAN %s: %d buoc' % (ten_file, len(buoc)))
    for i, (x, y, th, T) in enumerate(buoc, 1):
        pose, _ = xe.lay_pose()
        tl = input('\n  [buoc %d/%d] %.2f %.2f %.0f T=%s  (xe dang o %.2f %.2f %.0f do)  Enter = chay | s = bo qua | q = dung : '
                   % (i, len(buoc), x, y, th, '%.1f' % T if T else 'nhanh nhat', pose[0], pose[1],
                      math.degrees(pose[2]))).strip().lower()
        if tl == 'q':
            break
        if tl == 's':
            ghi_chu('kich ban buoc %d bo qua' % i)
            continue
        chay_mot_lan(xe, bo, x, y, th, T)
    print('  het kich ban.')


# ===================================================================== do thi
def _plt():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print('  can matplotlib: sudo apt install python3-matplotlib')
        return None


def _ban_do(g, plt):
    g.add_patch(plt.Rectangle((0, 0), qx.VUNG_DICH, qx.VUNG_DICH, fill=False, ls=':', color='gray'))
    g.set_xlim(-0.1, qx.BAN_DO)
    g.set_ylim(-0.1, qx.BAN_DO)
    g.invert_xaxis()                                     # giong hinh ban do: goc (0,0) o goc tren ben phai,
    g.invert_yaxis()                                     #   x huong sang trai, y huong xuong
    g.set_aspect('equal')
    g.set_xlabel('x (m)')
    g.set_ylabel('y (m)')
    g.grid(alpha=0.3)


def ve_quy_dao(qd, file):
    plt = _plt()
    if plt is None:
        return
    B = qd.bang()
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    g = ax[0]
    _ban_do(g, plt)
    g.plot(B[:, 1], B[:, 2], 'C0-', label='duong di tinh truoc')
    for i in np.linspace(0, len(B) - 1, 10).astype(int):
        g.arrow(B[i, 1], B[i, 2], 0.08 * math.cos(B[i, 3]), 0.08 * math.sin(B[i, 3]), head_width=0.03, color='C0')
    g.plot(B[-1, 1], B[-1, 2], 'r*', ms=12, label='dich')
    g.legend(loc='lower left')
    g.set_title(qd.ten)
    ax[1].plot(B[:, 0], B[:, 4], 'C0')
    ax[1].set_xlabel('t (s)')
    ax[1].set_ylabel('v_d (m/s)  (am = lui)')
    ax[1].grid(alpha=0.3)
    ax[2].plot(B[:, 0], B[:, 5], 'C1')
    ax[2].set_xlabel('t (s)')
    ax[2].set_ylabel('w_d (rad/s)')
    ax[2].grid(alpha=0.3)
    fig.suptitle('Quy dao tinh truoc: het dung T = %.1f s' % qd.T)
    fig.tight_layout()
    fig.savefig(file, dpi=110)
    print('  da luu hinh quy dao: %s' % file)


def ve():
    plt = _plt()
    if plt is None:
        return
    try:
        a = np.genfromtxt(LOG, delimiter=',', names=True)
    except OSError:
        print('  chua co lan chay nao')
        return
    T = float(a['T'][0])
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    for k, (ten, m, dv) in enumerate([('x', 'x_d', 'm'), ('y', 'y_d', 'm'), ('th', 'th_d', 'do')]):
        g = ax.flat[k]
        q, qd_ = a[ten], a[m]
        if ten == 'th':
            q, qd_ = np.degrees(np.unwrap(q)), np.degrees(np.unwrap(qd_))
        g.plot(a['t'], qd_, '--', label='quy dao tinh truoc')
        g.plot(a['t'], q, label='xe that')
        g.axvline(T, color='r', lw=0.8, label='T')
        g.set_xlabel('t (s)')
        g.set_ylabel('%s (%s)' % (ten, dv))
        g.grid(alpha=0.3)
        g.legend()
    g = ax.flat[3]
    _ban_do(g, plt)
    g.plot(a['x_d'], a['y_d'], '--', label='quy dao tinh truoc')
    g.plot(a['x'], a['y'], label='xe that')
    for i in np.linspace(0, len(a) - 1, 8).astype(int):
        g.arrow(a['x'][i], a['y'][i], 0.08 * math.cos(a['th'][i]), 0.08 * math.sin(a['th'][i]),
                head_width=0.03, color='C1')
    g.plot(a['x_d'][-1], a['y_d'][-1], 'r*', ms=12, label='dich')
    g.legend(loc='lower left')
    fig.suptitle('Di toi diem dat sau T = %.1f s (chi x_dot, theta_dot)' % T)
    fig.tight_layout()
    fig.savefig(HINH, dpi=120)
    print('  da luu do thi: %s' % HINH)


# ===================================================================== main
def doc_so(s):
    x, y, th = float(s[0]), float(s[1]), float(s[2])
    return x, y, th, (float(s[3]) if len(s) > 3 else None)


def main():
    rclpy.init(args=sys.argv)
    xe = Xe()
    ex_ = SingleThreadedExecutor()
    ex_.add_node(xe)
    def quay():
        try:
            ex_.spin()
        except Exception:                                  # tat chuong trinh -> bo qua
            pass
    threading.Thread(target=quay, daemon=True).start()
    print('Xe: /%s/vrobot, /%s/pose_ban_do   ROS_DOMAIN_ID=%s | chi x_dot, theta_dot | gui lenh %.0f Hz'
          % (XE, XE, os.environ.get('ROS_DOMAIN_ID', '0'), TAN_SO))
    t0 = time.monotonic()
    while xe.lay_pose()[0] is None and time.monotonic() - t0 < 10:
        time.sleep(0.1)
    if xe.lay_pose()[0] is None:
        print('Khong nhan duoc /%s/pose_ban_do -> kiem tra ROS_DOMAIN_ID' % XE)
        return
    if xe.count_publishers('/%s/vrobot' % XE) > 1:
        print('!!! Co %d node dang gui /%s/vrobot (co the cua nhom khac) -> xe se chay sai'
              % (xe.count_publishers('/%s/vrobot' % XE), XE))
    bo = qx.BoBamXe()
    doc_hoc(bo)
    print('Lenh:  x y theta T  (chay; bo T = nhanh nhat) | xem x y theta T (chi ve quy dao) | kb (kich ban)'
          ' | p | v | k | n <ghi chu> | q')
    print('Moi lan chay tu luu vao %s' % KHAO_SAT)
    try:
        while True:
            pose, tuoi = xe.lay_pose()
            s = input('\n[x=%.3f y=%.3f th=%.1f do%s] > ' % (pose[0], pose[1], math.degrees(pose[2]),
                                                             ', pose cu %.1f s' % tuoi if tuoi > 0.5 else '')
                      ).replace(',', ' ').split()
            if not s or s[0] == 'p':
                continue
            c = s[0].lower()
            if c == 'q':
                break
            if c == 'v':
                ve()
                continue
            if c == 'n':
                n = ghi_chu(' '.join(s[1:]))
                if n is not None:
                    print('  da ghi chu (sau lan %02d)' % n)
                continue
            if c == 'k':
                print('  toc do that/du tinh: di %.2f, xoay %.2f | boost vung chet: di %.2f, xoay %.2f | do tre %.2f s'
                      % (bo.kv, bo.kw, bo.bv, bo.bw, bo.tre))
                continue
            if c == 'kb':
                kich_ban(xe, bo, os.path.expanduser(s[1]) if len(s) > 1 else KICH_BAN)
                continue
            if c == 'xem':
                try:
                    x, y, th, T = doc_so(s[1:])
                except (ValueError, IndexError):
                    print('  xem x y theta_do T')
                    continue
                qd, _ = lap_quy_dao(xe, bo, x, y, th, T, hoi=False)
                if qd is not None:
                    ve_quy_dao(qd, HINH_QD)
                continue
            try:
                x, y, th, T = doc_so(s)
            except (ValueError, IndexError):
                print('  nhap: x y theta_do T   vd: 1.2 1.0 90 6   (bo T -> chay nhanh nhat)')
                continue
            chay_mot_lan(xe, bo, x, y, th, T)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        dung_an_toan(xe)
        print('\nDa dung xe.')
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
EOF_XD
cd ~/mecanum_ws && colcon build --packages-select xe_den_diem
python3 -c "import matplotlib" 2>/dev/null || echo "(muon ve do thi bang lenh v / xem: sudo apt install python3-matplotlib)"
echo ""
echo "XONG:  source ~/mecanum_ws/install/setup.bash && export ROS_DOMAIN_ID=58 XE=xe_that && ros2 run xe_den_diem den_diem_xe_T"
