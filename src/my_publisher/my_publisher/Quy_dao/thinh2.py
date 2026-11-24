import argparse
import csv
import os
import sys
import time

import numpy as np
from roboticstoolbox.tools.trajectory import quintic

# CẤU HÌNH
_SRC = os.path.expanduser('~/ros2_ws/src/my_publisher/my_publisher')
THU_MUC = _SRC if os.path.isfile(os.path.join(_SRC, 'thinh2.py')) else os.path.dirname(os.path.abspath(__file__))
FILE_GOC = os.path.join(THU_MUC, 'thinh2_goc.csv')
FILE_KETQUA = os.path.join(THU_MUC, 'thinh2_ketqua.csv')

# Bảng DH (d m, a m, alpha rad, offset rad)
DH = [
    (0.0, -0.100, 0.0, 0.0),
    (0.0784, 0.0, 0.0, 0.0),
    (0.0, 0.0678, 0.0, 0.0),
    (0.12807, 0.0, np.pi / 2, 0.0),
    (0.0, 0.0, 0.0, 0.0),
    (0.016, 0.161816, 0.0, np.deg2rad(16.044)),
    (0.0, 0.0, 0.0, np.deg2rad(-16.044)),
    (0.0, 0.1351, 0.0, 0.0),
]
JOINT_ROWS = [1, 3, 4, 7]
SO_KHOP = len(JOINT_ROWS)
GIOI_HAN_DO = [(-180.0, 180.0)] * SO_KHOP
Z_NANG = 15.0
VAN_TOC_VE = 37.5
VAN_TOC_NANG = 56.25
DT_MAU = 0.10           # s: bước lấy mẫu. Đổi bước này đổi số điểm, không đổi thời gian quỹ đạo.
VAN_TOC_KHOP_MAX = np.deg2rad(90.0)  # rad/s: ngưỡng kiểm tra sau IK, không suy từ quỹ đạo XYZ
NET = [
    ('T', 'thang', [(125, 57, 0), (125, 39, 0)]),
    ('T', 'thang', [(125, 48, 0), (95, 48, 0)]),
    ('H', 'thang', [(125, 33, 0), (95, 33, 0)]),
    ('H', 'thang', [(110, 33, 0), (110, 15, 0)]),
    ('H', 'thang', [(125, 15, 0), (95, 15, 0)]),
    ('I', 'thang', [(125, 0, 0), (95, 0, 0)]),
    ('N', 'thang', [(125, -15, 0), (95, -15, 0)]),
    ('N', 'thang', [(125, -15, 0), (95, -33, 0)]),
    ('N', 'thang', [(125, -33, 0), (95, -33, 0)]),
    ('H', 'thang', [(125, -39, 0), (95, -39, 0)]),
    ('H', 'thang', [(110, -39, 0), (110, -57, 0)]),
    ('H', 'thang', [(125, -57, 0), (95, -57, 0)]),
]

# ROS — cùng topic, kiểu dữ liệu và domain với chương trình đang chạy
TOPIC_LENH = '/arm_controller/commands'  # PUBLISH: gửi 4 góc (rad)
TOPIC_POSE = '/link_5/pose'              # SUBSCRIBE: nhận vị trí TCP (m)
TAN_SO_GUI = 50.0           # Hz: gửi góc đã tính đúng thời điểm quy hoạch
T_TRUOC = 0.15              # s: gửi góc của t + T_TRUOC để bù độ trễ robot (0 = tắt)
CHO_VE_DAU = 6.0            # s: giữ góc điểm đầu trước khi t = 0
CHO_SAU = 2.0               # s: giữ góc cuối thêm một lúc
CHO_SERVER = 30.0           # s: chờ server và topic pose
SAI_SO_CHAP_NHAN_MM = 1.0   # mm: chỉ để in số mẫu nằm trong dung sai
SAI_FK_MM = 0.5             # mm: nghiệm IK bị loại nếu FK lệch quá mức này

TIEU_DE_GOC = ['stt', 'chu', 'net', 'but', 'loai', 't_s', 'T_doan_s', 's', 'sd', 'sdd',
               'x_mm', 'y_mm', 'z_mm',
               'q1_rad', 'q2_rad', 'q3_rad', 'q4_rad',
               'q1_do', 'q2_do', 'q3_do', 'q4_do']
TIEU_DE_KQ = ['stt_lenh', 't_s', 't_nhan_s',
              'x_mm', 'y_mm', 'z_mm',
              'q1_rad', 'q2_rad', 'q3_rad', 'q4_rad',
              'tcp_x_mm', 'tcp_y_mm', 'tcp_z_mm',
              'but', 'net', 'chu']


def sai_so_tb(tcp, mong_muon):
    # Sai số trung bình 3 trục, mm: (|dx| + |dy| + |dz|) / 3.
    return np.mean(np.abs(np.asarray(tcp, dtype=float) - np.asarray(mong_muon, dtype=float)), axis=-1)


# ===== 1. ĐỘNG HỌC =====
def ma_tran_dh(theta, d, a, alpha):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def fk_cac_khung(q):
    # Vị trí gốc mỗi khung DH (m). Điểm cuối = TCP. Điểm JOINT_ROWS[k] = tâm khớp k+1.
    goc_hang = {hang: q[i] for i, hang in enumerate(JOINT_ROWS)}
    m = np.eye(4)
    pts = [m[:3, 3].copy()]
    for i, (d, a, alpha, offset) in enumerate(DH):
        m = m @ ma_tran_dh(goc_hang.get(i, 0.0) + offset, d, a, alpha)
        pts.append(m[:3, 3].copy())
    return pts


def fk(q):
    return fk_cac_khung(q)[-1]


def ik(P, q_dau):
    # P (m) -> 4 góc (rad). Không hội tụ thì báo lỗi, không tự tạo nghiệm.
    P = np.asarray(P, dtype=float)
    q = np.array(q_dau, dtype=float)
    h = 1e-6
    for _ in range(300):
        e = fk(q) - P
        if np.linalg.norm(e) < 1e-7:
            return q
        J = np.empty((3, SO_KHOP))
        for k in range(SO_KHOP):
            dq = np.zeros(SO_KHOP)
            dq[k] = h
            J[:, k] = (fk(q + dq) - fk(q - dq)) / (2 * h)
        q -= J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(3), e)
    raise ValueError('IK khong hoi tu tai diem %s mm' % np.round(P * 1000, 3))


def kiem_tra_gioi_han(q):
    loi = []
    for k, (thap, cao) in enumerate(GIOI_HAN_DO):
        qd = np.degrees(q[k])
        if qd < thap or qd > cao:
            loi.append('q%d = %.2f do ngoai [%.0f, %.0f]' % (k + 1, qd, thap, cao))
    return loi


def q_khoi_tao(p_m):
    return np.array([np.arctan2(p_m[1], p_m[0]), 0.5, -0.5, 0.0])


# ===== 2. ĐIỂM ĐẶC TRƯNG, HÌNH HỌC, QUINTIC =====
def diem_dac_trung():
    # Giữ tên chữ và thứ tự nét. Mỗi nét là một ma trận đỉnh.
    tung_net = []
    for chu, _loai, dinh in NET:
        tung_net.append((chu, np.array(dinh, float)))
    return tung_net


def do_dai_bezier(p0, c1, c2, p3):
    s = np.linspace(0.0, 1.0, 51).reshape(-1, 1)
    u = 1.0 - s
    p = (u ** 3) * p0 + 3 * (u ** 2) * s * c1 + 3 * u * (s ** 2) * c2 + (s ** 3) * p3
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def them_doan(ds, p0, p1, but, chu, net, loai, v, kieu='thang', c1=None, c2=None):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if kieu == 'thang':
        L = float(np.linalg.norm(p1 - p0))
    else:
        c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
        L = do_dai_bezier(p0, c1, c2, p1)
    if L < 1e-6:
        return
    ds.append({
        'p0': p0, 'p1': p1, 'c1': c1, 'c2': c2, 'kieu': kieu, 'L': L,
        'but': but, 'chu': chu, 'net': net, 'loai': loai, 'v': v,
    })


def tao_cac_doan(tung_net):
    ds = []
    # Lấy điểm đầu tiên của nét đầu, thực hiện chuyển động từ trên cao -> hạ bút.
    p_dau = tung_net[0][1][0]
    them_doan(ds, p_dau + [0, 0, Z_NANG], p_dau, 0, '-', -1, 'HA_BUT', VAN_TOC_NANG)
    # Duyệt từng nét
    for so_net, (chu, dinh) in enumerate(tung_net):
        if so_net > 0:
            # Nếu sang nét mới, robot phải nhấc bút lên khỏi giấy, đi vòng lên cao
            p_cu, p_moi = ds[-1]['p1'], dinh[0]
            h = np.array([0.0, 0.0, 4.0 / 3.0 * Z_NANG])
            them_doan(
                ds,
                p_cu,
                p_moi,
                0,
                '-',   # Không phải chữ cụ thể
                -1,    # Không phải nét cụ thể
                'BEZIER',              # Loại đoạn là Bezier
                VAN_TOC_NANG,          # Tốc độ nâng/lượn chuyển sang nét mới
                'bezier',              # Chỉ định dùng curve
                p_cu + h,              # Control point 1, nâng lên cao khỏi giấy
                p_moi + h              # Control point 2, hạ xuống đầu nét mới
            )
        # Viết từng đoạn thẳng trong nét 
        for a, b in zip(dinh[:-1], dinh[1:]):
            them_doan(
                ds,
                a,
                b,
                1,            # Bút đang viết trên giấy
                chu,
                so_net,       # Thứ tự nét
                'VIET',       # Loại viết nét
                VAN_TOC_VE    # Tốc độ viết
            )
    # Sau khi vẽ xong, nhấc bút lên khỏi giấy
    cuoi = ds[-1]['p1']
    them_doan(ds, cuoi, cuoi + [0, 0, Z_NANG], 0, '-', -1, 'NANG_BUT', VAN_TOC_NANG)
    return ds


def vi_tri_doan(d, s):
    # s hình dạng (n, 1). Đường thẳng: P(s) = (1-s) P0 + s P1.
    s = np.asarray(s, float).reshape(-1, 1)
    if d['kieu'] == 'thang':
        return d['p0'] + s * (d['p1'] - d['p0'])
    u = 1.0 - s
    return ((u ** 3) * d['p0'] + 3 * (u ** 2) * s * d['c1']
            + 3 * u * (s ** 2) * d['c2'] + (s ** 3) * d['p1'])


def thoi_gian_doan(d):
    return 2*((15.0 / 8.0) * d['L'] / d['v'])


def lay_mau_quintic(ds):
    # Một lần lấy mẫu. Mẫu giữa đoạn không phải điểm dừng.
    P, t_all, but, net, chu, loai, T_doan = [], [], [], [], [], [], []
    S, SD, SDD = [], [], []
    t0 = 0.0
    for d in ds:
        T = thoi_gian_doan(d)
        n = max(2, int(np.round(T / DT_MAU)) + 1)
        tt = np.linspace(0.0, T, n)
        tg = quintic(0.0, 1.0, tt) 
        s = np.ravel(np.asarray(tg.q, float))
        sd = np.ravel(np.asarray(tg.qd, float))
        sdd = np.ravel(np.asarray(tg.qdd, float))
        xyz = vi_tri_doan(d, s)
        bat = 0
        if P and np.linalg.norm(xyz[0] - P[-1]) < 1e-6:
            bat = 1
            if d['but'] == 1 and but[-1] == 0:
                but[-1], net[-1], chu[-1], loai[-1], T_doan[-1] = 1, d['net'], d['chu'], d['loai'], T
                S[-1], SD[-1], SDD[-1] = s[0], sd[0], sdd[0]
        for k in range(bat, n):
            P.append(xyz[k])
            t_all.append(t0 + tt[k])
            but.append(d['but'])
            net.append(d['net'])
            chu.append(d['chu'])
            loai.append(d['loai'])
            T_doan.append(T)
            S.append(s[k])
            SD.append(sd[k])
            SDD.append(sdd[k])
        t0 += T
    if not P:
        sys.exit('Khong co diem quy dao.')
    loai[0] = 'DAU'
    t_all = np.array(t_all, float)
    if np.any(np.diff(t_all) <= 0):
        sys.exit('Thoi gian quy dao khong tang.')
    return {
        'P': np.array(P, float), 't': t_all,
        'but': np.array(but, int), 'net': np.array(net, int),
        'chu': chu, 'loai': loai, 'T_doan': np.array(T_doan, float),
        's': np.array(S, float), 'sd': np.array(SD, float), 'sdd': np.array(SDD, float),
        'T_het': t0,
    }


def giai_quy_dao(P):
    # IK một lần cho cả ma trận. Điểm sau bắt đầu từ nghiệm điểm trước.
    loi, ds_q = [], []
    q = q_khoi_tao(P[0] / 1000.0)
    for i, p in enumerate(P):
        Pm = p / 1000.0
        try:
            q = ik(Pm, q)
        except ValueError:
            try:
                q = ik(Pm, q_khoi_tao(Pm))
            except ValueError as e:
                loi.append('Diem %d: %s' % (i, e))
                ds_q.append(None)
                continue
        e_mm = float(np.linalg.norm(fk(q) * 1000.0 - p))
        if e_mm > SAI_FK_MM:
            loi.append('Diem %d: FK lech %.3f mm' % (i, e_mm))
        for tb in kiem_tra_gioi_han(q):
            loi.append('Diem %d: %s' % (i, tb))
        ds_q.append(q.copy())
    return ds_q, loi


def kiem_tra_van_toc_khop(ds_q, t):
    # |dq/dt| từ đúng ma trận góc IK và mảng thời gian. Không suy từ vận tốc Cartesian.
    if any(qi is None for qi in ds_q):
        return []
    q = np.asarray(ds_q, float)
    dt = np.diff(np.asarray(t, float))
    w = np.abs(np.diff(q, axis=0) / dt.reshape(-1, 1))
    wmax = w.max(axis=0)
    loi = []
    for k, wm in enumerate(wmax):
        if wm > VAN_TOC_KHOP_MAX:
            i = int(np.argmax(w[:, k]))
            loi.append('Van toc q%d = %.1f do/s tai mau %d, vuot %.0f do/s' % (
                k + 1, np.degrees(wm), i, np.degrees(VAN_TOC_KHOP_MAX)))
    return loi


# ===== 3. CSV =====
def ghi_csv_goc(quy, ds_q, ten_file=FILE_GOC):
    with open(ten_file, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(TIEU_DE_GOC)
        for i, q in enumerate(ds_q):
            w.writerow([i, quy['chu'][i], quy['net'][i], quy['but'][i], quy['loai'][i],
                        '%.4f' % quy['t'][i], '%.4f' % quy['T_doan'][i],
                        '%.6f' % quy['s'][i], '%.6f' % quy['sd'][i], '%.6f' % quy['sdd'][i]]
                       + ['%.3f' % v for v in quy['P'][i]]
                       + ['%.8f' % v for v in q]
                       + ['%.4f' % v for v in np.degrees(q)])


def doc_csv(ten_file):
    # ĐỌC file CSV -> list dict theo tên cột. Dùng cho cả thinh2_ve.py.
    ket_qua = []
    with open(ten_file, newline='') as f:
        for dong in csv.DictReader(f):
            d = {}
            for k, v in dong.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = v
            ket_qua.append(d)
    return ket_qua


def tao_va_ghi():
    ds = tao_cac_doan(diem_dac_trung())
    quy = lay_mau_quintic(ds)
    ds_q, loi = giai_quy_dao(quy['P'])
    loi.extend(kiem_tra_van_toc_khop(ds_q, quy['t']))
    if loi or any(q is None for q in ds_q):
        print('KHONG GHI CSV. Co %d van de:' % len(loi))
        for tb in loi[:40]:
            print('  -', tb)
        sys.exit(1)
    ghi_csv_goc(quy, ds_q)
    print('Quy dao: %d diem, %.2f s, mau %.2f s. Da ghi %s' % (
        len(quy['t']), quy['T_het'], DT_MAU, FILE_GOC))
    return quy, np.array(ds_q, float)


# ===== 4. PUBLISH góc đã tính, SUBSCRIBE TCP =====
def lay_xyz(msg):
    if hasattr(msg, 'position'):
        p = msg.position
    elif hasattr(msg, 'pose') and hasattr(msg.pose, 'position'):
        p = msg.pose.position
    elif hasattr(msg, 'pose') and hasattr(msg.pose, 'pose'):
        p = msg.pose.pose.position
    else:
        return None
    return np.array([float(p.x), float(p.y), float(p.z)])


def chay_ros(quy, q, args):
    os.environ.setdefault('ROS_DOMAIN_ID', '20')
    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rosidl_runtime_py.utilities import get_message
    from std_msgs.msg import Float64MultiArray

    rclpy.init()
    node = rclpy.create_node('thinh2')
    qos_lenh = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE)
    qos_pose = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    pub = node.create_publisher(Float64MultiArray, TOPIC_LENH, qos_lenh)
    f_kq = open(args.ket_qua, 'w', newline='')
    w_kq = csv.writer(f_kq)
    w_kq.writerow(TIEU_DE_KQ)
    f_kq.flush()

    n = len(q)
    ts = quy['t']
    t0 = time.monotonic()
    # i là lệnh đang publish. Pose không có chỉ số lệnh, nên TCP ghi kèm không phải
    # vị trí tương ứng chính xác của mẫu đó.
    st = {'i': 0, 'sub': None, 't_cho': None, 't_bd': None,
          'xong': False, 'in_giay': -1, 'sai': [], 'tcp': None}

    def ghi_tcp(tcp_mm):
        i = st['i']
        p = quy['P'][i]
        # t_s là thời điểm lệnh. t_nhan_s là lúc pose tới, không phải mốc đồng bộ.
        t_nhan = time.monotonic() - st['t_bd']
        w_kq.writerow([i, '%.4f' % ts[i], '%.4f' % t_nhan]
                      + ['%.3f' % v for v in p]
                      + ['%.8f' % v for v in q[i]]
                      + ['%.4f' % v for v in tcp_mm]
                      + [quy['but'][i], quy['net'][i], quy['chu'][i]])
        f_kq.flush()
        st['tcp'] = np.asarray(tcp_mm, float)
        st['sai'].append(float(sai_so_tb(tcp_mm, p)))

    def khi_co_pose(msg):
        if st['t_bd'] is None or st['xong']:
            return
        xyz = lay_xyz(msg)
        if xyz is None:
            return
        ghi_tcp(xyz * 1000.0)

    def tim_pose():
        for ten, cac_kieu in node.get_topic_names_and_types():
            if ten != TOPIC_POSE or not cac_kieu:
                continue
            try:
                kieu = get_message(cac_kieu[0])
            except (AttributeError, RuntimeError, ValueError) as loi:
                print('Khong doc duoc pose: %s' % loi)
                return
            st['sub'] = node.create_subscription(kieu, TOPIC_POSE, khi_co_pose, qos_pose)
            return

    def gui(goc):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in goc]
        pub.publish(msg)

    def ket_thuc():
        st['xong'] = True
        rclpy.shutdown()

    def tick():
        if st['xong']:
            return
        if st['sub'] is None:
            tim_pose()
        now = time.monotonic()
        if st['sub'] is None or pub.get_subscription_count() == 0:
            if now - t0 > CHO_SERVER:
                print('Khong thay server hoac %s (ROS_DOMAIN_ID=%s).' % (TOPIC_POSE, os.environ['ROS_DOMAIN_ID']))
                ket_thuc()
            return
        if st['t_cho'] is None:
            st['t_cho'] = now
        if st['t_bd'] is None:
            gui(q[0])
            if now - st['t_cho'] < CHO_VE_DAU:
                return
            st['t_bd'] = now
            st['i'] = 0
            print('Bat dau quy dao, T = %.2f s. Publish q(t) da tinh, subscribe %s.' % (ts[-1], TOPIC_POSE))
            return
        t = now - st['t_bd']
        i = int(np.searchsorted(ts, t, side='right') - 1)
        i = min(max(i, 0), n - 1)
        st['i'] = i
        # Nội suy giữa 2 mẫu quỹ đạo, không giữ bậc thang q[i] suốt DT_MAU.
        t_gui = min(t + T_TRUOC, ts[-1])
        q_gui = np.array([np.interp(t_gui, ts, q[:, k]) for k in range(SO_KHOP)])
        gui(q_gui)
        giay = int(t)
        if giay != st['in_giay']:
            st['in_giay'] = giay
            q_do = np.round(np.degrees(q_gui), 1)
            if st['tcp'] is None:
                print('t=%5.1f s | q gui (do) %s | TCP nhan: chua co' % (t, q_do))
            else:
                print('t=%5.1f s | q gui (do) %s | TCP nhan %s mm' % (
                    t, q_do, np.round(st['tcp'], 2)))
        if t >= ts[-1] + CHO_SAU:
            ket_thuc()

    node.create_timer(1.0 / TAN_SO_GUI, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('')
    finally:
        f_kq.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return st['sai']


def in_sai_so(sai, args):
    print('CSV: %s' % args.ket_qua)
    if not sai:
        print('Khong nhan duoc TCP.')


def main():
    ap = argparse.ArgumentParser(description='Robot 2 ve chu THINH, quy hoach quintic')
    ap.add_argument('--ros', action='store_true', help='gui goc da tinh va nhan TCP')
    ap.add_argument('--so-diem', type=int, default=0, help='--ros: chi gui N diem dau (0 = tat ca)')
    ap.add_argument('--sai-so-mm', type=float, default=SAI_SO_CHAP_NHAN_MM)
    ap.add_argument('--ket-qua', default=FILE_KETQUA)
    argv = sys.argv[1:]
    if '--ros-args' in argv:
        argv = argv[:argv.index('--ros-args')]
    args = ap.parse_args(argv)

    quy, q = tao_va_ghi()
    if not args.ros:
        print('Chay robot: ros2 run my_publisher thinh2 --ros')
        print('Ve do thi:  ros2 run my_publisher thinh2_ve')
        return
    if args.so_diem > 0:
        n = min(args.so_diem, len(q))
        quy = {k: (v[:n] if isinstance(v, (np.ndarray, list)) else v) for k, v in quy.items()}
        q = q[:n]
    print('\nROS_DOMAIN_ID=%s. Giu diem dau %.0f s roi chay quy dao...' % (
        os.environ.get('ROS_DOMAIN_ID', '(se dung 20)'), CHO_VE_DAU))
    in_sai_so(chay_ros(quy, q, args), args)


if __name__ == '__main__':
    main()
