import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import Float64MultiArray

os.environ.setdefault('ROS_DOMAIN_ID', '10')

TOPIC_LENH = '/arm_controller/commands'   # std_msgs/Float64MultiArray, 5 góc (rad)
TOPIC_POSE = '/link_6/pose'               # server trả về, đơn vị mét
TAN_SO_GUI = 10.0                         # Hz
CHO_CHAY = 4.0                            # giây
CHO_TOI_DA = 15.0                         # giây tính từ lúc bắt đầu gửi

# Bảng DH: (d mét, a mét, alpha radian, offset radian).
DH = [
    (0.07875, 0.0013606, 0.0, np.deg2rad(-113.15436)),  # hàng 1: trung gian
    (0.0, 0.0, 0.0, 0.0),                                     # hàng 2: khớp 1
    (0.013647, 0.010625, np.pi / 2, np.deg2rad(113.15436)), # hàng 3: trung gian
    (0.0, 0.0, 0.0, 0.0),                                     # hàng 4: khớp 2
    (0.0, 0.077786, 0.0, np.pi / 2),                          # hàng 5: trung gian
    (0.0, 0.0, 0.0, 0.0),                                     # hàng 6: khớp 3
    (0.0, 0.100, 0.0, 0.0),                                   # hàng 7: trung gian
    (0.0, 0.0, 0.0, 0.0),                                     # hàng 8: khớp 4
    (-0.016563, 0.027294, -np.pi / 2, -np.pi / 2),             # hàng 9: trung gian
    (0.0, 0.0, 0.0, 0.0),                                     # hàng 10: khớp 5
    (0.156997, 0.00344145, 0.0, np.deg2rad(127.5625)),           # hàng 11: trung gian
]
JOINT_ROWS = [1, 3, 5, 7, 9]


# Một hàng DH thành ma trận 4x4. theta, alpha: radian. d, a: mét.
def ma_tran_dh(theta, d, a, alpha):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


# Động học thuận: 5 góc q (rad) -> ma trận từ gốc tới điểm cuối.
def fk(q_rad):
    goc_hang = {hang: q_rad[i] for i, hang in enumerate(JOINT_ROWS)}
    m = np.eye(4)
    for i, (d, a, alpha, offset) in enumerate(DH):
        theta = goc_hang.get(i, 0.0) + offset
        m = m @ ma_tran_dh(theta, d, a, alpha)
    return m


# Động học ngược: điểm P (m) -> 5 góc q (rad). q5 không đặt vị trí nên giữ 0.
def ik(P):
    P = np.asarray(P, dtype=float).reshape(3)

    # P là [x, y, z] đã nhập. sai = vị trí FK hiện tại trừ điểm muốn tới.
    def sai(q):
        return fk(q)[:3, 3] - P

    # Đoán ban đầu: khớp 1 hướng về điểm trên mặt XY, 4 khớp kia = 0.
    q = np.array([np.arctan2(P[1], P[0]), 0.0, 0.0, 0.0, 0.0])
    h = 1e-6  # bước góc rất nhỏ (rad), chỉ để tính đạo hàm, không gửi cho cánh tay
    for _ in range(300):  # thử tối đa 300 lần
        e = sai(q)  # [dx, dy, dz] mét: vị trí fk đang tính trừ điểm muốn tới
        if np.linalg.norm(e) < 1e-6:  # khoảng cách còn lệch < 0.001 mm thì đủ gần
            return q
        J = np.empty((3, 4))  # 3 hàng x,y,z và 4 cột khớp (khớp 5 giữ 0)
        for k in range(4):
            dq = np.zeros(5)
            dq[k] = h  # chỉ xoay khớp k
            # tăng giảm k lấy chênh lệch, ghi lại vào ma tận jacobian ( đỡ tự xây dựng công thức đạo hàm)
            J[:, k] = (sai(q + dq) - sai(q - dq)) / (2 * h)
        # q_mới = q - J^T (J J^T)^{-1} e. solve giải hệ, ra lượng chỉnh 4 góc.
        q[:4] = q[:4] - J.T @ np.linalg.solve(J @ J.T, e)

    raise ValueError('IK khong hoi tu — diem co the ngoai tam voi')


# Lấy x, y, z (m) từ tin nhắn pose, giữ nguyên số server gửi.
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


class ArmClient(Node):

    def __init__(self, diem, q_rad):
        super().__init__('arm_client1')
        self.diem = np.asarray(diem, dtype=float)
        self.q = [float(v) for v in q_rad]
        self.bat_dau_cho = time.monotonic()
        self.bat_dau_gui = None
        self.lan_tim_pose = 0.0
        self.tcp_moi_nhat = None
        self.da_xong = False
        self.da_bao_kieu_pose = False

        qos_lenh = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.publisher_ = self.create_publisher(
            Float64MultiArray, TOPIC_LENH, qos_lenh)
        self.subscription_ = None
        self.timer = self.create_timer(1.0 / TAN_SO_GUI, self.timer_callback)

    def timer_callback(self):
        now = time.monotonic()
        if self.subscription_ is None and now - self.lan_tim_pose >= 0.5:
            self.lan_tim_pose = now
            self.bat_doc_pose()

        if self.bat_dau_gui is None:
            if self.publisher_.get_subscription_count() == 0:
                if now - self.bat_dau_cho >= CHO_TOI_DA:
                    self.ket_thuc(
                        'Khong thay server. ROS_DOMAIN_ID=%s.'
                        % os.environ.get('ROS_DOMAIN_ID', '0'))
                return
            self.bat_dau_gui = now

        thoi_gian = now - self.bat_dau_gui
        if thoi_gian < CHO_CHAY:
            msg = Float64MultiArray()
            msg.data = self.q
            self.publisher_.publish(msg)
            return

        if self.tcp_moi_nhat is not None:
            self.in_sai_so(self.tcp_moi_nhat)
        elif thoi_gian >= CHO_TOI_DA:
            self.ket_thuc('Khong nhan duoc toa do tu server.')

    def bat_doc_pose(self):
        for ten, cac_kieu in self.get_topic_names_and_types():
            if ten != TOPIC_POSE or not cac_kieu:
                continue
            try:
                kieu = get_message(cac_kieu[0])
                qos_pose = QoSProfile(
                    history=HistoryPolicy.KEEP_LAST,
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                )
                self.subscription_ = self.create_subscription(
                    kieu, TOPIC_POSE, self.khi_co_pose, qos_pose)
            except (AttributeError, RuntimeError, ValueError) as loi:
                if not self.da_bao_kieu_pose:
                    print('Khong doc duoc pose: %s' % loi)
                    self.da_bao_kieu_pose = True
            return

    def khi_co_pose(self, msg):
        if self.bat_dau_gui is None or self.da_xong:
            return
        xyz = lay_xyz(msg)
        if xyz is None:
            if not self.da_bao_kieu_pose:
                print('Topic pose khong co toa do x, y, z.')
                self.da_bao_kieu_pose = True
            return
        self.tcp_moi_nhat = xyz

    def in_sai_so(self, tcp):
        sai_so = tcp - self.diem
        trung_binh = float(np.mean(np.abs(sai_so)))
        print('Server (m): %.6f  %.6f  %.6f' % (tcp[0], tcp[1], tcp[2]))
        print('Sai so TB:  %.3f mm' % (trung_binh * 1000.0))
        self.ket_thuc()

    def ket_thuc(self, thong_bao=None):
        if self.da_xong:
            return
        self.da_xong = True
        if thong_bao:
            print(thong_bao)
        self.timer.cancel()
        rclpy.shutdown()


def doc_diem(cli_args):
    if len(cli_args) >= 4:
        return tuple(float(v) for v in cli_args[1:4])
    phan = input('Nhap X Y Z (m): ').strip().replace(',', ' ').split()
    if len(phan) < 3:
        raise ValueError('Can 3 so: X Y Z')
    return tuple(float(v) for v in phan[:3])


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        cli_args = remove_ros_args(
            args=sys.argv if args is None else ['arm_client1', *args])
        x, y, z = doc_diem(cli_args)
        if not np.all(np.isfinite([x, y, z])):
            raise ValueError('Toa do phai la so huu han.')
        if max(abs(x), abs(y), abs(z)) > 5.0:
            raise ValueError(
                'Toa do lon hon 5 m. Nhap bang met, vi du 150 mm = 0.150.')

        q = ik([x, y, z])
        print('Diem (m):   %.6f  %.6f  %.6f' % (x, y, z))
        print('q (rad):    %s' % '  '.join('%.6f' % v for v in q))

        node = ArmClient([x, y, z], q)
        rclpy.spin(node)
    except ValueError as loi:
        print(loi)
    except KeyboardInterrupt:
        print('')
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
