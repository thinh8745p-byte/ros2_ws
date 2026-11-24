import os
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

os.environ.setdefault('ROS_DOMAIN_ID', '5')

ALPHA = np.array([59.62, 120.38, -59.62, -120.38])
BETA = np.array([30.38, -30.38, -30.38, 30.38])
GAMMA = np.array([-45.0, 45.0, 45.0, -45.0])
R_BANH = 0.0225
L = 0.10085
HZ = 10


def nhap_vg():
    print('Nhap x, y, theta:')
    try:
        x = float(input('x = '))
        y = float(input('y = '))
        theta = float(input('theta = '))
    except KeyboardInterrupt:
        print()
        return None
    return np.array([[x], [y], [theta]])


def lap_J1(alpha, beta, gamma, l):
    alpha = np.deg2rad(alpha)
    beta = np.deg2rad(beta)
    gamma = np.deg2rad(gamma)
    return np.array([
        np.sin(alpha + beta + gamma),
        -np.cos(alpha + beta + gamma),
        -l * np.cos(beta + gamma),
    ]).T / np.cos(np.deg2rad(45))


def lap_J2(r):
    return np.array([
        [r, 0, 0, 0],
        [0, r, 0, 0],
        [0, 0, r, 0],
        [0, 0, 0, r],
    ])


class XeMecanum(Node):

    def __init__(self, u):
        super().__init__('mobile_robot_dht')
        self.u = u
        xe = os.environ.get('XE', 'xe_that').strip() or 'xe_that'
        self.topic = '/%s/cmd_vel' % xe
        self.pub = self.create_publisher(Float64MultiArray, self.topic, 10)
        self.create_timer(1.0 / HZ, self.gui)
        self.get_logger().info('Gui %s cmd_vel=%s' % (self.topic, self.u))

    def gui_len(self, u):
        msg = Float64MultiArray()
        msg.data = u
        self.pub.publish(msg)

    def gui(self):
        self.gui_len(self.u)

    def dung(self):
        self.gui_len([0.0, 0.0, 0.0, 0.0])


def main(args=None):
    j1 = lap_J1(ALPHA, BETA, GAMMA, L)
    j2 = lap_J2(R_BANH)
    vg = nhap_vg()
    if vg is None:
        return
    phi_dot = np.linalg.inv(j2) @ j1 @ vg
    phi_d = phi_dot / 45
    phi = phi_d.flatten()
    u = [float(phi[3]), float(phi[1]), float(phi[0]), float(phi[2])]
    print('J1 =\n', j1)
    print('J2 =\n', j2)
    print('Vg =\n', vg)
    print('Van toc goc tung banh (rad/s):')
    for i, v in enumerate(phi_dot.flatten(), start=1):
        print('  phi_dot%d = %+.6f rad/s' % (i, v))
    print('Lenh tung banh sau khi chia 45:')
    for i, v in enumerate(phi, start=1):
        print('  phi_d%d = %+.6f' % (i, v))
    print('cmd_vel gui robot (u1..u4 = phi4, phi2, phi1, phi3) =', u)

    rclpy.init(args=args)
    node = XeMecanum(u)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.dung()
            rclpy.spin_once(node, timeout_sec=0.05)
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
