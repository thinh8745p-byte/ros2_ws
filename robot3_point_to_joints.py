#!/usr/bin/env python3
"""
Robot 3 (CT3_Robot_3.STEP): bang DH (mm) -> FK / IK vi tri TCP: nhap X Y Z -> in q1..q4.

Cung quy uoc ma tran DH voi robot2_point_to_joints.py: (d, a, alpha_deg, theta_offset_deg).
Khac robot 2: chot q1, q2 cua robot 3 nam LECH so voi goc toa do, nen hang trung gian
co them goc theta (176.953, 9.856) va khop q1, q2 co theta_offset de quay frame ve huong cu.

    python3 robot3_point_to_joints.py
    python3 robot3_point_to_joints.py 200 50 220
"""
import sys

import numpy as np

DH = [
    (30.0, 106.82101, 0.0, 176.9530449),     # hang 1  - trung gian: len z=30, toi chot J1
    (0.0, 0.0, 0.0, 0.0),                    # hang 2  - khop 1 (q1)
    (48.4, 80.05045874, 0.0, -167.0969761),     # hang 3  - trung gian: len them 48.4 (z=78.4), toi chot J2
    (0.0, 0.0, 0.0, 0.0),                    # hang 4  - khop 2 (q2)
    (128, 6.20661, 90.0, -9.856069),      # hang 5  - trung gian: len 128 (z=206.4), lech x 6.2066, lat truc Z thanh -Y    
    (0.0, 0.0, 0.0, 0.0),                    # hang 6  - khop 3 (q3)
    (20.65273, 161.8158484, 0.0, 16.044), # hang 7  - trung gian: toi truc q4 (di 20.653 theo -Y)
    (0.0, 0.0, 0.0, -16.044),             # hang 8  - trung gian
    (0.0, 135.0, 0.0, 0.0),                  # hang 9  - khop 4 (q4)
]
JOINT_ROWS = [1, 3, 5, 8]


def _dh(theta_deg, d, a, alpha_deg):
    t, al = np.radians(theta_deg), np.radians(alpha_deg)
    ct, st, ca, sa = np.cos(t), np.sin(t), np.cos(al), np.sin(al)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def fk(q_rad):
    q_deg = {r: np.degrees(q_rad[i]) for i, r in enumerate(JOINT_ROWS)}
    m = np.eye(4)
    for i, (d, a, alpha_deg, off_deg) in enumerate(DH):
        theta = q_deg.get(i, 0.0) + off_deg
        m = m @ _dh(theta, d, a, alpha_deg)
    return m


def joint_frames(q_rad):
    """Tam khop + truc quay (mm), TCP (mm) — cho FreeCAD."""
    q_deg = {r: np.degrees(q_rad[i]) for i, r in enumerate(JOINT_ROWS)}
    m = np.eye(4)
    joints = []
    for i, (d, a, alpha_deg, off_deg) in enumerate(DH):
        if i in JOINT_ROWS:
            o = m[:3, 3].copy()
            ax = m[:3, 2].copy()
            n = np.linalg.norm(ax)
            if n > 1e-12:
                ax /= n
            joints.append((o, ax))
        theta = q_deg.get(i, 0.0) + off_deg
        m = m @ _dh(theta, d, a, alpha_deg)
    return joints, m[:3, 3].copy()


# Truc quay + TCP o tu the home (q=0), tinh tu bang DH — robot3_freecad_joint_control.py dung de xoay link
_joints0, _tcp0 = joint_frames(np.zeros(4))
JOINT_AXES = [
    (tuple(float(v) for v in o), tuple(round(float(v), 9) + 0.0 for v in ax))
    for o, ax in _joints0
]
TCP_HOME_MM = tuple(float(v) for v in _tcp0)


def ik(P):
    """Dong hoc nguoc: chi vi tri TCP (3 phuong trinh, 4 goc) - Newton + nghich dao suy bien."""
    P = np.asarray(P, dtype=float).reshape(3)

    def err(q):
        return fk(q)[:3, 3] - P

    # q1: goc tu chot q1 toi diem dich tren mat phang XY. q2, q3, q4 bat dau tu 0.
    q1 = np.arctan2(P[1] - JOINT_AXES[0][0][1], P[0] - JOINT_AXES[0][0][0])
    q = np.array([q1, 0.0, 0.0, 0.0], dtype=float)
    lam = 1e-4
    h = 1e-6

    for _ in range(300):
        e = err(q)
        if np.linalg.norm(e) < 1e-8:
            return (q + np.pi) % (2 * np.pi) - np.pi
        J = np.empty((3, 4))
        for k in range(4):
            dq = np.zeros(4)
            dq[k] = h
            J[:, k] = (err(q + dq) - err(q - dq)) / (2 * h)
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), e)
        q = q - dq

    raise ValueError("IK khong hoi tu - diem co the ngoai tam voi")


def tcp_error_mm(target_mm, tcp_mm):
    """Sai so TCP so voi diem nhap. Tra ve (e_xyz, sai_so_TB) - mm."""
    t = np.asarray(target_mm, dtype=float).reshape(3)
    p = np.asarray(tcp_mm, dtype=float).reshape(3)
    e = p - t
    mae = float(np.mean(np.abs(e)))
    return e, mae


def _parse_args():
    if len(sys.argv) >= 4:
        x, y, z = map(float, sys.argv[1:4])
        return x, y, z
    s = input("Nhap X Y Z (mm): ").strip()
    if not s:
        sys.exit("Can nhap X Y Z.")
    parts = s.replace(",", " ").split()
    if len(parts) < 3:
        sys.exit("Can it nhat 3 so: X Y Z")
    x, y, z = map(float, parts[:3])
    return x, y, z


if __name__ == "__main__":
    x, y, z = _parse_args()
    P = np.array([x, y, z])

    try:
        q = ik(P)
    except ValueError as e:
        sys.exit(str(e))

    q_deg = np.degrees(q)
    tcp = fk(q)[:3, 3]
    e, mae = tcp_error_mm(P, tcp)
    print("Diem (mm): X=%.4f Y=%.4f Z=%.4f" % (x, y, z))
    print("FK kiem tra TCP (mm): %.4f, %.4f, %.4f" % (tcp[0], tcp[1], tcp[2]))
    print(
        "Sai so FK: dx=%.4f dy=%.4f dz=%.4f | TB=%.4f mm"
        % (e[0], e[1], e[2], mae)
    )
    print("TARGET_MM = [%.6f, %.6f, %.6f]" % (x, y, z))
    print("Q_DEG = [%s]" % ", ".join("%.6f" % v for v in q_deg))
    print("q (do):", np.round(q_deg, 4))
    print("q (rad):", np.round(q, 6))
    print("")
    print("Copy 2 dong TARGET_MM va Q_DEG vao robot3_freecad_joints_to_tcp.py")
    print("Trong FreeCAD Python console:")
    print('  exec(open("/home/thinh/ros2_ws/robot3_freecad_joints_to_tcp.py", encoding="utf-8").read())')
