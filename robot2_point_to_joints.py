#!/usr/bin/env python3
"""
Bang DH (mm) -> FK / IK vi tri TCP: nhap X Y Z -> in q1..q4.

Cung quy uoc ma tran DH voi code.py: (d, a, alpha_deg, theta_offset_deg).

    python3 robot2_point_to_joints.py
    python3 robot2_point_to_joints.py 258.313 0 251.122
"""
import sys

import numpy as np

# (d mm, a mm, alpha deg, theta_offset deg) — Classic DH nhu bang ban nhap
DH = [
    (0.0, -100, 0.0, 0.0),       # hang 1 - trung gian
    (78.4, 0.0, 0.0, 0.0),          # hang 2 - khop 1
    (0.0, 67.8, 0.0, 0.0),          # hang 3 - trung gian
    (128.07, 0.0, 90.0, 0.0),        # hang 4 - khop 2
    (0.0, 0.0, 0.0, 0.0),           # hang 5 - khop 3
    (16, 161.816, 0.0, 16.044),    # hang 6 - trung gian
    (0.0, 0.0, 0.0, -16.044),       # hang 7 - trung gian
    (0.0, 135.1, 0.0, 0.0),         # hang 8 - khop 4
]
JOINT_ROWS = [1, 3, 4, 7]  # q1..q4 o hang 2,4,5,8 (chi so 0-based)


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


def ik(P):
    """Dong hoc nguoc: chi vi tri TCP (3 phuong trinh, 4 goc) — Newton + nghich dao suy bien."""
    P = np.asarray(P, dtype=float).reshape(3)

    def err(q):
        return fk(q)[:3, 3] - P

    q1 = np.arctan2(P[1], P[0])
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

    raise ValueError("IK khong hoi tu — diem co the ngoai tam voi")


def tcp_error_mm(target_mm, tcp_mm):
    """Sai so TCP so voi diem nhap. Tra ve (e_xyz, sai_so_TB) — mm."""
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
        "Sai so FK (DH): dx=%.4f dy=%.4f dz=%.4f | TB=%.4f mm"
        % (e[0], e[1], e[2], mae)
    )
    print("TARGET_MM = [%.6f, %.6f, %.6f]" % (x, y, z))
    print("Q_DEG = [%s]" % ", ".join("%.6f" % v for v in q_deg))
    print("q (do):", np.round(q_deg, 4))
    print("q (rad):", np.round(q, 6))
    print("")
    print("Copy 2 dong TARGET_MM va Q_DEG vao robot2_freecad_joints_to_tcp.py")
    print("Trong FreeCAD Python console:")
    print('  exec(open("/home/thinh/ros2_ws/robot2_freecad_joints_to_tcp.py", encoding="utf-8").read())')
