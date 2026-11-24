#!/usr/bin/env python3
"""
Robot 1 (CT3_Robot_1.STEP): bang DH (mm) -> FK / IK vi tri TCP: nhap X Y Z -> in q1..q5 (q5 = 0).

Cung quy uoc ma tran DH voi robot3_point_to_joints.py: (d, a, alpha_deg, theta_offset_deg).
Robot 1 co 5 khop quay (khop 6 = kim kep, khong tinh vao IK):
    q1 xoay than (+Z), q2 vai (-Y), q3 khuyu (-Y), q4 co tay 1 (-Y), q5 co tay 2 (+Z)
Bang DH tinh tu tam cac dia (Disk) cua servo trong CT3_Robot_1.STEP khi q = 0 (canh tay thang dung).

    python3 robot1_point_to_joints.py
    python3 robot1_point_to_joints.py 150 20 300
"""
import sys

import numpy as np

# (d mm, a mm, alpha do, theta_offset do). q = 0, canh tay thang dung.
# So do dia servo + dinh TCP: xem robot1_freecad_joint_control.py (JOINT_AXES_CAD, TCP_HOME_CAD_MM).
# q2 q3 q4 quay quanh -Y, nen toa do Y cua tam dia khong dua vao bang (diem nam tren truc).
#
#   q1 (-0.535, -1.251, 78.75)     q2 (10.090, *, 92.397)    q3 (*, *, 170.183)
#   q4 (*, *, 272.183)             q5 (37.408, 15.312, *)    TCP (32.358, 18.082, 429.199)
DH = [
    # Hang 1: goc CAD -> tam q1.  d = z_q1.  a, theta = doan XY toi q1.
    (78.75, 1.245732716, 0.0, -113.15436),
    (0.0, 0.0, 0.0, 0.0),                              # hang 2 - q1, truc +Z
    # Hang 3: q1 -> q2.  d = 92.397-78.75.  a = 10.090-(-0.535).  alpha 90 lat Z thanh -Y.
    (13.647, 10.625, 90.0, 113.148945),
    (0.0, 0.0, 0.0, 0.0),                              # hang 4 - q2, truc -Y
    # Hang 5: q2 -> q3, di len theo Z.  a = 170.183-92.397.  theta 90 de huong +Z.
    (0.0, 77.786, 0.0, 90.0),
    (0.0, 0.0, 0.0, 0.0),                              # hang 6 - q3, truc -Y
    # Hang 7: q3 -> q4, di len theo Z.  a = 272.183-170.183 = 102.
    (0.0, 102.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0),                              # hang 8 - q4, truc -Y
    # Hang 9: q4 -> q5.  a = x_q5-x_q4 = 27.294.  alpha -90 lat truc thanh +Z.
    (-16.563, 27.294, -90.0, -90.0),
    (0.0, 0.0, 0.0, 0.0),                              # hang 10 - q5, truc +Z
    # Hang 11: q5 -> TCP.  d = 429.199-272.183 = 157.016.
    (157.016, 5.76, 0.0, 151.25244),
]
JOINT_ROWS = [1, 3, 5, 7, 9]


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
    """Tam khop + truc quay (mm), TCP (mm)."""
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


# Truc quay + TCP o tu the home (q=0), tinh tu bang DH
_joints0, _tcp0 = joint_frames(np.zeros(5))
JOINT_AXES = [
    (tuple(float(v) for v in o), tuple(round(float(v), 9) + 0.0 for v in ax))
    for o, ax in _joints0
]
TCP_HOME_MM = tuple(float(v) for v in _tcp0)


# Diem bat dau q2, q3, q4 (do) cho Newton. q2, q3, q4 cung truc Y (du 1 bac tu do) nen co
# nhieu nghiem -> thu vai diem bat dau roi chon nghiem co cac goc nho nhat.
IK_STARTS_DEG = [(0, 0, 0), (30, -60, 30), (20, -40, 20), (45, -90, 45)]


def _newton(P, q_start):
    """Newton + nghich dao suy bien cho q1..q4 (q5 giu = 0). Tra ve q (rad) hoac None neu khong hoi tu."""
    q = np.array(q_start, dtype=float)
    lam = 1e-4
    h = 1e-6
    n = 4  # so goc giai IK (q1..q4)

    def err(q):
        return fk(q)[:3, 3] - P

    for _ in range(300):
        e = err(q)
        if np.linalg.norm(e) < 1e-8:
            return (q + np.pi) % (2 * np.pi) - np.pi
        J = np.empty((3, n))
        for k in range(n):
            dq = np.zeros(5)
            dq[k] = h
            J[:, k] = (err(q + dq) - err(q - dq)) / (2 * h)
        q[:n] -= J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), e)
    return None


def ik(P):
    """Dong hoc nguoc: chi vi tri TCP (3 phuong trinh, 4 goc q1..q4).
    q5 (xoay kep) khong dung de dat vi tri nen giu = 0."""
    P = np.asarray(P, dtype=float).reshape(3)

    # q1: goc tu truc q1 toi diem dich tren mat phang XY.
    q1 = np.arctan2(P[1] - JOINT_AXES[0][0][1], P[0] - JOINT_AXES[0][0][0])

    best = None
    for st in IK_STARTS_DEG:
        q = _newton(P, [q1, *np.radians(st), 0.0])
        if q is not None and (best is None or np.sum(np.abs(q)) < np.sum(np.abs(best))):
            best = q
    if best is None:
        raise ValueError("IK khong hoi tu - diem co the ngoai tam voi")
    return best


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
    print("Copy 2 dong TARGET_MM va Q_DEG vao robot1_freecad_joints_to_tcp.py")
    print("Trong FreeCAD Python console:")
    print('  exec(open("/home/thinh/ros2_ws/robot1_freecad_joints_to_tcp.py", encoding="utf-8").read())')
