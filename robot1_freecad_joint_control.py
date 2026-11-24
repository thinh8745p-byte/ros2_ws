# Robot 1 — dieu khien goc khop tren FreeCAD (co GUI).
#
# 1) Mo ~/ros2_ws/CT3_Robot_1.STEP
# 2) Python console:
#    exec(open("/home/thinh/ros2_ws/robot1_freecad_joint_control.py", encoding="utf-8").read())
#
# Truc quay va TCP la so do tren CT3_Robot_1.STEP (tu the home, canh tay thang dung), khong lay tu bang DH.
# Sua bang DH trong robot1_point_to_joints.py se khong lam sai so FreeCAD thanh 0.
# Robot 1 co 5 khop: q1 xoay than, q2 vai, q3 khuyu, q4 co tay 1, q5 co tay 2.
# Khop 6 (kim kep) khong dieu khien — kep dung yen.
#
# Chinh JOINT_LIMITS_DEG ben duoi khi ban thu tay tim gioi han.

import time

import FreeCAD as App
import FreeCADGui as Gui
import numpy as np

try:
    from PySide2 import QtCore, QtWidgets
except ImportError:
    from PySide import QtCore, QtWidgets  # FreeCAD cu hon

# Do tren dia (Disk) cua servo trong CT3_Robot_1.STEP khi q = 0 (mm). Huong quay giong robot 2, 3: q1 q5 = +Z, q2 q3 q4 = -Y.
JOINT_AXES_CAD = [
    ((-0.534856, -1.250990, 78.75), (0.0, 0.0, 1.0)),       # q1 xoay than, dia 1 giua Base va Link_1
    ((10.090, 32.066, 92.397), (0.0, -1.0, 0.0)),           # q2 vai, dia giua Link_1 va Link_2
    ((10.114, -13.922, 170.183), (0.0, -1.0, 0.0)),         # q3 khuyu, dia giua Link_2 va Link_3
    ((10.114, 35.578, 272.183), (0.0, -1.0, 0.0)),          # q4 co tay 1, dia giua Link_3 va Link_4
    ((37.408, 15.312, 316.870), (0.0, 0.0, 1.0)),           # q5 co tay 2, dia giua Link_4 va Link_5
]
TCP_HOME_CAD_MM = (32.3576, 18.0823, 429.199)               # dinh holder-1 (Link_5), Vertex ban chon

N_JOINTS = len(JOINT_AXES_CAD)

# ===== GIOI HAN KHOP (do) — chinh khi test tay =====
JOINT_LIMITS_DEG = [
    (-180.0, 180.0),  # q1
    (-180.0, 180.0),  # q2
    (-180.0, 180.0),  # q3
    (-180.0, 180.0),  # q4
    (-180.0, 180.0),  # q5
]

ANIMATE_STEPS = 40  # 0 = nhay ngay (khong chay muot)
ANIMATE_PAUSE = 0.08  # giay nghi moi buoc; tang so nay de quay cham hon
CLAMP_TO_LIMITS = False  # True: keo goc ve trong gioi han; False: chi canh bao


def _find_link(doc, i):
    """Tim Link_i: Label 'Link_i.step' (khi import STEP) hoac 'Link_i'; hoac Name 'Link_i_step'."""
    for label in ("Link_%d.step" % i, "Link_%d" % i):
        found = doc.getObjectsByLabel(label)
        if found:
            return found[0]
    obj = doc.getObject("Link_%d_step" % i)
    if obj:
        return obj
    labels = sorted({o.Label for o in doc.Objects if o.Label.startswith("Link_")})
    raise RuntimeError("Khong thay Link_%d. Labels Link co trong file: %s" % (i, labels))


class RobotArm:
    def __init__(self):
        doc = App.ActiveDocument
        if doc is None:
            raise RuntimeError("Chua mo file robot (STEP).")
        V = App.Vector
        self.doc = doc
        self.links = [_find_link(doc, i + 1) for i in range(N_JOINTS)]

        if not hasattr(App, "_robot_home"):
            App._robot_home = {}
        if doc.Name not in App._robot_home:
            App._robot_home[doc.Name] = [link.Placement.copy() for link in self.links]
        # Moi lan exec: ve tu the goc STEP (tranh cache cu -> robot dung im)
        for link, home in zip(self.links, App._robot_home[doc.Name]):
            link.Placement = home.copy()
        self._home = [p.copy() for p in App._robot_home[doc.Name]]

        self.q_deg = np.zeros(N_JOINTS)
        self._placements = list(self._home)
        # TCP home (CAD), gan vao Link_5 o tu the home
        ref = V(*TCP_HOME_CAD_MM)
        self._tip_local = self._home[N_JOINTS - 1].inverse().multVec(ref)
        self.TIP0 = V(ref.x, ref.y, ref.z)

        for i, (pt, ax) in enumerate(JOINT_AXES_CAD):
            print(
                "q%d | truc qua (%.3f, %.3f, %.3f), huong (%.0f, %.0f, %.0f)"
                % (i + 1, pt[0], pt[1], pt[2], ax[0], ax[1], ax[2])
            )
        tip0 = self.tcp()
        print("TCP (q=0): (%.3f, %.3f, %.3f)" % (tip0.x, tip0.y, tip0.z))

    def _placement(self, q_deg):
        """Link_i = G1*G2*...*Gi * home_i, Gj = quay qj quanh truc j (toa do home)."""
        V = App.Vector
        g = App.Placement()
        self._placements = []
        for i in range(N_JOINTS):
            pt, ax = JOINT_AXES_CAD[i]
            rot = App.Rotation(V(*ax), float(q_deg[i]))
            g = g.multiply(App.Placement(V(), rot, V(*pt)))  # quay quanh diem pt
            self._placements.append(g.multiply(self._home[i]))
        for link, pl in zip(self.links, self._placements):
            link.Placement = pl

    def apply(self, q_deg, animate_steps=0):
        q = np.array(q_deg, dtype=float).reshape(N_JOINTS)
        msgs = []
        for i, (lo, hi) in enumerate(JOINT_LIMITS_DEG):
            if q[i] < lo or q[i] > hi:
                msgs.append("q%d=%.2f ngoai [%.0f, %.0f]" % (i + 1, q[i], lo, hi))
                if CLAMP_TO_LIMITS:
                    q[i] = min(hi, max(lo, q[i]))
        if msgs:
            print("CANH BAO gioi han:", "; ".join(msgs))

        steps = int(animate_steps) if animate_steps else 0
        if steps > 1:
            q0 = self.q_deg.copy()
            for k in range(1, steps + 1):
                t = k / steps
                qi = (1 - t) * q0 + t * q
                self._placement(qi)
                self.doc.recompute()
                Gui.updateGui()
                time.sleep(ANIMATE_PAUSE)
        else:
            self._placement(q)
            self.doc.recompute()
        try:
            Gui.updateGui()
        except Exception:
            pass

        self.q_deg = q.copy()
        tip = self.tcp()
        print(
            "q (do): %s" % np.round(q, 2),
            "| TCP (mm): %.3f, %.3f, %.3f" % (tip.x, tip.y, tip.z),
        )
        return q

    def tcp(self):
        return self._placements[N_JOINTS - 1].multVec(self._tip_local)


class JointDialog(QtWidgets.QDialog):
    def __init__(self, arm):
        super(JointDialog, self).__init__()
        self.arm = arm
        self.setWindowTitle("Goc khop robot 1 (do)")
        layout = QtWidgets.QVBoxLayout(self)
        self.spins = []
        grid = QtWidgets.QGridLayout()
        for i in range(N_JOINTS):
            lo, hi = JOINT_LIMITS_DEG[i]
            grid.addWidget(QtWidgets.QLabel("q%d" % (i + 1)), i, 0)
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(1.0)
            sp.setValue(0.0)
            self.spins.append(sp)
            grid.addWidget(sp, i, 1)
            grid.addWidget(QtWidgets.QLabel("[%.0f, %.0f]" % (lo, hi)), i, 2)
        layout.addLayout(grid)

        row = QtWidgets.QHBoxLayout()
        btn_go = QtWidgets.QPushButton("Ap dung / chay")
        btn_go.clicked.connect(self._apply)
        btn_zero = QtWidgets.QPushButton("Ve 0")
        btn_zero.clicked.connect(self._zero)
        btn_home = QtWidgets.QPushButton("Lu tu the hien tai")
        btn_home.clicked.connect(self._recapture_home)
        row.addWidget(btn_go)
        row.addWidget(btn_zero)
        row.addWidget(btn_home)
        layout.addLayout(row)

        self.lbl = QtWidgets.QLabel("TCP: —")
        layout.addWidget(self.lbl)
        self.setMinimumWidth(320)

    def _read_q(self):
        return [sp.value() for sp in self.spins]

    def _apply(self):
        q = self.arm.apply(self._read_q(), animate_steps=ANIMATE_STEPS)
        for i, sp in enumerate(self.spins):
            sp.blockSignals(True)
            sp.setValue(float(q[i]))
            sp.blockSignals(False)
        t = self.arm.tcp()
        self.lbl.setText("TCP (mm): %.3f, %.3f, %.3f" % (t.x, t.y, t.z))

    def _zero(self):
        for sp in self.spins:
            sp.setValue(0.0)
        self._apply()

    def _recapture_home(self):
        """Neu mo file moi: xoa tu the goc da luu cua document nay."""
        doc = App.ActiveDocument
        if doc and hasattr(App, "_robot_home") and doc.Name in App._robot_home:
            del App._robot_home[doc.Name]
        print("Da xoa tu the goc da luu. Chay lai exec macro de bat tu the hien tai.")


def start_joint_control_gui():
    """Mo cua so slider — goi khi exec truc tiep file nay."""
    if hasattr(App, "_joint_dialog"):
        App._joint_dialog.close()
    App._robot_arm = RobotArm()
    App._joint_dialog = JointDialog(App._robot_arm)
    App._joint_dialog.show()
    print("Base co dinh. q1, q5 quay quanh +Z; q2, q3, q4 quay quanh truc -Y.")
    print("Da mo cua so dieu khien.")


# robot1_freecad_joints_to_tcp.py dat _IMPORT_FOR_JOINTS_ONLY=True truoc khi load -> khong mo GUI
if __name__ in ("__main__", "__console__") and not globals().get(
    "_IMPORT_FOR_JOINTS_ONLY"
):
    start_joint_control_gui()
