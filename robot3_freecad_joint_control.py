# Robot 3 — dieu khien goc khop tren FreeCAD (co GUI).
#
# 1) Mo ~/ros2_ws/CT3_Robot_3.STEP
# 2) Python console:
#    exec(open("/home/thinh/ros2_ws/robot3_freecad_joint_control.py", encoding="utf-8").read())
#
# Truc quay va TCP la so do tren CT3_Robot_3.STEP (tu the home), khong lay tu bang DH.
# Sua bang DH trong robot3_point_to_joints.py se khong lam sai so FreeCAD thanh 0.
# Khac robot 2: q1, q2 quay quanh chot lech tam voi goc toa do cua Link, nen khong
# the xoay quanh Placement cua Link nhu robot 2.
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

# Do tren mat tru / dinh cua CT3_Robot_3.STEP khi q = 0 (mm). Huong quay giong robot 2: q1 q2 = +Z, q3 q4 = -Y.
JOINT_AXES_CAD = [
    ((-106.670000, 5.678000, 35.0), (0.0, 0.0, 1.0)),       # q1 chot R10 giua Base va Link_1
    ((-27.801017, 19.380535, 78.4), (0.0, 0.0, 1.0)),       # q2 chot R10 giua Link_1 va Link_2
    ((-21.594407, 0.0, 206.400000), (0.0, -1.0, 0.0)),      # q3 lo giua Link_2 va Link_3
    ((133.918786, 0.0, 251.121534), (0.0, -1.0, 0.0)),      # q4 lo giua Link_3 va Link_4
]
TCP_HOME_CAD_MM = (268.918786, -1.272192, 251.121534)       # dinh xa nhat cua Link_4

# ===== GIOI HAN KHOP (do) — chinh khi test tay =====
JOINT_LIMITS_DEG = [
    (-180.0, 180.0),  # q1
    (-180.0, 180.0),  # q2
    (-180.0, 180.0),  # q3
    (-180.0, 180.0),  # q4
]

ANIMATE_STEPS = 40  # 0 = nhay ngay (khong chay muot)
ANIMATE_PAUSE = 0.08  # giay nghi moi buoc; tang so nay de quay cham hon
CLAMP_TO_LIMITS = False  # True: keo goc ve trong gioi han; False: chi canh bao


class RobotArm:
    def __init__(self):
        doc = App.ActiveDocument
        if doc is None:
            raise RuntimeError("Chua mo file robot (STEP).")
        V = App.Vector
        self.doc = doc
        self.links = []
        for name in ("Link_1", "Link_2", "Link_3", "Link_4"):
            found = doc.getObjectsByLabel(name)
            if not found:
                labels = sorted({o.Label for o in doc.Objects})
                raise RuntimeError(
                    "Khong thay Label %s. Labels co trong file: %s"
                    % (name, labels[:20])
                )
            self.links.append(found[0])

        if not hasattr(App, "_robot_home"):
            App._robot_home = {}
        if doc.Name not in App._robot_home:
            App._robot_home[doc.Name] = [link.Placement.copy() for link in self.links]
        # Moi lan exec: ve tu the goc STEP (tranh cache cu -> robot dung im)
        for link, home in zip(self.links, App._robot_home[doc.Name]):
            link.Placement = home.copy()
        self._home = [p.copy() for p in App._robot_home[doc.Name]]

        self.q_deg = np.zeros(4)
        self._placements = list(self._home)
        # TCP home (CAD), gan vao Link_4 o tu the home
        ref = V(*TCP_HOME_CAD_MM)
        self._tip_local = self._home[3].inverse().multVec(ref)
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
        for i in range(4):
            pt, ax = JOINT_AXES_CAD[i]
            rot = App.Rotation(V(*ax), float(q_deg[i]))
            g = g.multiply(App.Placement(V(), rot, V(*pt)))  # quay quanh diem pt
            self._placements.append(g.multiply(self._home[i]))
        for link, pl in zip(self.links, self._placements):
            link.Placement = pl

    def apply(self, q_deg, animate_steps=0):
        q = np.array(q_deg, dtype=float).reshape(4)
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
        return self._placements[3].multVec(self._tip_local)


class JointDialog(QtWidgets.QDialog):
    def __init__(self, arm):
        super(JointDialog, self).__init__()
        self.arm = arm
        self.setWindowTitle("Goc khop robot 3 (do)")
        layout = QtWidgets.QVBoxLayout(self)
        self.spins = []
        grid = QtWidgets.QGridLayout()
        for i in range(4):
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
    print("Base co dinh. q1, q2 quay quanh chot dung; q3, q4 quay quanh truc -Y.")
    print("Da mo cua so dieu khien.")


# robot3_freecad_joints_to_tcp.py dat _IMPORT_FOR_JOINTS_ONLY=True truoc khi load -> khong mo GUI
if __name__ in ("__main__", "__console__") and not globals().get(
    "_IMPORT_FOR_JOINTS_ONLY"
):
    start_joint_control_gui()
