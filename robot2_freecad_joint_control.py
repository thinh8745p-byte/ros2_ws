# Robot 2 — dieu khien goc khop tren FreeCAD (co GUI).
#
# 1) Mo ~/ros2_ws/CT3_Robot_2.STEP
# 2) Python console:
#    exec(open("/home/thinh/ros2_ws/robot2_freecad_joint_control.py", encoding="utf-8").read())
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

# TCP world (mm) o tu the home — do tren CAD (Vertex7 / dau tool), gan Link_4
_TCP_HOME_REF_MM = (258.313202, -16.0, 251.121536)


class RobotArm:
    def __init__(self):
        doc = App.ActiveDocument
        if doc is None:
            raise RuntimeError("Chua mo file robot (STEP).")
        V = App.Vector
        self.doc = doc
        self.base = doc.getObjectsByLabel("Base")
        self.base = self.base[0] if self.base else None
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
        App._orig_pl = [p.copy() for p in App._robot_home[doc.Name]]

        if self.base:
            if doc.Name not in getattr(App, "_base_home", {}):
                if not hasattr(App, "_base_home"):
                    App._base_home = {}
                App._base_home[doc.Name] = self.base.Placement.copy()
            self.base.Placement = App._base_home[doc.Name].copy()

        o = App._orig_pl
        self._off = [o[i].inverse().multiply(o[i + 1]) for i in range(3)]
        self.q_deg = np.zeros(4)
        self._placements = []
        self._placement(self.q_deg)
        # TCP home CAD (Y=-16 mm), gan vao Link_4 sau khi da dat q=0
        ref = V(*_TCP_HOME_REF_MM)
        self._tip_local = self._placements[3].inverse().multVec(ref)
        self.TIP0 = V(ref.x, ref.y, ref.z)
        for i, pl in enumerate(o):
            z_w = pl.Rotation.multVec(V(0, 0, 1))
            print(
                "q%d | Link_%d | truc quay = truc Z local CAD -> world (%.2f, %.2f, %.2f)"
                % (i + 1, i + 1, z_w.x, z_w.y, z_w.z)
            )
        tip0 = self.tcp()
        print(
            "TCP (q=0): (%.3f, %.3f, %.3f)" % (tip0.x, tip0.y, tip0.z)
        )

    def _fix_base(self):
        if self.base and hasattr(App, "_base_home") and self.doc.Name in App._base_home:
            self.base.Placement = App._base_home[self.doc.Name].copy()

    def _placement(self, q_deg):
        """Moi qi quanh truc Z local Link_i (chuoi cha-con tu Placement CAD)."""
        self._fix_base()
        o = App._orig_pl
        V = App.Vector
        r = [App.Rotation(V(0, 0, 1), float(q_deg[i])) for i in range(4)]

        p0 = App.Placement(o[0].Base, o[0].Rotation * r[0])
        p1 = p0.multiply(self._off[0]).multiply(App.Placement(V(), r[1], V()))
        p2 = p1.multiply(self._off[1]).multiply(App.Placement(V(), r[2], V()))
        p3 = p2.multiply(self._off[2]).multiply(App.Placement(V(), r[3], V()))

        self._placements = [p0, p1, p2, p3]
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
        if len(self._placements) >= 4:
            return self._placements[3].multVec(self._tip_local)
        return self.TIP0


class JointDialog(QtWidgets.QDialog):
    def __init__(self, arm):
        super(JointDialog, self).__init__()
        self.arm = arm
        self.setWindowTitle("Goc khop robot (do)")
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
            sp.valueChanged.connect(self._on_spin)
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

    def _on_spin(self):
        pass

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
        if doc and hasattr(App, "_base_home") and doc.Name in App._base_home:
            del App._base_home[doc.Name]
        print("Da xoa tu the goc da luu. Chay lai exec macro de bat tu the hien tai.")


def start_joint_control_gui():
    """Mo cua so slider — goi khi exec truc tiep file nay."""
    if hasattr(App, "_joint_dialog"):
        App._joint_dialog.close()
    App._robot_arm = RobotArm()
    App._joint_dialog = JointDialog(App._robot_arm)
    App._joint_dialog.show()
    print("Base co dinh. Moi khop: quay truc Z local Link (chuoi cha-con tu CAD).")
    print("Da mo cua so dieu khien.")


# robot2_freecad_joints_to_tcp.py dat _IMPORT_FOR_JOINTS_ONLY=True truoc khi load -> khong mo GUI
if __name__ in ("__main__", "__console__") and not globals().get(
    "_IMPORT_FOR_JOINTS_ONLY"
):
    start_joint_control_gui()
