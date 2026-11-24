# Robot 1 — nhap X Y Z tren FreeCAD -> IK -> xoay robot -> sai so (FK + CAD)
#
# 1) Mo ~/ros2_ws/CT3_Robot_1.STEP
# 2) Python console:
#    exec(open("/home/thinh/ros2_ws/robot1_freecad_point_to_tcp.py", encoding="utf-8").read())
#
# Gop robot1_point_to_joints.py + robot1_freecad_joints_to_tcp.py (khong can copy TARGET_MM / Q_DEG).

import importlib.util
import os

import FreeCAD as App
import numpy as np

try:
    from PySide2 import QtWidgets
except ImportError:
    from PySide import QtWidgets

_WS = os.path.expanduser("~/ros2_ws")
_CONTROL = os.path.join(_WS, "robot1_freecad_joint_control.py")
_P2J = os.path.join(_WS, "robot1_point_to_joints.py")


def _load_modules():
    spec = importlib.util.spec_from_file_location(
        "robot1_freecad_joint_control_fc", _CONTROL
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["_IMPORT_FOR_JOINTS_ONLY"] = True
    spec.loader.exec_module(mod)

    spec2 = importlib.util.spec_from_file_location("robot1_point_to_joints_fc", _P2J)
    p2j = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(p2j)
    return mod, p2j


_control_mod, _p2j = _load_modules()
RobotArm = _control_mod.RobotArm
ANIMATE_STEPS = _control_mod.ANIMATE_STEPS
N_JOINTS = 5


def _parse_coord(text, axis):
    s = str(text).strip().replace(",", ".")
    if not s:
        raise ValueError("Chua nhap %s (mm)." % axis)
    try:
        return float(s)
    except ValueError:
        raise ValueError("%s khong hop le: %r" % (axis, text))


def run_home(animate_steps=None):
    """Ve tu the home STEP: tat ca goc khop = 0."""
    App._robot_arm = RobotArm()
    steps = ANIMATE_STEPS if animate_steps is None else int(animate_steps)
    q0 = [0.0] * N_JOINTS
    App._robot_arm.apply(q0, animate_steps=steps)
    tip = App._robot_arm.tcp()
    print("")
    print("Ve goc khop q=0.")
    print(
        "TCP FreeCAD (mm): %.4f, %.4f, %.4f" % (tip.x, tip.y, tip.z)
    )
    return tip


def run_point_to_tcp(x_mm, y_mm, z_mm, animate_steps=None):
    """IK tu DH, ap goc len FreeCAD, tra ve dict ket qua + in console."""
    P = np.array([x_mm, y_mm, z_mm], dtype=float)
    q = _p2j.ik(P)
    q_deg = np.degrees(q).tolist()

    App._robot_arm = RobotArm()
    steps = ANIMATE_STEPS if animate_steps is None else int(animate_steps)
    App._robot_arm.apply(q_deg, animate_steps=steps)

    tcp_fk = _p2j.fk(q)[:3, 3]
    e_fk, mae_fk = _p2j.tcp_error_mm(P, tcp_fk)

    tip = App._robot_arm.tcp()
    tcp_cad = np.array([tip.x, tip.y, tip.z], dtype=float)
    e_cad, mae_cad = _p2j.tcp_error_mm(P, tcp_cad)

    print("")
    print("Diem nhap (mm): X=%.4f Y=%.4f Z=%.4f" % (x_mm, y_mm, z_mm))
    print("Q_DEG = [%s]" % ", ".join("%.6f" % v for v in q_deg))
    print(
        "FK (DH) TCP (mm): %.4f, %.4f, %.4f"
        % (tcp_fk[0], tcp_fk[1], tcp_fk[2])
    )
    print(
        "FreeCAD TCP (mm): %.4f, %.4f, %.4f"
        % (tcp_cad[0], tcp_cad[1], tcp_cad[2])
    )
    print(
        "Sai so CAD: dx=%.4f dy=%.4f dz=%.4f | TB=%.4f mm"
        % (e_cad[0], e_cad[1], e_cad[2], mae_cad)
    )

    return {
        "target_mm": [x_mm, y_mm, z_mm],
        "q_deg": q_deg,
        "tcp_fk_mm": tcp_fk.tolist(),
        "tcp_cad_mm": tcp_cad.tolist(),
        "err_fk": {"e": e_fk.tolist(), "mae": mae_fk},
        "err_cad": {"e": e_cad.tolist(), "mae": mae_cad},
    }


class PointToTcpDialog(QtWidgets.QDialog):
    def __init__(self):
        super(PointToTcpDialog, self).__init__()
        self.setWindowTitle("Robot 1 — diem TCP (mm)")
        layout = QtWidgets.QVBoxLayout(self)

        grid = QtWidgets.QGridLayout()
        self.ed_x = QtWidgets.QLineEdit()
        self.ed_y = QtWidgets.QLineEdit()
        self.ed_z = QtWidgets.QLineEdit()
        for ed in (self.ed_x, self.ed_y, self.ed_z):
            ed.setPlaceholderText("mm")
            ed.clear()
        grid.addWidget(QtWidgets.QLabel("X"), 0, 0)
        grid.addWidget(self.ed_x, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Y"), 1, 0)
        grid.addWidget(self.ed_y, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Z"), 2, 0)
        grid.addWidget(self.ed_z, 2, 1)
        layout.addLayout(grid)

        btn_row = QtWidgets.QHBoxLayout()
        btn_run = QtWidgets.QPushButton("Tinh IK + ap dung")
        btn_run.clicked.connect(self._run)
        btn_zero = QtWidgets.QPushButton("Ve 0 (goc khop)")
        btn_zero.clicked.connect(self._go_home)
        btn_close = QtWidgets.QPushButton("Dong")
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_run)
        btn_row.addWidget(btn_zero)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self.lbl = QtWidgets.QLabel(
            "Nhap X Y Z (mm). IK dung bang DH; robot xoay theo CAD (5 khop q1..q5)."
        )
        self.lbl.setWordWrap(True)
        layout.addWidget(self.lbl)
        self.setMinimumWidth(360)

    def _read_xyz(self):
        return (
            _parse_coord(self.ed_x.text(), "X"),
            _parse_coord(self.ed_y.text(), "Y"),
            _parse_coord(self.ed_z.text(), "Z"),
        )

    def _go_home(self):
        try:
            tip = run_home()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Loi", str(e))
            return
        self.ed_x.clear()
        self.ed_y.clear()
        self.ed_z.clear()
        self.lbl.setText(
            "Da ve q=0 (tu the home STEP).\n"
            "TCP (mm): %.3f, %.3f, %.3f" % (tip.x, tip.y, tip.z)
        )

    def _run(self):
        try:
            x, y, z = self._read_xyz()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Nhap lieu", str(e))
            return
        try:
            r = run_point_to_tcp(x, y, z)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(
                self, "IK", str(e) or "IK khong hoi tu."
            )
            return
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Loi", str(e))
            return

        ec = r["err_cad"]
        q = r["q_deg"]
        self.lbl.setText(
            "q (do): %s\n"
            "CAD: dx=%.3f dy=%.3f dz=%.3f"
            % (
                ", ".join("%.2f" % v for v in q),
                ec["e"][0],
                ec["e"][1],
                ec["e"][2],
            )
        )


def start_point_to_tcp_gui():
    if hasattr(App, "_robot1_point_to_tcp_dialog"):
        try:
            App._robot1_point_to_tcp_dialog.close()
        except Exception:
            pass
    App._robot1_point_to_tcp_dialog = PointToTcpDialog()
    App._robot1_point_to_tcp_dialog.show()
    print("Da mo cua so nhap X Y Z (robot 1).")


if __name__ in ("__main__", "__console__"):
    start_point_to_tcp_gui()
