# Robot 3 — ap goc + sai so TCP FreeCAD (copy TARGET_MM va Q_DEG tu robot3_point_to_joints.py)
# exec(open("/home/thinh/ros2_ws/robot3_freecad_joints_to_tcp.py", encoding="utf-8").read())

TARGET_MM = [90.000000, 140.000000, 150.000000]
Q_DEG = [74.768690, -52.641687, -62.853023, 117.112927]

import importlib.util
import os

import FreeCAD as App

_CONTROL = os.path.expanduser("~/ros2_ws/robot3_freecad_joint_control.py")
_spec = importlib.util.spec_from_file_location("robot3_freecad_joint_control_fc", _CONTROL)
_mod = importlib.util.module_from_spec(_spec)
_mod.__dict__["_IMPORT_FOR_JOINTS_ONLY"] = True
_spec.loader.exec_module(_mod)

_P2J = os.path.expanduser("~/ros2_ws/robot3_point_to_joints.py")
_spec2 = importlib.util.spec_from_file_location("robot3_point_to_joints_fc", _P2J)
_p2j = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_p2j)

# Moi lan exec: khoi tao lai (ap Q_DEG tu home STEP)
App._robot_arm = _mod.RobotArm()

App._robot_arm.apply(Q_DEG, animate_steps=_mod.ANIMATE_STEPS)

tip = App._robot_arm.tcp()
tcp_mm = [tip.x, tip.y, tip.z]
e, mae = _p2j.tcp_error_mm(TARGET_MM, tcp_mm)

print("")
print("Diem da nhap (mm): %.3f, %.3f, %.3f" % (
    TARGET_MM[0], TARGET_MM[1], TARGET_MM[2]))
print("TCP FreeCAD (mm):  %.3f, %.3f, %.3f" % (tcp_mm[0], tcp_mm[1], tcp_mm[2]))
print("Sai so (mm):       dx=%.3f  dy=%.3f  dz=%.3f" % (e[0], e[1], e[2]))
print("Sai so trung binh |dx,dy,dz|: %.3f mm" % mae)
