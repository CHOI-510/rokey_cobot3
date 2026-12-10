"""[이동형 협동 검증 - Ridgeback + UR10e + Robotiq 2F-140]
공식 URDF(Clearpath Ridgeback + UR10e + Robotiq 2F-140)를 자동 임포트하여
두 대의 이동형 협동로봇이 [Follower — 긴 물체(범퍼) — Leader] 가로 대형으로
약한 바닥 턱과 공구가 있는 정비소 바닥을 주행하며 폐쇄 사슬 추종하는지 검증

오픈소스 솔버:
  - 기본: Pinocchio (ridgeback_ur10e_2f140.urdf 직접 로드, 실시간 6-DoF 베이스 보상 FK/Jacobian CLIK)
    설치: isaac_python -m pip install pin
  - 자동 폴백: 순수 NumPy URDF CLIK 솔버 (Pinocchio 미설치 시에도 즉시 실행)

실행 예시:
  isaac_python isaacpjt/Ridgeback_UR10e/basic/JH_dual_leader_follower_ridgeback_ur10e_move.py
  isaac_python isaacpjt/Ridgeback_UR10e/basic/JH_dual_leader_follower_ridgeback_ur10e_move.py --base-comp off
  isaac_python isaacpjt/Ridgeback_UR10e/basic/JH_dual_leader_follower_ridgeback_ur10e_move.py --reimport
  isaac_python isaacpjt/Ridgeback_UR10e/basic/JH_dual_leader_follower_ridgeback_ur10e_move.py --grasp-mode fixed

조작키 (Isaac Sim 창 클릭 후 입력):
  ↑ / ↓ : 전체 대형 전진 / 후진
  ← / → : 물체 중심 기준 좌회전(CCW) / 우회전(CW)
  W / S : 파지한 물체 위 / 아래 (±Z)
  A / D : 파지한 물체 좌 / 우 (진행 방향 기준 좌우)
  SPACE : 초기 위치 및 파지 자세로 리셋
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# ============================================================
# 경로 및 로봇(Ridgeback + UR10e + 2F-140) 파라미터
# ============================================================
ROBOT_DIR = Path(__file__).resolve().parents[1] / "robot"
URDF_PATH = ROBOT_DIR / "ridgeback_ur10e_2f140.urdf"
ROBOT_USD = ROBOT_DIR / "ridgeback_ur10e_2f140.usd"

EE_FRAME_NAME = "gripper_center"
ARM_JOINT_NAMES = (
    "ur_shoulder_pan_joint",
    "ur_shoulder_lift_joint",
    "ur_elbow_joint",
    "ur_wrist_1_joint",
    "ur_wrist_2_joint",
    "ur_wrist_3_joint",
)
# Robotiq 2F-140 활성 관절 + Mimic 관절 (배수 포함)
GRIPPER_MIMIC_SPECS = (
    ("gripper_finger_joint", 1.0),
    ("gripper_right_outer_knuckle_joint", -1.0),
    ("gripper_left_inner_knuckle_joint", -1.0),
    ("gripper_right_inner_knuckle_joint", -1.0),
    ("gripper_left_inner_finger_joint", 1.0),
    ("gripper_right_inner_finger_joint", 1.0),
)

# Ridgeback 바퀴 바닥이 chassis_link 기준 z = -0.0259 m -> 스폰 높이 z = +0.026 m
BASE_SPAWN_Z = 0.026

# 가로 대형: 진행 방향(+X) 기준 오른쪽(-Y) = Leader, 왼쪽(+Y) = Follower
# Ridgeback 차폭 0.793 m -> 중심 간격 2.10 m (여유 간격 1.30 m)
HALF_SPAN_Y = 1.05
LEADER_INIT_XY = np.array([0.0, -HALF_SPAN_Y], dtype=float)
FOLLOWER_INIT_XY = np.array([0.0, +HALF_SPAN_Y], dtype=float)
BASE_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

# UR10e 대칭 파지 자세 (base_link가 z=0.026m일 때):
#   Leader EE  = [+0.1742, -0.5768, +0.8361], Z축 아래(-Z), 2F-140 개폐=X, 통로=Y
#   Follower EE= [+0.1742, +0.5768, +0.8361], 동일 자세 (회전 오차 0.0)
INIT_LEADER_ARM_RAD = np.radians([-90.0, -70.0, -100.0, -100.0, 90.0, 0.0])
INIT_FOLLOWER_ARM_RAD = np.radians([-90.0, -110.0, 100.0, -80.0, -90.0, 180.0])

GRIP_OPEN = 0.0
GRIP_CLOSE = 0.46  # 44 mm 두께 범퍼 빔을 2F-140 패드로 감싸는 각도 (rad)

# 긴 물체(자동차 범퍼 빔 모사): X=두께(44mm), Y=길이(1.40m), Z=높이(55mm)
BAR_SIZE = np.array([0.044, 1.40, 0.055], dtype=float)
SETTLE_TIME = 0.9  # 초기 파지 안정화 시간 (s)


# ============================================================
# SO(3) / SE(3) 수학 유틸리티 (쿼터니언 규칙: Isaac Sim [w, x, y, z])
# ============================================================
def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rpy_to_rot(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return (
        np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    )


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-12:
        return np.eye(3)
    a = axis / np.linalg.norm(axis)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=float)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rot_log(R: np.ndarray) -> np.ndarray:
    cos_theta = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )


def extract_yaw(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def tilt_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


def make_tf(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


def inv_tf(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4, dtype=float)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def get_prim_world_pose_mat(prim) -> tuple[np.ndarray, np.ndarray]:
    from pxr import UsdGeom

    M = UsdGeom.XformCache().GetLocalToWorldTransform(prim).RemoveScaleShear()
    p = M.ExtractTranslation()
    q = M.ExtractRotationQuat()
    im = q.GetImaginary()
    quat_wxyz = np.array([q.GetReal(), im[0], im[1], im[2]], dtype=float)
    return np.array([p[0], p[1], p[2]], dtype=float), quat_wxyz_to_rot(quat_wxyz)


# ============================================================
# 키네마틱스 솔버 (1순위: Pinocchio, 폴백: 순수 NumPy URDF CLIK)
# ============================================================
class PinocchioArmSolver:
    """오픈소스 Pinocchio 기반 실시간 6-DoF 베이스 보상 FK / Jacobian CLIK 솔버."""

    name = "Pinocchio (Ridgeback+UR10e+2F140 URDF CLIK)"

    def __init__(self, urdf_path: Path, base_pos: np.ndarray, base_rot: np.ndarray):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId(EE_FRAME_NAME)
        if self.ee_frame_id >= self.model.nframes:
            raise RuntimeError(f"URDF에서 프레임 '{EE_FRAME_NAME}'을 찾지 못했습니다.")

        self.arm_q_idx = []
        self.arm_v_idx = []
        for jname in ARM_JOINT_NAMES:
            jid = self.model.getJointId(jname)
            if jid >= self.model.njoints:
                raise RuntimeError(f"URDF에서 관절 '{jname}'을 찾지 못했습니다.")
            self.arm_q_idx.append(self.model.joints[jid].idx_q)
            self.arm_v_idx.append(self.model.joints[jid].idx_v)
        self.arm_q_idx = np.array(self.arm_q_idx, dtype=int)
        self.arm_v_idx = np.array(self.arm_v_idx, dtype=int)

        self.q_lower = self.model.lowerPositionLimit[self.arm_q_idx].copy()
        self.q_upper = self.model.upperPositionLimit[self.arm_q_idx].copy()
        self.base_pos = base_pos.copy()
        self.base_rot = base_rot.copy()

    def set_base_pose(self, base_pos: np.ndarray, base_rot: np.ndarray):
        self.base_pos = base_pos.copy()
        self.base_rot = base_rot.copy()

    def _to_full_q(self, q_arm: np.ndarray) -> np.ndarray:
        q = self.pin.neutral(self.model)
        q[self.arm_q_idx] = q_arm
        return q

    def fk_world(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self._to_full_q(q_arm)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.ee_frame_id]
        return self.base_rot @ oMf.translation + self.base_pos, self.base_rot @ oMf.rotation

    def ik_world(
        self,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        q_init: np.ndarray,
        max_iter: int = 20,
        damp: float = 1e-2,
    ) -> tuple[np.ndarray, bool]:
        p_des = self.base_rot.T @ (target_pos_w - self.base_pos)
        R_des = self.base_rot.T @ target_rot_w

        q_arm = q_init.astype(float).copy()
        converged = False
        for _ in range(max_iter):
            q = self._to_full_q(q_arm)
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            oMf = self.data.oMf[self.ee_frame_id]

            e_p = p_des - oMf.translation
            e_r = self.pin.log3(R_des @ oMf.rotation.T)
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
                converged = True
                break

            err = np.concatenate([e_p, e_r])
            J_full = self.pin.computeFrameJacobian(
                self.model,
                self.data,
                q,
                self.ee_frame_id,
                self.pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )
            J = J_full[:, self.arm_v_idx]
            dq = J.T @ np.linalg.solve(J @ J.T + (damp**2) * np.eye(6), err)

            step_norm = np.linalg.norm(dq)
            if step_norm > 0.18:
                dq *= 0.18 / step_norm
            q_arm = np.clip(q_arm + dq, self.q_lower, self.q_upper)

        if not converged:
            q = self._to_full_q(q_arm)
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            oMf = self.data.oMf[self.ee_frame_id]
            e_p = np.linalg.norm(p_des - oMf.translation)
            e_r = np.linalg.norm(self.pin.log3(R_des @ oMf.rotation.T))
            converged = (e_p < 3e-3) and (e_r < 3e-2)
        return q_arm, converged


class PureNumpyUrdfSolver:
    """Pinocchio 미설치 환경에서도 바로 실행되도록 URDF XML에서 직접 체인을 파싱하는 CLIK 폴백."""

    name = "Pure NumPy URDF CLIK (Pinocchio 미설치 폴백)"

    def __init__(self, urdf_path: Path, base_pos: np.ndarray, base_rot: np.ndarray):
        root = ET.parse(urdf_path).getroot()
        joints = {}
        for j in root.findall("joint"):
            orig = j.find("origin")
            xyz = np.array(
                [float(v) for v in orig.attrib.get("xyz", "0 0 0").split()]
                if orig is not None
                else [0.0, 0.0, 0.0]
            )
            rpy = (
                [float(v) for v in orig.attrib.get("rpy", "0 0 0").split()]
                if orig is not None
                else [0.0, 0.0, 0.0]
            )
            ax = j.find("axis")
            axis = np.array(
                [float(v) for v in ax.attrib["xyz"].split()] if ax is not None else [0.0, 0.0, 1.0]
            )
            lim = j.find("limit")
            lo = float(lim.attrib.get("lower", -6.283)) if lim is not None else -6.283
            hi = float(lim.attrib.get("upper", 6.283)) if lim is not None else 6.283
            joints[j.find("child").attrib["link"]] = (
                j.attrib["name"],
                j.attrib["type"],
                j.find("parent").attrib["link"],
                make_tf(xyz, rpy_to_rot(*rpy)),
                axis,
                lo,
                hi,
            )

        chain, cur = [], EE_FRAME_NAME
        while cur in joints:
            chain.append(joints[cur])
            cur = joints[cur][2]
        self.chain = list(reversed(chain))
        self.arm_idx = {name: i for i, name in enumerate(ARM_JOINT_NAMES)}
        self.q_lower = np.full(6, -2.0 * np.pi)
        self.q_upper = np.full(6, +2.0 * np.pi)
        for name, _, _, _, _, lo, hi in self.chain:
            if name in self.arm_idx:
                self.q_lower[self.arm_idx[name]] = lo
                self.q_upper[self.arm_idx[name]] = hi
        self.base_pos = base_pos.copy()
        self.base_rot = base_rot.copy()

    def set_base_pose(self, base_pos: np.ndarray, base_rot: np.ndarray):
        self.base_pos = base_pos.copy()
        self.base_rot = base_rot.copy()

    def _fk_and_jac_base(self, q_arm: np.ndarray):
        T = np.eye(4)
        j_origins = {}
        j_axes = {}
        for name, jtype, _, T_o, axis, _, _ in self.chain:
            T = T @ T_o
            if name in self.arm_idx:
                idx = self.arm_idx[name]
                j_origins[idx] = T[:3, 3].copy()
                j_axes[idx] = T[:3, :3] @ axis
                T = T @ make_tf(np.zeros(3), rot_axis_angle(axis, float(q_arm[idx])))
        p_ee = T[:3, 3]
        R_ee = T[:3, :3]
        J = np.zeros((6, 6), dtype=float)
        for idx in range(6):
            z = j_axes[idx]
            J[:3, idx] = np.cross(z, p_ee - j_origins[idx])
            J[3:, idx] = z
        return p_ee, R_ee, J

    def fk_world(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_b, R_b, _ = self._fk_and_jac_base(q_arm)
        return self.base_rot @ p_b + self.base_pos, self.base_rot @ R_b

    def ik_world(
        self,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        q_init: np.ndarray,
        max_iter: int = 20,
        damp: float = 1e-2,
    ) -> tuple[np.ndarray, bool]:
        p_des = self.base_rot.T @ (target_pos_w - self.base_pos)
        R_des = self.base_rot.T @ target_rot_w
        q_arm = q_init.astype(float).copy()
        converged = False
        for _ in range(max_iter):
            p_b, R_b, J = self._fk_and_jac_base(q_arm)
            e_p = p_des - p_b
            e_r = rot_log(R_des @ R_b.T)
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
                converged = True
                break
            err = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + (damp**2) * np.eye(6), err)
            sn = np.linalg.norm(dq)
            if sn > 0.18:
                dq *= 0.18 / sn
            q_arm = np.clip(q_arm + dq, self.q_lower, self.q_upper)
        if not converged:
            p_b, R_b, _ = self._fk_and_jac_base(q_arm)
            converged = (
                np.linalg.norm(p_des - p_b) < 3e-3 and np.linalg.norm(rot_log(R_des @ R_b.T)) < 3e-2
            )
        return q_arm, converged


def build_solver(solver_choice: str, base_pos: np.ndarray):
    base_rot = np.eye(3, dtype=float)
    if solver_choice in ("auto", "pinocchio"):
        try:
            return PinocchioArmSolver(URDF_PATH, base_pos, base_rot)
        except ImportError:
            if solver_choice == "pinocchio":
                raise RuntimeError("Pinocchio 미설치: isaac_python -m pip install pin")
            print("[INFO] Pinocchio 미설치 -> 순수 NumPy URDF CLIK 폴백으로 실행합니다.")
    return PureNumpyUrdfSolver(URDF_PATH, base_pos, base_rot)


# ============================================================
# Isaac Sim 5.1 자동 URDF -> USD 변환 및 로봇 물리 세팅
# ============================================================
def ensure_robot_usd(reimport: bool) -> Path:
    """ridgeback_ur10e_2f140.urdf를 Isaac Sim URDF Importer로 자동 변환해 USD 캐시 생성."""
    if ROBOT_USD.is_file() and not reimport:
        print(f"[INFO] 기존 변환 USD 사용: {ROBOT_USD}")
        return ROBOT_USD

    import omni.kit.app
    import omni.kit.commands
    import omni.usd

    print(f"[INFO] URDF -> USD 자동 변환 시작: {URDF_PATH} -> {ROBOT_USD}")
    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    for ext_name in ("isaacsim.asset.importer.urdf", "omni.importer.urdf"):
        if not ext_mgr.is_extension_enabled(ext_name):
            try:
                ext_mgr.set_extension_enabled_immediate(ext_name, True)
            except Exception:
                pass

    status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    if not status or import_config is None:
        raise RuntimeError("URDFCreateImportConfig 실행 실패: URDF Importer 확장을 확인하세요.")

    import_config.merge_fixed_joints = False
    import_config.convex_decomp = False
    import_config.import_inertia_tensor = True
    import_config.fix_base = False
    import_config.self_collision = False
    import_config.make_default_prim = True
    if hasattr(import_config, "create_physics_scene"):
        import_config.create_physics_scene = False
    if hasattr(import_config, "default_drive_strength"):
        import_config.default_drive_strength = 4000.0
    if hasattr(import_config, "default_position_drive_damping"):
        import_config.default_position_drive_damping = 400.0

    # Position drive 타입 설정 (Isaac Sim 5.x / 4.x 호환)
    for mod_name in ("isaacsim.asset.importer.urdf._urdf", "omni.importer.urdf._urdf"):
        try:
            _urdf = __import__(mod_name, fromlist=["UrdfJointTargetType"])
            import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
            break
        except Exception:
            continue

    ok, _ = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(URDF_PATH),
        import_config=import_config,
        dest_path=str(ROBOT_USD),
    )
    if not ok or not ROBOT_USD.is_file():
        raise RuntimeError(f"URDF -> USD 변환 실패: {ROBOT_USD}")

    print(f"[INFO] URDF -> USD 변환 완료: {ROBOT_USD}")
    # 변환 과정에서 열린 임시 스테이지를 깨끗하게 초기화
    omni.usd.get_context().new_stage()
    return ROBOT_USD


def create_wheel_physics_material(stage, mat_path: str):
    """Ridgeback 메카넘 바퀴가 측면·회전 이동 시 걸리지 않고 턱을 부드럽게 넘도록 저마찰 재질 생성."""
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(0.06)
    pmat.CreateDynamicFrictionAttr(0.05)
    pmat.CreateRestitutionAttr(0.0)
    return mat


def spawn_ridgeback_ur10e_robot(
    stage,
    rig_path: str,
    robot_usd: Path,
    init_xy: np.ndarray,
    is_leader: bool,
    wheel_mat,
):
    """변환된 Ridgeback+UR10e+2F-140 USD를 배치하고 루트·관절 드라이브·Leader 표식 구성."""
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    rig_xf = UsdGeom.Xform.Define(stage, rig_path)
    rig_xf.AddTranslateOp().Set(Gf.Vec3d(float(init_xy[0]), float(init_xy[1]), BASE_SPAWN_Z))

    robot_path = f"{rig_path}/ridgeback_ur10e_2f140"
    add_reference_to_stage(usd_path=str(robot_usd), prim_path=robot_path)
    robot_prim = stage.GetPrimAtPath(robot_path)
    UsdGeom.Xformable(robot_prim).SetResetXformStack(False)

    chassis_prim = None
    for prim in Usd.PrimRange(robot_prim):
        name = prim.GetName()
        # 기존 ArticulationRootAPI는 모두 제거하고 chassis_link에만 직접 적용 (그리퍼 루트 오인 방지!)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)

        if name == "chassis_link" and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            chassis_prim = prim

        # 바퀴 콜라이더에 저마찰 물리 재질 바인딩 (메카넘 전방향 이동 + 턱 통과 안정화)
        if "wheel_link" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                wheel_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
            )

        # 좌/우 사이드 커버 색상으로 Leader(파랑) / Follower(초록) 구분
        if "side_cover_link" in str(prim.GetPath()) and prim.IsA(UsdGeom.Gprim):
            color = Gf.Vec3f(0.10, 0.48, 0.95) if is_leader else Gf.Vec3f(0.18, 0.72, 0.36)
            UsdGeom.Gprim(prim).CreateDisplayColorAttr(Vt.Vec3fArray([color]))

        # 관절별 드라이브 튜닝 (바퀴=자유구름, rocker=서스펜션, UR10e=고강성, 2F-140=그리퍼)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drv = UsdPhysics.DriveAPI.Get(prim, "angular")
            if not drv:
                drv = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drv.CreateTypeAttr("force")
            if name.endswith("_wheel"):
                drv.CreateStiffnessAttr(0.0)
                drv.CreateDampingAttr(1.5)
            elif name == "front_rocker":
                drv.CreateStiffnessAttr(500.0)
                drv.CreateDampingAttr(50.0)
                drv.CreateTargetPositionAttr(0.0)
            elif name in ARM_JOINT_NAMES:
                drv.CreateStiffnessAttr(25000.0)
                drv.CreateDampingAttr(2500.0)
                drv.CreateMaxForceAttr(1500.0)
            elif name.startswith("gripper_"):
                drv.CreateStiffnessAttr(600.0)
                drv.CreateDampingAttr(60.0)
                drv.CreateMaxForceAttr(150.0)

    if chassis_prim is None:
        raise RuntimeError(f"{robot_path} 아래에서 chassis_link RigidBody를 찾지 못했습니다.")

    # ★ chassis_link에 직접 ArticulationRootAPI 적용 -> 165kg Ridgeback 차체가 확실한 Floating Root!
    UsdPhysics.ArticulationRootAPI.Apply(chassis_prim)
    physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(chassis_prim)
    physx_rb.CreateLinearDampingAttr(0.4)
    physx_rb.CreateAngularDampingAttr(2.5)

    # 진행 방향(+X) 노란 화살표 표시 (chassis_link 상판 앞쪽, 비충돌)
    cpath = str(chassis_prim.GetPath())
    fwd = UsdGeom.Cone.Define(stage, f"{cpath}/ForwardArrow")
    fwd.CreateAxisAttr("X")
    fwd.CreateRadiusAttr(0.045)
    fwd.CreateHeightAttr(0.11)
    fwd.AddTranslateOp().Set(Gf.Vec3d(0.44, 0.0, 0.29))
    fwd.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.90, 0.08)]))

    # ★ Leader 로봇 별도 시각 표기 (높은 시안 비콘 깃대 + 발광 큐브 + 노란 진행방향 플래그)
    if is_leader:
        mast = UsdGeom.Cylinder.Define(stage, f"{cpath}/LeaderMast")
        mast.CreateRadiusAttr(0.016)
        mast.CreateHeightAttr(0.85)
        mast.AddTranslateOp().Set(Gf.Vec3d(-0.36, -0.32, 0.68))
        mast.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.88, 1.0)]))

        beacon = UsdGeom.Cube.Define(stage, f"{cpath}/LeaderBeacon")
        beacon.CreateSizeAttr(1.0)
        beacon.AddTranslateOp().Set(Gf.Vec3d(-0.36, -0.32, 1.15))
        beacon.AddScaleOp().Set(Gf.Vec3f(0.15, 0.15, 0.12))
        beacon.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.92, 1.0)]))

        flag = UsdGeom.Cube.Define(stage, f"{cpath}/LeaderFlag")
        flag.CreateSizeAttr(1.0)
        flag.AddTranslateOp().Set(Gf.Vec3d(-0.25, -0.32, 1.15))
        flag.AddScaleOp().Set(Gf.Vec3f(0.16, 0.03, 0.09))
        flag.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.85, 0.05)]))

    return robot_path, chassis_prim


def create_workshop_floor_obstacles(stage):
    """정비소 바닥 환경: Ridgeback(간격 2.10m, 차폭 0.79m) 경로에 맞춘 약한 턱과 바닥 공구 배치."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    obs_root = "/World/WorkshopFloor"
    UsdGeom.Xform.Define(stage, obs_root)

    def add_strip(name, pos, size, yaw_deg, color):
        p = UsdGeom.Cube.Define(stage, f"{obs_root}/{name}")
        p.CreateSizeAttr(1.0)
        p.AddTranslateOp().Set(Gf.Vec3d(pos[0], pos[1], size[2] * 0.5))
        if abs(yaw_deg) > 1e-3:
            p.AddRotateZOp().Set(float(yaw_deg))
        p.AddScaleOp().Set(Gf.Vec3f(*size))
        p.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        UsdPhysics.CollisionAPI.Apply(p.GetPrim())

    def add_floor_tool(name, pos, radius, length, yaw_deg, color):
        c = UsdGeom.Capsule.Define(stage, f"{obs_root}/{name}")
        c.CreateAxisAttr("Y")
        c.CreateRadiusAttr(float(radius))
        c.CreateHeightAttr(float(length))
        c.AddTranslateOp().Set(Gf.Vec3d(pos[0], pos[1], float(radius)))
        if abs(yaw_deg) > 1e-3:
            c.AddRotateZOp().Set(float(yaw_deg))
        c.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())

    # 1) 출발 직후 Follower 바깥쪽 바퀴 아래 공구 (높이 1.6 cm)
    add_floor_tool("Tool_1_Follower", (0.85, +1.28, 0.0), 0.008, 0.28, 15.0, (0.88, 0.18, 0.18))

    # 2) Leader 트랙 전용 노란 케이블 램프 턱 (높이 1.6 cm) -> Leader만 기울어짐
    add_strip("Threshold_LeaderOnly", (1.45, -1.05, 0.0), (0.24, 1.10, 0.016), 0.0, (0.95, 0.78, 0.10))

    # 3) Leader 안쪽 바퀴 경로에 떨어진 스패너/파이프 공구 (높이 1.8 cm)
    add_floor_tool("Tool_2_Leader", (2.05, -0.82, 0.0), 0.009, 0.30, -20.0, (0.78, 0.80, 0.85))

    # 4) Follower 트랙 전용 노란 케이블 램프 턱 (높이 1.8 cm) -> Follower만 기울어짐
    add_strip("Threshold_FollowerOnly", (2.55, +1.05, 0.0), (0.26, 1.10, 0.018), 0.0, (0.95, 0.78, 0.10))

    # 5) 양쪽 Ridgeback을 사선으로 통과하는 정비소 배수/확장 턱 (높이 2.0 cm, 사선 16도)
    add_strip("Threshold_Diagonal", (3.60, 0.0, 0.0), (0.26, 3.40, 0.020), 16.0, (0.45, 0.48, 0.52))

    # 6) Follower 경로 추가 바닥 공구 (높이 1.8 cm)
    add_floor_tool("Tool_3_Follower", (4.30, +0.92, 0.0), 0.009, 0.28, 35.0, (0.90, 0.30, 0.12))

    # 7) 후진 테스트용 바닥 턱 (높이 1.6 cm)
    add_strip("Threshold_Reverse", (-1.15, -0.75, 0.0), (0.24, 1.50, 0.016), -10.0, (0.95, 0.78, 0.10))


def create_long_bar(stage, prim_path: str, pos: np.ndarray, size: np.ndarray, mass: float):
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    bar_xform = UsdGeom.Xform.Define(stage, prim_path)
    bar_prim = bar_xform.GetPrim()
    bar_xform.AddTranslateOp().Set(Gf.Vec3d(*pos.tolist()))
    bar_xform.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    rb_api = UsdPhysics.RigidBodyAPI.Apply(bar_prim)
    rb_api.CreateRigidBodyEnabledAttr(True)
    rb_api.CreateKinematicEnabledAttr(True)

    mass_api = UsdPhysics.MassAPI.Apply(bar_prim)
    mass_api.CreateMassAttr(float(mass))

    cube = UsdGeom.Cube.Define(stage, f"{prim_path}/Geometry")
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(*size.tolist()))
    cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.95, 0.42, 0.12)]))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return bar_prim


def find_ee_rigid_body_prim(stage, robot_root_path: str):
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(robot_root_path)
    candidates = {}
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            candidates[prim.GetName()] = prim
    for preferred in (
        "gripper_robotiq_140_base_link",
        "ur_wrist_3_link",
        "gripper_ur_to_robotiq_link",
    ):
        if preferred in candidates:
            return candidates[preferred]
    raise RuntimeError(f"{robot_root_path} 끝단 RigidBody 탐색 실패: {list(candidates)}")


def attach_grasp_joint(
    stage,
    joint_path: str,
    ee_prim,
    bar_prim,
    grasp_world_pos: np.ndarray,
    mode: str,
    is_follower: bool,
):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    existing = stage.GetPrimAtPath(joint_path)
    if existing.IsValid():
        stage.RemovePrim(joint_path)

    xcache = UsdGeom.XformCache()
    M0 = xcache.GetLocalToWorldTransform(ee_prim).RemoveScaleShear()
    M1 = xcache.GetLocalToWorldTransform(bar_prim).RemoveScaleShear()

    M_anchor = Gf.Matrix4d(M1)
    M_anchor.SetTranslateOnly(Gf.Vec3d(*grasp_world_pos.tolist()))

    rel0 = M_anchor * M0.GetInverse()
    rel1 = M_anchor * M1.GetInverse()
    p0, q0 = rel0.ExtractTranslation(), rel0.ExtractRotationQuat()
    p1, q1 = rel1.ExtractTranslation(), rel1.ExtractRotationQuat()

    joint = (
        UsdPhysics.FixedJoint.Define(stage, joint_path)
        if mode == "fixed"
        else UsdPhysics.Joint.Define(stage, joint_path)
    )
    joint.CreateBody0Rel().SetTargets([Sdf.Path(ee_prim.GetPath())])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(bar_prim.GetPath())])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(q0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(float(p1[0]), float(p1[1]), float(p1[2])))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(q1))
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateBreakForceAttr(1000.0)
    joint.CreateBreakTorqueAttr(180.0)

    if mode == "d6":
        stiff_xy = 18000.0 if is_follower else 65000.0
        damp_xy = 900.0 if is_follower else 3000.0
        stiff_z = 65000.0  # 중력 방향(Z) 고강성으로 처짐 방지
        damp_z = 3000.0
        rot_k = 2200.0 if is_follower else 8000.0
        rot_d = 220.0 if is_follower else 400.0

        jprim = joint.GetPrim()
        for axis, k, d in (
            ("transX", stiff_xy, damp_xy),
            ("transY", stiff_xy, damp_xy),
            ("transZ", stiff_z, damp_z),
            ("rotX", rot_k, rot_d),
            ("rotY", rot_k, rot_d),
            ("rotZ", rot_k, rot_d),
        ):
            drv = UsdPhysics.DriveAPI.Apply(jprim, axis)
            drv.CreateTypeAttr("force")
            drv.CreateStiffnessAttr(k)
            drv.CreateDampingAttr(d)
            drv.CreateTargetPositionAttr(0.0)
    return joint


# ============================================================
# 메인 실행
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Ridgeback + UR10e + Robotiq 2F-140 2대 가로 대형 협동 주행 검증"
    )
    parser.add_argument(
        "--solver",
        choices=("auto", "pinocchio", "numpy"),
        default="auto",
        help="IK/FK 솔버 선택 (기본: auto -> Pinocchio 우선)",
    )
    parser.add_argument(
        "--grasp-mode",
        choices=("d6", "fixed", "friction"),
        default="d6",
        help="파지 방식: d6(권장), fixed, friction",
    )
    parser.add_argument(
        "--follower-mode",
        choices=("admittance", "rigid"),
        default="admittance",
        help="Follower 팔 추종 모드: admittance(수평 유연+Z 고강성) / rigid",
    )
    parser.add_argument(
        "--base-comp",
        choices=("on", "off"),
        default="on",
        help="바닥 턱/공구로 베이스가 기울 때 팔로 수평 보상할지 여부",
    )
    parser.add_argument("--bar-mass", type=float, default=2.5, help="긴 물체(범퍼) 질량 (kg)")
    parser.add_argument(
        "--reimport",
        action="store_true",
        help="기존 USD 캐시를 무시하고 URDF에서 USD를 새로 변환",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": False})
    try:
        run(simulation_app, args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        return 1
    finally:
        simulation_app.close()
    return 0


def run(simulation_app, args):
    import carb.input
    import omni.appwindow
    import omni.kit.commands
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import UsdPhysics

    # 0. URDF -> USD 자동 변환 (최초 1회만 실행 후 캐시 재사용)
    robot_usd = ensure_robot_usd(args.reimport)

    # 1. 씬 생성
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
    set_camera_view(eye=[-3.1, -2.7, 2.35], target=[1.0, 0.0, 0.65])

    stage = omni.usd.get_context().get_stage()
    wheel_mat = create_wheel_physics_material(stage, "/World/Materials/WheelMat")
    create_workshop_floor_obstacles(stage)

    init_L_base_pos = np.array([LEADER_INIT_XY[0], LEADER_INIT_XY[1], BASE_SPAWN_Z], dtype=float)
    init_F_base_pos = np.array([FOLLOWER_INIT_XY[0], FOLLOWER_INIT_XY[1], BASE_SPAWN_Z], dtype=float)
    leader_solver = build_solver(args.solver, init_L_base_pos)
    follower_solver = build_solver(args.solver, init_F_base_pos)

    print(
        f"\n========= Ridgeback + UR10e + 2F-140 협동 설정 =========\n"
        f"  URDF           : {URDF_PATH.name}\n"
        f"  솔버           : {leader_solver.name}\n"
        f"  파지 방식      : {args.grasp_mode}\n"
        f"  Follower 모드  : {args.follower_mode} (Z축 침몰 방지)\n"
        f"  베이스 기울기보상: {args.base_comp}\n"
        f"  범퍼 질량/길이 : {args.bar_mass:.2f} kg / {BAR_SIZE[1]:.2f} m\n"
        f"  구분 표기      : 파란 사이드커버 + 시안 비콘 깃대 = LEADER\n"
        f"                   초록 사이드커버                  = FOLLOWER\n"
        f"=======================================================\n"
    )

    init_L_ee_pos, init_L_ee_rot = leader_solver.fk_world(INIT_LEADER_ARM_RAD)
    init_F_ee_pos, _ = follower_solver.fk_world(INIT_FOLLOWER_ARM_RAD)
    init_bar_pos = 0.5 * (init_L_ee_pos + init_F_ee_pos)
    nominal_bar_z = float(init_bar_pos[2])
    leader_ee_local_xy0 = init_L_ee_pos[:2] - LEADER_INIT_XY

    # 두 대의 Ridgeback + UR10e + 2F-140 배치
    l_robot_path, l_chassis_prim = spawn_ridgeback_ur10e_robot(
        stage, "/World/LeaderRig", robot_usd, LEADER_INIT_XY, is_leader=True, wheel_mat=wheel_mat
    )
    f_robot_path, f_chassis_prim = spawn_ridgeback_ur10e_robot(
        stage, "/World/FollowerRig", robot_usd, FOLLOWER_INIT_XY, is_leader=False, wheel_mat=wheel_mat
    )

    leader = world.scene.add(
        SingleArticulation(prim_path=str(l_chassis_prim.GetPath()), name="leader_ridgeback")
    )
    follower = world.scene.add(
        SingleArticulation(prim_path=str(f_chassis_prim.GetPath()), name="follower_ridgeback")
    )

    bar_prim = create_long_bar(stage, "/World/LongBar", init_bar_pos, BAR_SIZE, args.bar_mass)
    bar_xf = world.scene.add(SingleXFormPrim(prim_path="/World/LongBar", name="long_bar"))

    world.reset()

    init_leader_root_pos, init_leader_root_quat = leader.get_world_pose()
    init_follower_root_pos, init_follower_root_quat = follower.get_world_pose()
    print(
        f"[INFO] 섀시 루트 확인: Leader={np.round(init_leader_root_pos, 3)}, "
        f"Follower={np.round(init_follower_root_pos, 3)}"
    )

    # 관절 인덱스 매핑 (UR10e 6축 + Robotiq 2F-140 6개 핑거/미믹 관절)
    l_arm = [leader.get_dof_index(name) for name in ARM_JOINT_NAMES]
    f_arm = [follower.get_dof_index(name) for name in ARM_JOINT_NAMES]

    l_grip_indices, l_grip_mults = [], []
    f_grip_indices, f_grip_mults = [], []
    for gname, mult in GRIPPER_MIMIC_SPECS:
        li = leader.get_dof_index(gname)
        fi = follower.get_dof_index(gname)
        if li is not None and li >= 0:
            l_grip_indices.append(li)
            l_grip_mults.append(mult)
        if fi is not None and fi >= 0:
            f_grip_indices.append(fi)
            f_grip_mults.append(mult)

    l_ctrl = np.array([*l_arm, *l_grip_indices], dtype=int)
    f_ctrl = np.array([*f_arm, *f_grip_indices], dtype=int)
    l_grip_mults_arr = np.array(l_grip_mults, dtype=float)
    f_grip_mults_arr = np.array(f_grip_mults, dtype=float)

    leader_ee_prim = find_ee_rigid_body_prim(stage, l_robot_path)
    follower_ee_prim = find_ee_rigid_body_prim(stage, f_robot_path)
    print(f"[INFO] 끝단 강체 탐색: Leader={leader_ee_prim.GetPath()}, Follower={follower_ee_prim.GetPath()}")

    def make_cmd(q_arm: np.ndarray, grip_rad: float, mults: np.ndarray) -> np.ndarray:
        return np.concatenate([q_arm, grip_rad * mults])

    def set_initial_state():
        for jp in ("/World/GraspJoint_Leader", "/World/GraspJoint_Follower"):
            p = stage.GetPrimAtPath(jp)
            if p.IsValid():
                stage.RemovePrim(jp)

        leader.set_world_pose(position=init_leader_root_pos, orientation=init_leader_root_quat)
        leader.set_linear_velocity(np.zeros(3))
        leader.set_angular_velocity(np.zeros(3))

        follower.set_world_pose(position=init_follower_root_pos, orientation=init_follower_root_quat)
        follower.set_linear_velocity(np.zeros(3))
        follower.set_angular_velocity(np.zeros(3))

        q_l0 = np.zeros(leader.num_dof)
        q_l0[l_arm] = INIT_LEADER_ARM_RAD
        leader.set_joints_default_state(positions=q_l0)
        leader.set_joint_positions(q_l0)

        q_f0 = np.zeros(follower.num_dof)
        q_f0[f_arm] = INIT_FOLLOWER_ARM_RAD
        follower.set_joints_default_state(positions=q_f0)
        follower.set_joint_positions(q_f0)

        UsdPhysics.RigidBodyAPI(bar_prim).GetKinematicEnabledAttr().Set(True)
        bar_xf.set_world_pose(position=init_bar_pos, orientation=BASE_QUAT_WXYZ)

    set_initial_state()

    window = omni.appwindow.get_default_app_window()
    keyboard = window.get_keyboard()
    input_if = carb.input.acquire_input_interface()
    K = carb.input.KeyboardInput

    def pressed(key) -> int:
        return int(input_if.get_keyboard_value(keyboard, key) > 0.0)

    print(
        "[조작키 안내 — Isaac Sim 창 클릭 후 입력]\n"
        "  ↑ / ↓ : 전체 대형 전진 / 후진\n"
        "  ← / → : 물체 중심 기준 좌/우 회전\n"
        "  W / S : 파지한 물체 위 / 아래 (±Z)\n"
        "  A / D : 파지한 물체 좌 / 우 (진행 방향 기준 좌우)\n"
        "  SPACE : 초기 위치·자세 리셋\n"
    )

    # ============================================================
    # 제어 상태 변수
    # ============================================================
    phase = "SETTLE"
    phase_start_time = world.current_time
    reset_needed = False

    form_center_xy = np.array([0.0, 0.0], dtype=float)
    form_yaw = 0.0
    obj_z_offset = 0.0
    obj_y_offset = 0.0

    T_L_to_F = np.eye(4)
    T_bar_to_F = np.eye(4)
    L0_dist = float(np.linalg.norm(init_F_ee_pos - init_L_ee_pos))
    admittance_offset = np.zeros(3)

    drive_speed = 0.50  # m/s
    turn_speed = 0.35   # rad/s (물체 중심 기준 회전)
    obj_z_speed = 0.25  # m/s (W/S)
    obj_y_speed = 0.22  # m/s (A/D)

    last_wall_t = time.monotonic()
    prev_space = 0
    step_count = 0

    def drive_base_planar(articulation, chassis_prim, target_xy: np.ndarray, target_yaw: float):
        """평면(X, Y, Yaw)만 부드럽게 PD 속도 제어하고, Z/Roll/Pitch는 PhysX 바닥 접촉에 완전 자유 위임."""
        c_pos, c_rot = get_prim_world_pose_mat(chassis_prim)
        c_yaw = extract_yaw(c_rot)

        err_xy = target_xy - c_pos[:2]
        err_yaw = wrap_angle(target_yaw - c_yaw)

        v_cmd_xy = np.clip(3.2 * err_xy, -0.95, 0.95)
        w_cmd_z = float(np.clip(2.8 * err_yaw, -0.85, 0.85))

        v_cur = articulation.get_linear_velocity()
        w_cur = articulation.get_angular_velocity()

        v_new = np.array(
            [
                0.55 * v_cur[0] + 0.45 * v_cmd_xy[0],
                0.55 * v_cur[1] + 0.45 * v_cmd_xy[1],
                v_cur[2],
            ],
            dtype=float,
        )
        w_new = np.array(
            [w_cur[0], w_cur[1], 0.55 * w_cur[2] + 0.45 * w_cmd_z],
            dtype=float,
        )
        articulation.set_linear_velocity(v_new)
        articulation.set_angular_velocity(w_new)
        return c_pos, c_rot, c_yaw

    while simulation_app.is_running():
        world.step(render=True)
        now = time.monotonic()
        dt = min(now - last_wall_t, 0.05)
        last_wall_t = now

        if world.is_stopped():
            reset_needed = True
            continue
        if not world.is_playing():
            continue

        if reset_needed:
            world.reset()
            set_initial_state()
            phase = "SETTLE"
            phase_start_time = world.current_time
            form_center_xy[:] = 0.0
            form_yaw = 0.0
            obj_z_offset = 0.0
            obj_y_offset = 0.0
            admittance_offset[:] = 0.0
            reset_needed = False
            print("[INFO] 시뮬레이션 리셋 -> 재파지 시작")
            continue

        space_now = pressed(K.SPACE) if window.is_focused() else 0
        if space_now and not prev_space:
            set_initial_state()
            phase = "SETTLE"
            phase_start_time = world.current_time
            form_center_xy[:] = 0.0
            form_yaw = 0.0
            obj_z_offset = 0.0
            obj_y_offset = 0.0
            admittance_offset[:] = 0.0
            print("[INFO] SPACE 리셋 -> 초기 위치·자세 복귀")
        prev_space = space_now

        l_base_pos, l_base_rot = get_prim_world_pose_mat(l_chassis_prim)
        f_base_pos, f_base_rot = get_prim_world_pose_mat(f_chassis_prim)

        # --------------------------------------------------------
        # 단계 1: 초기 양쪽 2F-140 파지 및 폐쇄 사슬 고정
        # --------------------------------------------------------
        if phase == "SETTLE":
            drive_base_planar(leader, l_chassis_prim, LEADER_INIT_XY, 0.0)
            drive_base_planar(follower, f_chassis_prim, FOLLOWER_INIT_XY, 0.0)

            elapsed = world.current_time - phase_start_time
            prog = float(np.clip(elapsed / SETTLE_TIME, 0.0, 1.0))
            grip_cmd = GRIP_OPEN + prog * (GRIP_CLOSE - GRIP_OPEN)

            leader.apply_action(
                ArticulationAction(
                    joint_positions=make_cmd(INIT_LEADER_ARM_RAD, grip_cmd, l_grip_mults_arr),
                    joint_indices=l_ctrl,
                )
            )
            follower.apply_action(
                ArticulationAction(
                    joint_positions=make_cmd(INIT_FOLLOWER_ARM_RAD, grip_cmd, f_grip_mults_arr),
                    joint_indices=f_ctrl,
                )
            )
            bar_xf.set_world_pose(position=init_bar_pos, orientation=BASE_QUAT_WXYZ)

            if elapsed >= SETTLE_TIME:
                leader_solver.set_base_pose(l_base_pos, l_base_rot)
                follower_solver.set_base_pose(f_base_pos, f_base_rot)

                q_L0 = leader.get_joint_positions()[l_arm]
                q_F0 = follower.get_joint_positions()[f_arm]
                p_L0, R_L0 = leader_solver.fk_world(q_L0)
                p_F0, R_F0 = follower_solver.fk_world(q_F0)
                b_pos0, b_quat0 = bar_xf.get_world_pose()

                T_L0 = make_tf(p_L0, R_L0)
                T_F0 = make_tf(p_F0, R_F0)
                T_B0 = make_tf(b_pos0, quat_wxyz_to_rot(b_quat0))

                T_L_to_F = inv_tf(T_L0) @ T_F0
                T_bar_to_F = inv_tf(T_B0) @ T_F0
                L0_dist = float(np.linalg.norm(p_F0 - p_L0))
                nominal_bar_z = float(p_L0[2])

                if args.grasp_mode in ("d6", "fixed"):
                    attach_grasp_joint(
                        stage,
                        "/World/GraspJoint_Leader",
                        leader_ee_prim,
                        bar_prim,
                        p_L0,
                        args.grasp_mode,
                        is_follower=False,
                    )
                    attach_grasp_joint(
                        stage,
                        "/World/GraspJoint_Follower",
                        follower_ee_prim,
                        bar_prim,
                        p_F0,
                        args.grasp_mode,
                        is_follower=True,
                    )

                UsdPhysics.RigidBodyAPI(bar_prim).GetKinematicEnabledAttr().Set(False)
                phase = "TELEOP"
                print(
                    f"[READY] Ridgeback+UR10e+2F-140 양쪽 파지 완료 (간격 {L0_dist:.3f} m). "
                    "↑↓ 전진/후진, ←→ 물체중심 회전, W/S 위아래, A/D 좌우로 조작하세요!"
                )
            continue

        # --------------------------------------------------------
        # 단계 2: 이동형 대형 주행 + 울퉁불퉁 바닥 보상 + 폐쇄 사슬 추종
        # --------------------------------------------------------
        t_solve_start = time.perf_counter()

        fwd_in = turn_in = obj_z_in = obj_y_in = 0
        if window.is_focused():
            fwd_in = pressed(K.UP) - pressed(K.DOWN)
            turn_in = pressed(K.LEFT) - pressed(K.RIGHT)
            obj_z_in = pressed(K.W) - pressed(K.S)
            obj_y_in = pressed(K.A) - pressed(K.D)

        form_yaw = wrap_angle(form_yaw + turn_in * turn_speed * dt)
        fwd_vec = np.array([np.cos(form_yaw), np.sin(form_yaw)], dtype=float)
        form_center_xy = form_center_xy + (fwd_in * drive_speed * dt) * fwd_vec

        obj_z_offset = float(np.clip(obj_z_offset + obj_z_in * obj_z_speed * dt, -0.28, 0.28))
        obj_y_offset = float(np.clip(obj_y_offset + obj_y_in * obj_y_speed * dt, -0.22, 0.22))

        R_form = rot_z(form_yaw)[:2, :2]
        leader_target_xy = form_center_xy + R_form @ np.array([0.0, -HALF_SPAN_Y])
        l_ch_pos, l_ch_rot, l_ch_yaw = drive_base_planar(
            leader, l_chassis_prim, leader_target_xy, form_yaw
        )

        # Follower 베이스는 Leader 실측 위치·방향 기준으로 왼쪽(+2.10m) 대형 추종
        R_L_planar = rot_z(l_ch_yaw)[:2, :2]
        follower_target_xy = l_ch_pos[:2] + R_L_planar @ np.array([0.0, +2.0 * HALF_SPAN_Y])
        f_ch_pos, f_ch_rot, f_ch_yaw = drive_base_planar(
            follower, f_chassis_prim, follower_target_xy, l_ch_yaw
        )

        # 실시간 6-DoF 베이스 기울기/바운스 보상 (ON vs OFF 비교 가능)
        if args.base_comp == "on":
            leader_solver.set_base_pose(l_base_pos, l_base_rot)
            follower_solver.set_base_pose(f_base_pos, f_base_rot)
        else:
            leader_solver.set_base_pose(
                np.array([l_base_pos[0], l_base_pos[1], BASE_SPAWN_Z]), rot_z(l_ch_yaw)
            )
            follower_solver.set_base_pose(
                np.array([f_base_pos[0], f_base_pos[1], BASE_SPAWN_Z]), rot_z(f_ch_yaw)
            )

        q_L_meas = leader.get_joint_positions()[l_arm]
        q_F_meas = follower.get_joint_positions()[f_arm]

        # Leader 팔 목표: 월드 수평 유지 + W/S(위아래), A/D(좌우)
        l_ee_des_xy = l_ch_pos[:2] + R_L_planar @ (
            leader_ee_local_xy0 + np.array([0.0, obj_y_offset])
        )
        p_L_des = np.array([l_ee_des_xy[0], l_ee_des_xy[1], nominal_bar_z + obj_z_offset])
        R_L_des = rot_z(l_ch_yaw) @ init_L_ee_rot

        q_L_cmd, ok_L = leader_solver.ik_world(p_L_des, R_L_des, q_L_meas)
        if not ok_L or np.max(np.abs(q_L_cmd - q_L_meas)) > 0.45:
            q_L_cmd = q_L_meas

        # Follower 팔 목표: Leader 실제 EE 포즈(FK) x T_{L->F} 폐쇄 사슬 추종
        p_L_meas, R_L_meas = leader_solver.fk_world(q_L_meas)
        T_F_kin = make_tf(p_L_meas, R_L_meas) @ T_L_to_F
        p_F_des = T_F_kin[:3, 3].copy()
        R_F_des = T_F_kin[:3, :3].copy()

        bar_pos, bar_quat = bar_xf.get_world_pose()
        R_bar_meas = quat_wxyz_to_rot(bar_quat)
        T_F_from_bar = make_tf(bar_pos, R_bar_meas) @ T_bar_to_F

        # 비등방성(Anisotropic) Admittance: Z축 침몰 차단 + 수평면 내력만 소폭 흡수
        if args.follower_mode == "admittance":
            pos_err = T_F_from_bar[:3, 3] - p_F_des
            pos_err[2] = 0.0
            admittance_offset = 0.78 * admittance_offset + 0.12 * np.clip(
                0.30 * pos_err, -0.015, 0.015
            )
            admittance_offset[2] = 0.0
            p_F_des = p_F_des + admittance_offset

        q_F_cmd, ok_F = follower_solver.ik_world(p_F_des, R_F_des, q_F_meas)
        if not ok_F or np.max(np.abs(q_F_cmd - q_F_meas)) > 0.45:
            q_F_cmd = q_F_meas

        solve_ms = (time.perf_counter() - t_solve_start) * 1000.0

        leader.apply_action(
            ArticulationAction(
                joint_positions=make_cmd(q_L_cmd, GRIP_CLOSE, l_grip_mults_arr),
                joint_indices=l_ctrl,
            )
        )
        follower.apply_action(
            ArticulationAction(
                joint_positions=make_cmd(q_F_cmd, GRIP_CLOSE, f_grip_mults_arr),
                joint_indices=f_ctrl,
            )
        )

        step_count += 1
        if step_count % 30 == 0:
            l_tilt = tilt_angle_deg(l_ch_rot)
            f_tilt = tilt_angle_deg(f_ch_rot)
            bar_tilt = tilt_angle_deg(R_bar_meas)
            p_F_fk, _ = follower_solver.fk_world(q_F_meas)
            chain_err_mm = (np.linalg.norm(p_F_fk - p_L_meas) - L0_dist) * 1000.0
            bar_slip_mm = np.linalg.norm(T_F_from_bar[:3, 3] - p_F_fk) * 1000.0

            print(
                f"t={world.current_time:5.2f}s | "
                f"베이스기울기 L={l_tilt:4.2f}° F={f_tilt:4.2f}° -> 물체기울기={bar_tilt:4.2f}° | "
                f"물체Z={bar_pos[2]:5.3f}m | 간격오차={chain_err_mm:+5.2f}mm | "
                f"이탈={bar_slip_mm:4.2f}mm | IK={solve_ms:4.2f}ms"
            )


if __name__ == "__main__":
    raise SystemExit(main())
