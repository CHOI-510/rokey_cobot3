"""[이동형 협동 검증] 두 대의 이동형 M0609 + RG2 로봇이
[로봇 — 긴 물체 — 로봇] 가로 대형으로 나란히 서서 긴 물체(범퍼 빔)를 파지한 채,
약한 턱과 공구가 놓인 정비소 바닥을 주행할 때 Leader-Follower가 안정적으로 추종하는지 검증

오픈소스 솔버:
  - 기본: Pinocchio (URDF 기반 실시간 6-DoF 베이스 보상 FK / Jacobian CLIK + 비등방성 Admittance)
    설치: isaac_python -m pip install pin
  - 자동 폴백: Isaac Sim 내장 LulaKinematicsSolver

실행 예시:
  isaac_python isaacpjt/M0609/basic/JH_dual_leader_follower_pinocchio_move.py
  isaac_python isaacpjt/M0609/basic/JH_dual_leader_follower_pinocchio_move.py --base-comp off
  isaac_python isaacpjt/M0609/basic/JH_dual_leader_follower_pinocchio_move.py --grasp-mode fixed
  isaac_python isaacpjt/M0609/basic/JH_dual_leader_follower_pinocchio_move.py --follower-mode rigid

조작키 (Isaac Sim 창 클릭 후 입력):
  ↑ / ↓ : 전체 대형 전진 / 후진 (진행 방향)
  ← / → : 물체 중심 기준 좌회전(CCW) / 우회전(CW)
  W / S : 파지한 물체 위 / 아래 (±Z)
  A / D : 파지한 물체 좌 / 우 (진행 방향 기준 좌우 이동)
  SPACE : 초기 위치 및 파지 자세로 리셋
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# ============================================================
# 경로 및 기본 파라미터
# ============================================================
M0609_DIR = Path(__file__).resolve().parents[1]
ROBOT_USD = M0609_DIR / "robot" / "m0609_rg2" / "m0609_rg2.usd"
URDF_PATH = M0609_DIR / "robot" / "m0609_rg2.urdf"
DESC_PATH = M0609_DIR / "descriptor" / "m0609_robot_description.yaml"

EE_FRAME_NAME = "gripper_center"

# 이동형 베이스 기하 (바퀴 반지름 0.07m, 섀시 중심 z=0.14m, 상판 데크 z=0.24m)
WHEEL_RADIUS = 0.07
CHASSIS_Z = 0.14
DECK_Z = 0.24
CHASSIS_SIZE = np.array([0.48, 0.44, 0.18], dtype=float)
CHASSIS_MASS = 55.0  # 무거운 AMR 베이스 (범퍼 지지 및 턱 통과 시 전복 방지)

# 가로 대형: 진행 방향(+X) 기준 오른쪽(-Y) = Leader, 왼쪽(+Y) = Follower
# [Follower(+0.82)] ---(arm)=== [긴 물체(중앙)] ===(arm)--- [Leader(-0.82)]
HALF_SPAN_Y = 0.82
LEADER_INIT_XY = np.array([0.0, -HALF_SPAN_Y], dtype=float)
FOLLOWER_INIT_XY = np.array([0.0, +HALF_SPAN_Y], dtype=float)
BASE_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

# 초기 팔 자세: 서로 안쪽(중앙 물체)을 향해 뻗고 RG2 개폐축=X(전후), 통로축=Y(좌우)
# base_link가 z=0.24m에 있을 때:
#   Leader EE  = [-0.0061, -0.4288, 0.5731]
#   Follower EE= [+0.0061, +0.4288, 0.5731]
INIT_LEADER_ARM_RAD = np.radians([90.0, 5.0, 70.0, 0.0, 105.0, 90.0])
INIT_FOLLOWER_ARM_RAD = np.radians([-90.0, 5.0, 70.0, 0.0, 105.0, -90.0])

GRIP_OPEN = 0.0
GRIP_CLOSE = 0.64  # 36 mm 두께 긴 물체 파지 각도 (rad)

# 긴 물체(범퍼 빔 모사): X=두께(36mm), Y=길이(1.06m), Z=높이(45mm)
BAR_SIZE = np.array([0.036, 1.06, 0.045], dtype=float)
SETTLE_TIME = 0.8  # 초기 파지 안정화 시간 (s)


# ============================================================
# SO(3) / SE(3) 수학 유틸리티 (쿼터니언: Isaac Sim [w, x, y, z])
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


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def extract_yaw(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def tilt_angle_deg(R: np.ndarray) -> float:
    """로컬 Z축이 월드 수직(+Z)에서 얼마나 기울었는지(deg) 계산."""
    cos_t = float(np.clip(R[2, 2], -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def rot_log(R: np.ndarray) -> np.ndarray:
    cos_theta = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )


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
    """USD prim의 현재 월드 위치(3,) 및 회전행렬(3,3) 반환 (스케일 제거)."""
    from pxr import UsdGeom

    M = UsdGeom.XformCache().GetLocalToWorldTransform(prim).RemoveScaleShear()
    p = M.ExtractTranslation()
    q = M.ExtractRotationQuat()
    imag = q.GetImaginary()
    quat_wxyz = np.array([q.GetReal(), imag[0], imag[1], imag[2]], dtype=float)
    return np.array([p[0], p[1], p[2]], dtype=float), quat_wxyz_to_rot(quat_wxyz)


# ============================================================
# 키네마틱스 솔버 (1순위: Pinocchio, 자동 폴백: Isaac Sim Lula)
# ============================================================
class PinocchioArmSolver:
    """오픈소스 Pinocchio 기반 실시간 6-DoF 베이스 보상 FK / Jacobian CLIK 솔버."""

    name = "Pinocchio (URDF CLIK + Live 6-DoF Base Comp)"

    def __init__(self, urdf_path: Path, base_pos: np.ndarray, base_rot: np.ndarray):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId(EE_FRAME_NAME)
        if self.ee_frame_id >= self.model.nframes:
            raise RuntimeError(f"URDF에서 프레임 '{EE_FRAME_NAME}'을 찾지 못했습니다.")

        self.arm_q_idx = np.array(
            [self.model.joints[self.model.getJointId(f"joint_{i}")].idx_q for i in range(1, 7)],
            dtype=int,
        )
        self.arm_v_idx = np.array(
            [self.model.joints[self.model.getJointId(f"joint_{i}")].idx_v for i in range(1, 7)],
            dtype=int,
        )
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
        # 실시간 이동·기울어진 베이스 좌표계로 목표 변환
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


class LulaArmSolver:
    """Isaac Sim 내장 LulaKinematicsSolver 래퍼 (Pinocchio 미설치 시 자동 폴백)."""

    name = "Isaac Sim LulaKinematicsSolver"

    def __init__(self, desc_path: Path, urdf_path: Path, base_pos: np.ndarray, base_rot: np.ndarray):
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

        self.solver = LulaKinematicsSolver(
            robot_description_path=str(desc_path),
            urdf_path=str(urdf_path),
        )
        self.set_base_pose(base_pos, base_rot)

    def set_base_pose(self, base_pos: np.ndarray, base_rot: np.ndarray):
        self.solver.set_robot_base_pose(base_pos, rot_to_quat_wxyz(base_rot))

    def fk_world(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, rot = self.solver.compute_forward_kinematics(EE_FRAME_NAME, q_arm)
        rot_arr = np.asarray(rot, dtype=float)
        rot_mat = quat_wxyz_to_rot(rot_arr) if rot_arr.shape == (4,) else rot_arr.reshape(3, 3)
        return np.asarray(pos, dtype=float), rot_mat

    def ik_world(
        self, target_pos_w: np.ndarray, target_rot_w: np.ndarray, q_init: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        q_sol, success = self.solver.compute_inverse_kinematics(
            frame_name=EE_FRAME_NAME,
            target_position=target_pos_w,
            target_orientation=rot_to_quat_wxyz(target_rot_w),
            warm_start=q_init.astype(float),
        )
        return np.asarray(q_sol, dtype=float), bool(success)


def build_solver(solver_choice: str, base_pos: np.ndarray):
    base_rot = np.eye(3, dtype=float)
    if solver_choice in ("auto", "pinocchio"):
        try:
            return PinocchioArmSolver(URDF_PATH, base_pos, base_rot)
        except ImportError:
            if solver_choice == "pinocchio":
                raise RuntimeError("Pinocchio 미설치: isaac_python -m pip install pin")
            print("[INFO] Pinocchio 미설치 -> LulaKinematicsSolver로 자동 실행")
    return LulaArmSolver(DESC_PATH, URDF_PATH, base_pos, base_rot)


# ============================================================
# USD 씬 구성 헬퍼: 이동형 베이스 + M0609 조립 / 정비소 바닥 턱·공구
# ============================================================
def create_wheel_physics_material(stage, mat_path: str):
    """바퀴가 바닥 턱과 공구를 부드럽게 타고 넘도록 저마찰 물리 재질 생성."""
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(0.05)
    pmat.CreateDynamicFrictionAttr(0.04)
    pmat.CreateRestitutionAttr(0.0)
    return mat


def create_mobile_manipulator(
    stage,
    root_path: str,
    usd_path: Path,
    init_xy: np.ndarray,
    is_leader: bool,
    wheel_mat,
):
    """단일 Floating-Base Articulation(이동형 섀시 + 4개 구형 바퀴 + M0609+RG2) 생성."""
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    # 1. 최상위 컨테이너 Xform (ArticulationRootAPI는 여기에 두지 않고 Chassis 강체에 직접 적용!)
    #    * 컨테이너 Xform에 두면 PhysX 휴리스틱이 관절이 많은 gripper_body를 루트로 오인해
    #      팔을 구부릴 때 차체가 공중으로 180도 뒤집히는 문제가 발생함!
    root_xf = UsdGeom.Xform.Define(stage, root_path)
    root_xf.AddTranslateOp().Set(Gf.Vec3d(float(init_xy[0]), float(init_xy[1]), 0.0))

    # 2. 이동형 섀시 (Dynamic RigidBody + ArticulationRootAPI 직접 적용 -> 확실한 Floating Root!)
    chassis_path = f"{root_path}/Chassis"
    chassis_xf = UsdGeom.Xform.Define(stage, chassis_path)
    chassis_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, CHASSIS_Z))
    chassis_prim = chassis_xf.GetPrim()

    rb = UsdPhysics.RigidBodyAPI.Apply(chassis_prim)
    rb.CreateRigidBodyEnabledAttr(True)
    UsdPhysics.ArticulationRootAPI.Apply(chassis_prim)
    mass_api = UsdPhysics.MassAPI.Apply(chassis_prim)
    mass_api.CreateMassAttr(CHASSIS_MASS)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, -0.05))  # 저중심으로 전복 방지
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(2.0, 2.0, 2.8))

    physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(chassis_prim)
    physx_rb.CreateLinearDampingAttr(0.5)
    physx_rb.CreateAngularDampingAttr(3.0)

    # 섀시 본체 박스 (바닥 여유고 4cm 확보해 2cm 턱은 바퀴만 닿도록 설계)
    body_cube = UsdGeom.Cube.Define(stage, f"{chassis_path}/Body")
    body_cube.CreateSizeAttr(1.0)
    body_cube.AddScaleOp().Set(Gf.Vec3f(*CHASSIS_SIZE.tolist()))
    body_color = Gf.Vec3f(0.12, 0.45, 0.92) if is_leader else Gf.Vec3f(0.22, 0.62, 0.36)
    body_cube.CreateDisplayColorAttr(Vt.Vec3fArray([body_color]))
    UsdPhysics.CollisionAPI.Apply(body_cube.GetPrim())

    # 진행 방향(+X) 화살표 표시 (상판 앞쪽)
    fwd_marker = UsdGeom.Cone.Define(stage, f"{chassis_path}/ForwardArrow")
    fwd_marker.CreateAxisAttr("X")
    fwd_marker.CreateRadiusAttr(0.035)
    fwd_marker.CreateHeightAttr(0.08)
    fwd_marker.AddTranslateOp().Set(Gf.Vec3d(0.23, 0.0, 0.115))
    fwd_marker.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.9, 0.1)]))

    # 4개 둥근 바퀴 콜라이더 (7cm 반지름 구체로 1.5~2.2cm 턱/공구를 자연스럽게 타고 넘음)
    wheel_offsets = [
        ("FL", +0.20, +0.18),
        ("FR", +0.20, -0.18),
        ("RL", -0.20, +0.18),
        ("RR", -0.20, -0.18),
    ]
    for wname, wx, wy in wheel_offsets:
        wpath = f"{chassis_path}/Wheel_{wname}"
        wsph = UsdGeom.Sphere.Define(stage, wpath)
        wsph.CreateRadiusAttr(WHEEL_RADIUS)
        wsph.AddTranslateOp().Set(Gf.Vec3d(wx, wy, -(CHASSIS_Z - WHEEL_RADIUS)))
        wsph.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.12, 0.12, 0.14)]))
        UsdPhysics.CollisionAPI.Apply(wsph.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(wsph.GetPrim()).Bind(
            wheel_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    # ★ Leader 로봇 별도 시각 표기 (높은 파란/시안 비콘 깃대 + 발광 큐브 + 테두리 바)
    if is_leader:
        mast = UsdGeom.Cylinder.Define(stage, f"{chassis_path}/LeaderMast")
        mast.CreateRadiusAttr(0.014)
        mast.CreateHeightAttr(0.70)
        mast.AddTranslateOp().Set(Gf.Vec3d(-0.18, -0.18, 0.45))
        mast.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.85, 1.0)]))

        beacon = UsdGeom.Cube.Define(stage, f"{chassis_path}/LeaderBeacon")
        beacon.CreateSizeAttr(1.0)
        beacon.AddTranslateOp().Set(Gf.Vec3d(-0.18, -0.18, 0.84))
        beacon.AddScaleOp().Set(Gf.Vec3f(0.12, 0.12, 0.10))
        beacon.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.05, 0.90, 1.0)]))

        # 깃대 위 진행방향 지시 플래그
        flag = UsdGeom.Cube.Define(stage, f"{chassis_path}/LeaderFlag")
        flag.CreateSizeAttr(1.0)
        flag.AddTranslateOp().Set(Gf.Vec3d(-0.10, -0.18, 0.84))
        flag.AddScaleOp().Set(Gf.Vec3f(0.12, 0.025, 0.07))
        flag.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.85, 0.05)]))

    # 3. M0609 + RG2를 섀시 상판(z=0.24m) 전용 마운트 Xform 아래에 배치
    # (참조 USD에 기존 xformOp:translate가 있어도 충돌하지 않도록 중간 Xform 사용)
    mount_path = f"{root_path}/ArmMount"
    mount_xf = UsdGeom.Xform.Define(stage, mount_path)
    mount_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, DECK_Z))

    arm_path = f"{mount_path}/m0609_rg2"
    add_reference_to_stage(usd_path=str(usd_path), prim_path=arm_path)
    arm_prim = stage.GetPrimAtPath(arm_path)
    UsdGeom.Xformable(arm_prim).SetResetXformStack(False)

    # 기존 내부 ArticulationRootAPI 제거 & 월드 고정 root_joint 비활성화 (중첩/원점 고정 방지)
    base_link_prim = None
    for prim in Usd.PrimRange(arm_prim):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        if prim.GetName() == "base_link" and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            base_link_prim = prim
        if prim.IsA(UsdPhysics.FixedJoint):
            fj = UsdPhysics.FixedJoint(prim)
            b0 = fj.GetBody0Rel().GetTargets()
            b1 = fj.GetBody1Rel().GetTargets()
            if "root" in prim.GetName().lower() or len(b0) == 0 or len(b1) == 0:
                prim.SetActive(False)

    if base_link_prim is None:
        raise RuntimeError(f"{arm_path} 아래에서 base_link RigidBody를 찾지 못했습니다.")

    # 4. 섀시 상판 <-> M0609 base_link 강체 용접 (동일 Articulation 내부 FixedJoint)
    weld = UsdPhysics.FixedJoint.Define(stage, f"{root_path}/chassis_to_arm_joint")
    weld.CreateBody0Rel().SetTargets([Sdf.Path(chassis_path)])
    weld.CreateBody1Rel().SetTargets([Sdf.Path(base_link_prim.GetPath())])
    weld.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, float(DECK_Z - CHASSIS_Z)))
    weld.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    weld.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    weld.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    weld.CreateCollisionEnabledAttr(False)

    return chassis_prim, base_link_prim


def create_workshop_floor_obstacles(stage):
    """정비소 바닥 환경: 약한 바닥 턱(케이블 램프/줄눈) + 바닥에 떨어진 공구 장애물 배치."""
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
        """바닥에 놓인 렌치/파이프/공구 모사 (둥근 캡슐 형태로 바퀴가 밟고 덜컹 넘어가도록 구성)."""
        c = UsdGeom.Capsule.Define(stage, f"{obs_root}/{name}")
        c.CreateAxisAttr("Y")
        c.CreateRadiusAttr(float(radius))
        c.CreateHeightAttr(float(length))
        c.AddTranslateOp().Set(Gf.Vec3d(pos[0], pos[1], float(radius)))
        if abs(yaw_deg) > 1e-3:
            c.AddRotateZOp().Set(float(yaw_deg))
        c.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())

    # 1) 출발 직후 Follower 바깥쪽 바퀴 아래 놓인 바닥 공구 (높이 1.6 cm)
    add_floor_tool("Tool_1_Follower", (0.65, +0.96, 0.0), 0.008, 0.24, 15.0, (0.85, 0.18, 0.18))

    # 2) Leader 트랙에만 있는 노란 케이블 커버 턱 (높이 1.6 cm) -> Leader만 기울어짐
    add_strip("Threshold_LeaderOnly", (1.15, -0.82, 0.0), (0.20, 0.95, 0.016), 0.0, (0.95, 0.78, 0.10))

    # 3) Leader 안쪽 바퀴 경로에 떨어진 스패너/파이프 공구 (높이 1.8 cm)
    add_floor_tool("Tool_2_Leader", (1.65, -0.66, 0.0), 0.009, 0.26, -20.0, (0.78, 0.80, 0.85))

    # 4) Follower 트랙에만 있는 노란 케이블 커버 턱 (높이 1.8 cm) -> Follower만 기울어짐
    add_strip("Threshold_FollowerOnly", (2.05, +0.82, 0.0), (0.22, 0.95, 0.018), 0.0, (0.95, 0.78, 0.10))

    # 5) 양쪽 로봇을 비스듬히 가로지르는 정비소 배수/확장 턱 (높이 2.0 cm, 사선 18도)
    add_strip("Threshold_Diagonal", (2.95, 0.0, 0.0), (0.24, 2.80, 0.020), 18.0, (0.45, 0.48, 0.52))

    # 6) Follower 경로 추가 바닥 공구 (높이 1.8 cm)
    add_floor_tool("Tool_3_Follower", (3.55, +0.72, 0.0), 0.009, 0.25, 35.0, (0.90, 0.30, 0.12))

    # 7) 후진 테스트용 바닥 턱 (높이 1.6 cm)
    add_strip("Threshold_Reverse", (-0.95, -0.55, 0.0), (0.20, 1.30, 0.016), -10.0, (0.95, 0.78, 0.10))


def create_long_bar(stage, prim_path: str, pos: np.ndarray, size: np.ndarray, mass: float):
    """Scale=(1,1,1) RigidBody Xform 아래에 Geometry Cube 배치."""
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
    for preferred in ("link_6", "gripper_body", "quick_changer", "angle_bracket"):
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
    joint.CreateBreakForceAttr(800.0)
    joint.CreateBreakTorqueAttr(120.0)

    if mode == "d6":
        # Leader 고강성 고정, Follower는 Z축 고강성(처짐 방지) + 수평면 유연 컴플라이언스
        stiff_xy = 15000.0 if is_follower else 55000.0
        damp_xy = 800.0 if is_follower else 2600.0
        stiff_z = 55000.0  # 중력 방향(Z)은 양쪽 모두 고강성으로 처짐 방지
        damp_z = 2600.0
        rot_k = 1800.0 if is_follower else 6500.0
        rot_d = 180.0 if is_follower else 350.0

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
        description="이동형 M0609+RG2 2대 가로 대형 협동 주행 & 울퉁불퉁 바닥 보상 검증"
    )
    parser.add_argument(
        "--solver",
        choices=("auto", "pinocchio", "lula"),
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
        help="바닥 턱/공구로 베이스가 기울 때 팔로 수평 보상할지 여부 (비교 실험용)",
    )
    parser.add_argument("--bar-mass", type=float, default=1.5, help="긴 물체 질량 (kg)")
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

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
    set_camera_view(eye=[-2.4, -2.1, 1.85], target=[0.8, 0.0, 0.45])

    stage = omni.usd.get_context().get_stage()
    wheel_mat = create_wheel_physics_material(stage, "/World/Materials/WheelMat")

    # 정비소 바닥 턱 & 떨어진 공구 배치
    create_workshop_floor_obstacles(stage)

    # 초기 베이스 위치 기준 솔버 생성
    init_L_base_pos = np.array([LEADER_INIT_XY[0], LEADER_INIT_XY[1], DECK_Z], dtype=float)
    init_F_base_pos = np.array([FOLLOWER_INIT_XY[0], FOLLOWER_INIT_XY[1], DECK_Z], dtype=float)
    leader_solver = build_solver(args.solver, init_L_base_pos)
    follower_solver = build_solver(args.solver, init_F_base_pos)

    print(
        f"\n================ 이동형 협동 설정 요약 ================\n"
        f"  솔버           : {leader_solver.name}\n"
        f"  파지 방식      : {args.grasp_mode}\n"
        f"  Follower 모드  : {args.follower_mode} (Z축 침몰 방지 적용)\n"
        f"  베이스 기울기보상: {args.base_comp}\n"
        f"  물체 질량/길이 : {args.bar_mass:.2f} kg / {BAR_SIZE[1]:.2f} m\n"
        f"  구분 표기      : 파란 섀시 + 시안 비콘 깃대 = LEADER\n"
        f"                   초록 섀시                  = FOLLOWER\n"
        f"======================================================\n"
    )

    init_L_ee_pos, init_L_ee_rot = leader_solver.fk_world(INIT_LEADER_ARM_RAD)
    init_F_ee_pos, _ = follower_solver.fk_world(INIT_FOLLOWER_ARM_RAD)
    init_bar_pos = 0.5 * (init_L_ee_pos + init_F_ee_pos)
    nominal_bar_z = float(init_bar_pos[2])
    # Leader 베이스(x, y) 기준 초기 Leader EE의 수평 오프셋 (로컬 프레임)
    leader_ee_local_xy0 = init_L_ee_pos[:2] - LEADER_INIT_XY

    # 이동형 매니퓰레이터 2대 생성
    l_chassis_prim, l_base_prim = create_mobile_manipulator(
        stage, "/World/LeaderMobile", ROBOT_USD, LEADER_INIT_XY, is_leader=True, wheel_mat=wheel_mat
    )
    f_chassis_prim, f_base_prim = create_mobile_manipulator(
        stage,
        "/World/FollowerMobile",
        ROBOT_USD,
        FOLLOWER_INIT_XY,
        is_leader=False,
        wheel_mat=wheel_mat,
    )

    leader = world.scene.add(
        SingleArticulation(prim_path="/World/LeaderMobile/Chassis", name="leader_mobile")
    )
    follower = world.scene.add(
        SingleArticulation(prim_path="/World/FollowerMobile/Chassis", name="follower_mobile")
    )

    bar_prim = create_long_bar(stage, "/World/LongBar", init_bar_pos, BAR_SIZE, args.bar_mass)
    bar_xf = world.scene.add(SingleXFormPrim(prim_path="/World/LongBar", name="long_bar"))

    world.reset()

    # 초기 루트 월드 포즈 저장 (리셋 시 정확히 복구)
    init_leader_root_pos, init_leader_root_quat = leader.get_world_pose()
    init_follower_root_pos, init_follower_root_quat = follower.get_world_pose()
    print(
        f"[INFO] 섀시 루트 확인: Leader={np.round(init_leader_root_pos, 3)}, "
        f"Follower={np.round(init_follower_root_pos, 3)}"
    )

    # 관절 인덱스 매핑
    l_arm = [leader.get_dof_index(f"joint_{i}") for i in range(1, 7)]
    l_finger = leader.get_dof_index("finger_joint")
    l_ctrl = np.array([*l_arm, l_finger])

    f_arm = [follower.get_dof_index(f"joint_{i}") for i in range(1, 7)]
    f_finger = follower.get_dof_index("finger_joint")
    f_ctrl = np.array([*f_arm, f_finger])

    leader_ee_prim = find_ee_rigid_body_prim(stage, "/World/LeaderMobile/ArmMount/m0609_rg2")
    follower_ee_prim = find_ee_rigid_body_prim(stage, "/World/FollowerMobile/ArmMount/m0609_rg2")

    def set_initial_state():
        for jp in ("/World/GraspJoint_Leader", "/World/GraspJoint_Follower"):
            p = stage.GetPrimAtPath(jp)
            if p.IsValid():
                stage.RemovePrim(jp)

        leader.set_world_pose(position=init_leader_root_pos, orientation=init_leader_root_quat)
        leader.set_linear_velocity(np.zeros(3))
        leader.set_angular_velocity(np.zeros(3))

        follower.set_world_pose(
            position=init_follower_root_pos, orientation=init_follower_root_quat
        )
        follower.set_linear_velocity(np.zeros(3))
        follower.set_angular_velocity(np.zeros(3))

        q_l0 = np.zeros(leader.num_dof)
        q_l0[l_arm] = INIT_LEADER_ARM_RAD
        q_l0[l_finger] = GRIP_OPEN
        leader.set_joints_default_state(positions=q_l0)
        leader.set_joint_positions(q_l0)

        q_f0 = np.zeros(follower.num_dof)
        q_f0[f_arm] = INIT_FOLLOWER_ARM_RAD
        q_f0[f_finger] = GRIP_OPEN
        follower.set_joints_default_state(positions=q_f0)
        follower.set_joint_positions(q_f0)

        UsdPhysics.RigidBodyAPI(bar_prim).GetKinematicEnabledAttr().Set(True)
        bar_xf.set_world_pose(position=init_bar_pos, orientation=BASE_QUAT_WXYZ)

    set_initial_state()

    # 키보드 설정 (요청하신 키 배치 그대로 적용)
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
        "  A / D : 파지한 물체 좌 / 우 (진행방향 기준 좌우)\n"
        "  SPACE : 초기 위치·자세 리셋\n"
    )

    # ============================================================
    # 제어 상태 변수
    # ============================================================
    phase = "SETTLE"
    phase_start_time = world.current_time
    reset_needed = False

    # 대형 중심 기준점 (물체 중심 기준 회전용)
    form_center_xy = np.array([0.0, 0.0], dtype=float)
    form_yaw = 0.0

    # W/S, A/D로 조절하는 물체 오프셋 (진행 방향 기준 위아래/좌우)
    obj_z_offset = 0.0
    obj_y_offset = 0.0

    # 폐쇄 사슬 기준 변환 (SETTLE 종료 시 실측 포즈로 확정)
    T_L_to_F = np.eye(4)
    T_bar_to_F = np.eye(4)
    L0_dist = float(np.linalg.norm(init_F_ee_pos - init_L_ee_pos))
    admittance_offset = np.zeros(3)

    # 속도 파라미터
    drive_speed = 0.45  # 전진/후진 속도 (m/s)
    turn_speed = 0.40   # 물체 중심 기준 회전 속도 (rad/s)
    obj_z_speed = 0.22  # W/S 물체 상하 속도 (m/s)
    obj_y_speed = 0.20  # A/D 물체 좌우 속도 (m/s)

    last_wall_t = time.monotonic()
    prev_space = 0
    step_count = 0

    def drive_base_planar(articulation, chassis_prim, target_xy: np.ndarray, target_yaw: float):
        """평면(X, Y, Yaw)만 부드럽게 PD 속도 제어하고, Z/Roll/Pitch는 PhysX 바닥 접촉에 완전 자유 위임."""
        c_pos, c_rot = get_prim_world_pose_mat(chassis_prim)
        c_yaw = extract_yaw(c_rot)

        err_xy = target_xy - c_pos[:2]
        err_yaw = wrap_angle(target_yaw - c_yaw)

        v_cmd_xy = np.clip(3.2 * err_xy, -0.85, 0.85)
        w_cmd_z = float(np.clip(3.0 * err_yaw, -0.9, 0.9))

        v_cur = articulation.get_linear_velocity()
        w_cur = articulation.get_angular_velocity()

        # 수평 속도만 부드럽게 블렌딩, Z(수직 바운스)와 Roll/Pitch는 물리 그대로 보존!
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

        # 두 로봇 base_link의 실시간 6-DoF 월드 포즈 측정 (턱/공구로 인한 Z·Roll·Pitch 포함)
        l_base_pos, l_base_rot = get_prim_world_pose_mat(l_base_prim)
        f_base_pos, f_base_rot = get_prim_world_pose_mat(f_base_prim)

        # --------------------------------------------------------
        # 단계 1: 초기 양쪽 파지 및 폐쇄 사슬 고정
        # --------------------------------------------------------
        if phase == "SETTLE":
            # 정지 유지
            drive_base_planar(leader, l_chassis_prim, LEADER_INIT_XY, 0.0)
            drive_base_planar(follower, f_chassis_prim, FOLLOWER_INIT_XY, 0.0)

            elapsed = world.current_time - phase_start_time
            prog = float(np.clip(elapsed / SETTLE_TIME, 0.0, 1.0))
            grip_cmd = GRIP_OPEN + prog * (GRIP_CLOSE - GRIP_OPEN)

            leader.apply_action(
                ArticulationAction(
                    joint_positions=np.append(INIT_LEADER_ARM_RAD, grip_cmd),
                    joint_indices=l_ctrl,
                )
            )
            follower.apply_action(
                ArticulationAction(
                    joint_positions=np.append(INIT_FOLLOWER_ARM_RAD, grip_cmd),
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
                    f"[READY] 이동형 양쪽 파지 완료 (간격 {L0_dist:.3f} m). "
                    "↑↓ 전진/후진, ←→ 물체중심 회전, W/S 위아래, A/D 좌우로 조작해 보세요!"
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

        # 2-1. 대형 중심(물체 중심) 기준 전진/후진 및 회전 업데이트
        form_yaw = wrap_angle(form_yaw + turn_in * turn_speed * dt)
        fwd_vec = np.array([np.cos(form_yaw), np.sin(form_yaw)], dtype=float)
        form_center_xy = form_center_xy + (fwd_in * drive_speed * dt) * fwd_vec

        # W/S(위아래), A/D(좌우) 물체 오프셋 업데이트 (양팔 공유 작업공간 내 안전 제한)
        obj_z_offset = float(np.clip(obj_z_offset + obj_z_in * obj_z_speed * dt, -0.18, 0.20))
        obj_y_offset = float(np.clip(obj_y_offset + obj_y_in * obj_y_speed * dt, -0.15, 0.15))

        # 2-2. Leader 베이스 목표 구동 -> Follower 베이스는 'Leader 실측 위치'를 기준으로 대형 추종
        R_form = rot_z(form_yaw)[:2, :2]
        leader_target_xy = form_center_xy + R_form @ np.array([0.0, -HALF_SPAN_Y])
        l_ch_pos, l_ch_rot, l_ch_yaw = drive_base_planar(
            leader, l_chassis_prim, leader_target_xy, form_yaw
        )

        # Follower 베이스는 Leader의 실제 월드 위치·방향을 관측해 왼쪽(+2*HALF_SPAN_Y) 대형 유지
        R_L_planar = rot_z(l_ch_yaw)[:2, :2]
        follower_target_xy = l_ch_pos[:2] + R_L_planar @ np.array([0.0, +2.0 * HALF_SPAN_Y])
        f_ch_pos, f_ch_rot, f_ch_yaw = drive_base_planar(
            follower, f_chassis_prim, follower_target_xy, l_ch_yaw
        )

        # 2-3. Pinocchio 솔버에 실시간 베이스 포즈 주입
        #   base-comp ON : 턱/공구로 기울어진 실제 6-DoF 포즈(Z, Roll, Pitch) 반영 -> 팔이 능동 수평 보상!
        #   base-comp OFF: 평탄 바닥 가정(Z=DECK_Z, Roll=Pitch=0) -> 비교 실험 시 물체가 같이 흔들림!
        if args.base_comp == "on":
            leader_solver.set_base_pose(l_base_pos, l_base_rot)
            follower_solver.set_base_pose(f_base_pos, f_base_rot)
        else:
            leader_solver.set_base_pose(
                np.array([l_base_pos[0], l_base_pos[1], DECK_Z]), rot_z(l_ch_yaw)
            )
            follower_solver.set_base_pose(
                np.array([f_base_pos[0], f_base_pos[1], DECK_Z]), rot_z(f_ch_yaw)
            )

        q_L_meas = leader.get_joint_positions()[l_arm]
        q_F_meas = follower.get_joint_positions()[f_arm]

        # 2-4. Leader 팔 목표: 월드 수평 유지(기울기/바운스 무시) + W/S, A/D 물체 오프셋 적용
        l_ee_des_xy = l_ch_pos[:2] + R_L_planar @ (
            leader_ee_local_xy0 + np.array([0.0, obj_y_offset])
        )
        p_L_des = np.array([l_ee_des_xy[0], l_ee_des_xy[1], nominal_bar_z + obj_z_offset])
        R_L_des = rot_z(l_ch_yaw) @ init_L_ee_rot

        q_L_cmd, ok_L = leader_solver.ik_world(p_L_des, R_L_des, q_L_meas)
        if not ok_L or np.max(np.abs(q_L_cmd - q_L_meas)) > 0.45:
            q_L_cmd = q_L_meas

        # 2-5. Follower 팔 목표: Leader 실제 EE 월드 포즈(FK) x T_{L->F} 폐쇄 사슬 추종
        # (항상 실제 6-DoF 베이스 포즈로 Leader EE의 실제 월드 위치를 계산)
        if args.base_comp == "on":
            p_L_meas, R_L_meas = leader_solver.fk_world(q_L_meas)
        else:
            # base-comp off에서도 실제 기구학 비교를 위해 현재 솔버 기준 FK 사용
            p_L_meas, R_L_meas = leader_solver.fk_world(q_L_meas)

        T_F_kin = make_tf(p_L_meas, R_L_meas) @ T_L_to_F
        p_F_des = T_F_kin[:3, 3].copy()
        R_F_des = T_F_kin[:3, :3].copy()

        # 비등방성(Anisotropic) Admittance:
        #   - Z축(중력 방향): 0으로 차단해 Follower TCP가 바닥으로 서서히 침몰하는 현상 완전 제거
        #   - X/Y 수평면: 베이스 주행 지연이나 턱 통과 시 생기는 순간 횡방향 내력만 최대 ±1.5cm 유연 흡수
        bar_pos, bar_quat = bar_xf.get_world_pose()
        R_bar_meas = quat_wxyz_to_rot(bar_quat)
        T_F_from_bar = make_tf(bar_pos, R_bar_meas) @ T_bar_to_F

        if args.follower_mode == "admittance":
            pos_err = T_F_from_bar[:3, 3] - p_F_des
            pos_err[2] = 0.0  # Z축 침몰 방지
            admittance_offset = 0.78 * admittance_offset + 0.12 * np.clip(
                0.30 * pos_err, -0.015, 0.015
            )
            admittance_offset[2] = 0.0
            p_F_des = p_F_des + admittance_offset

        q_F_cmd, ok_F = follower_solver.ik_world(p_F_des, R_F_des, q_F_meas)
        if not ok_F or np.max(np.abs(q_F_cmd - q_F_meas)) > 0.45:
            q_F_cmd = q_F_meas

        solve_ms = (time.perf_counter() - t_solve_start) * 1000.0

        # 2-6. 관절 명령 적용 (파지 유지)
        leader.apply_action(
            ArticulationAction(
                joint_positions=np.append(q_L_cmd, GRIP_CLOSE),
                joint_indices=l_ctrl,
            )
        )
        follower.apply_action(
            ArticulationAction(
                joint_positions=np.append(q_F_cmd, GRIP_CLOSE),
                joint_indices=f_ctrl,
            )
        )

        # 2-7. 실시간 정량 검증 로그 (0.5초마다)
        step_count += 1
        if step_count % 30 == 0:
            # 실제 물리 공간에서 베이스 기울기 vs 물체 기울기 비교
            l_tilt = tilt_angle_deg(l_ch_rot)
            f_tilt = tilt_angle_deg(f_ch_rot)
            bar_tilt = tilt_angle_deg(R_bar_meas)

            # 실제 6-DoF 기준 두 EE 간격 오차 계산
            p_L_real, _ = get_prim_world_pose_mat(leader_ee_prim)
            p_F_real, _ = get_prim_world_pose_mat(follower_ee_prim)
            # link_6 기준 간격은 초기 간격과 동일(평행 유지 시)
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
