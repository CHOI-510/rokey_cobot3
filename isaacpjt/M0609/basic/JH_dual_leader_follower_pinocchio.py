"""[협동 검증] 두 대의 M0609 + RG2 로봇이 긴 물체(범퍼 빔) 양쪽을 잡고
Leader를 키보드로 움직일 때 Follower가 폐쇄 사슬(Closed-Chain)로 추종하는지 검증

오픈소스 솔버:
  - 기본: Pinocchio (URDF 기반 고속 FK/Jacobian CLIK + Admittance 보정)
    설치: isaac_python -m pip install pin
  - 자동 폴백: Isaac Sim 내장 LulaKinematicsSolver (Pinocchio 미설치 시 자동 전환)

실행 예시:
  isaac_python isaacpjt/M0609/basic/dual_leader_follower_pinocchio.py
  isaac_python isaacpjt/M0609/basic/dual_leader_follower_pinocchio.py --solver pinocchio --grasp-mode d6
  isaac_python isaacpjt/M0609/basic/dual_leader_follower_pinocchio.py --grasp-mode friction
  isaac_python isaacpjt/M0609/basic/dual_leader_follower_pinocchio.py --follower-mode rigid

조작키 (Isaac Sim 창 포커스 상태):
  ↑ / ↓ : Leader 앞 / 뒤 (±X)
  ← / → : Leader 좌 / 우 (±Y)
  I / K : Leader 위 / 아래 (±Z)
  J / L : 수평 회전 (Yaw, Z축)
  U / O : 기울이기 (Roll, X축)
  SPACE : 초기 파지 자세로 리셋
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

# 두 로봇을 Y축을 따라 0.90 m 간격으로 나란히 배치 (정면 +X 방향)
LEADER_BASE_POS = np.array([0.0, -0.45, 0.0], dtype=float)
FOLLOWER_BASE_POS = np.array([0.0, 0.45, 0.0], dtype=float)
BASE_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

# 초기 팔 자세: gripper_center가 베이스 기준 [0.3912, 0.0061, 0.3331], Z축 아래(-Z)
# RG2 손가락 개폐 방향은 X축, 손가락 사이 통로는 Y축 -> Y축 방향 긴 막대를 그대로 파지 가능
INIT_ARM_DEG = np.array([0.0, 5.0, 70.0, 0.0, 105.0, 0.0], dtype=float)
INIT_ARM_RAD = np.radians(INIT_ARM_DEG)

GRIP_OPEN = 0.0
GRIP_CLOSE = 0.64  # 36 mm 두께의 긴 막대를 감싸는 RG2 finger_joint 각도 (rad)

# 긴 물체(범퍼 빔 모사) 치수 (m): X=두께, Y=길이, Z=높이
BAR_SIZE = np.array([0.036, 1.10, 0.045], dtype=float)
SETTLE_TIME = 0.8  # 초기 그리퍼 닫힘 및 안정화 시간 (s)


# ============================================================
# SO(3) / SE(3) 유틸리티 (쿼터니언 규칙: Isaac Sim [w, x, y, z])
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


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-12:
        return np.eye(3)
    a = axis / np.linalg.norm(axis)
    K = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=float
    )
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rot_log(R: np.ndarray) -> np.ndarray:
    """SO(3) -> rotation vector (axis * angle)."""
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


# ============================================================
# 키네마틱스 솔버 (1순위: Pinocchio, 폴백: Isaac Sim Lula)
# ============================================================
class PinocchioArmSolver:
    """오픈소스 Pinocchio 기반 FK / 6D Jacobian CLIK (Damped Least-Squares) 솔버."""

    name = "Pinocchio (URDF CLIK)"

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
        for i in range(1, 7):
            jid = self.model.getJointId(f"joint_{i}")
            self.arm_q_idx.append(self.model.joints[jid].idx_q)
            self.arm_v_idx.append(self.model.joints[jid].idx_v)
        self.arm_q_idx = np.array(self.arm_q_idx, dtype=int)
        self.arm_v_idx = np.array(self.arm_v_idx, dtype=int)

        self.q_lower = self.model.lowerPositionLimit[self.arm_q_idx].copy()
        self.q_upper = self.model.upperPositionLimit[self.arm_q_idx].copy()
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
        pos_w = self.base_rot @ oMf.translation + self.base_pos
        rot_w = self.base_rot @ oMf.rotation
        return pos_w, rot_w

    def ik_world(
        self,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        q_init: np.ndarray,
        max_iter: int = 20,
        damp: float = 1e-2,
    ) -> tuple[np.ndarray, bool]:
        # 월드 목표를 로봇 베이스 좌표계로 변환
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
            if step_norm > 0.15:
                dq *= 0.15 / step_norm
            q_arm = np.clip(q_arm + dq, self.q_lower, self.q_upper)

        if not converged:
            # 최종 잔차 확인 (2 mm / 0.02 rad 이내면 허용)
            q = self._to_full_q(q_arm)
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            oMf = self.data.oMf[self.ee_frame_id]
            e_p = np.linalg.norm(p_des - oMf.translation)
            e_r = np.linalg.norm(self.pin.log3(R_des @ oMf.rotation.T))
            converged = (e_p < 2e-3) and (e_r < 2e-2)
        return q_arm, converged


class LulaArmSolver:
    """Isaac Sim 내장 LulaKinematicsSolver 래퍼 (Pinocchio 미설치 시 폴백)."""

    name = "Isaac Sim LulaKinematicsSolver"

    def __init__(
        self,
        desc_path: Path,
        urdf_path: Path,
        base_pos: np.ndarray,
        base_quat_wxyz: np.ndarray,
    ):
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

        self.solver = LulaKinematicsSolver(
            robot_description_path=str(desc_path),
            urdf_path=str(urdf_path),
        )
        self.solver.set_robot_base_pose(base_pos, base_quat_wxyz)

    def fk_world(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos, rot = self.solver.compute_forward_kinematics(EE_FRAME_NAME, q_arm)
        rot_arr = np.asarray(rot, dtype=float)
        if rot_arr.shape == (4,):
            rot_mat = quat_wxyz_to_rot(rot_arr)
        else:
            rot_mat = rot_arr.reshape(3, 3)
        return np.asarray(pos, dtype=float), rot_mat

    def ik_world(
        self,
        target_pos_w: np.ndarray,
        target_rot_w: np.ndarray,
        q_init: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        target_quat = rot_to_quat_wxyz(target_rot_w)
        q_sol, success = self.solver.compute_inverse_kinematics(
            frame_name=EE_FRAME_NAME,
            target_position=target_pos_w,
            target_orientation=target_quat,
            warm_start=q_init.astype(float),
        )
        return np.asarray(q_sol, dtype=float), bool(success)


def build_solver(solver_choice: str, base_pos: np.ndarray):
    base_rot = quat_wxyz_to_rot(BASE_QUAT_WXYZ)
    if solver_choice in ("auto", "pinocchio"):
        try:
            return PinocchioArmSolver(URDF_PATH, base_pos, base_rot)
        except ImportError:
            if solver_choice == "pinocchio":
                raise RuntimeError(
                    "Pinocchio가 설치되어 있지 않습니다. 먼저 아래 명령으로 설치하세요:\n"
                    "  isaac_python -m pip install pin"
                )
            print(
                "[INFO] Pinocchio 미설치 -> Isaac Sim 내장 LulaKinematicsSolver로 실행합니다.\n"
                "       (Pinocchio로 테스트하려면: isaac_python -m pip install pin)"
            )
    return LulaArmSolver(DESC_PATH, URDF_PATH, base_pos, BASE_QUAT_WXYZ)


# ============================================================
# USD 물리 헬퍼 (긴 물체 생성 & 폐쇄 사슬 파지 Joint 부착)
# ============================================================
def create_long_bar(stage, prim_path: str, pos: np.ndarray, size: np.ndarray, mass: float):
    """Scale=(1,1,1) RigidBody Xform 아래에 Geometry Cube를 배치해 Joint 스케일 왜곡을 방지."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    bar_xform = UsdGeom.Xform.Define(stage, prim_path)
    bar_prim = bar_xform.GetPrim()
    bar_xform.AddTranslateOp().Set(Gf.Vec3d(*pos.tolist()))
    bar_xform.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    rb_api = UsdPhysics.RigidBodyAPI.Apply(bar_prim)
    rb_api.CreateRigidBodyEnabledAttr(True)
    # 초기 그리퍼 닫힘 동안 공중에 고정(Kinematic), 파지 완료 후 Dynamic으로 전환
    rb_api.CreateKinematicEnabledAttr(True)

    mass_api = UsdPhysics.MassAPI.Apply(bar_prim)
    mass_api.CreateMassAttr(float(mass))

    geom_path = f"{prim_path}/Geometry"
    cube = UsdGeom.Cube.Define(stage, geom_path)
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(*size.tolist()))
    cube.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.90, 0.35, 0.12)]))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    return bar_prim


def spawn_fixed_robot(stage, rig_path: str, robot_path: str, usd_path: Path, base_pos: np.ndarray):
    """부모 Xform(rig_path)을 base_pos로 이동시키고, 내부 고정 베이스 root_joint를 월드 base_pos에 앵커링."""
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    rig = UsdGeom.Xform.Define(stage, rig_path)
    rig.AddTranslateOp().Set(Gf.Vec3d(*base_pos.tolist()))

    add_reference_to_stage(usd_path=str(usd_path), prim_path=robot_path)
    robot_prim = stage.GetPrimAtPath(robot_path)
    UsdGeom.Xformable(robot_prim).SetResetXformStack(False)

    # base_link prim 탐색
    base_link_prim = None
    for prim in Usd.PrimRange(robot_prim):
        if prim.GetName() == "base_link" and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            base_link_prim = prim
            break

    # URDF 임포트 시 생성된 root_joint(FixedJoint)의 월드 앵커를 base_pos로 명시 보정
    anchored = False
    for prim in Usd.PrimRange(robot_prim):
        if prim.IsA(UsdPhysics.FixedJoint):
            fj = UsdPhysics.FixedJoint(prim)
            b0 = fj.GetBody0Rel().GetTargets()
            b1 = fj.GetBody1Rel().GetTargets()
            is_root_joint = (
                "root" in prim.GetName().lower()
                or len(b0) == 0
                or len(b1) == 0
                or (base_link_prim is not None and (base_link_prim.GetPath() in b0 or base_link_prim.GetPath() in b1))
            )
            if is_root_joint and base_link_prim is not None:
                print(
                    f"[INFO] root_joint 보정: {prim.GetPath()} "
                    f"(기존 body0={b0}, body1={b1}) -> world {base_pos.tolist()}"
                )
                fj.GetBody0Rel().SetTargets([])
                fj.GetBody1Rel().SetTargets([Sdf.Path(base_link_prim.GetPath())])
                fj.GetLocalPos0Attr().Set(Gf.Vec3f(*base_pos.tolist()))
                fj.GetLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                fj.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                fj.GetLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                anchored = True
                break

    if not anchored:
        print(f"[WARN] {robot_path} 아래에서 root_joint를 찾지 못했습니다.")
    return base_link_prim


def find_ee_rigid_body_prim(stage, robot_root_path: str):
    """로봇 USD 트리에서 끝단 강체(link_6 또는 gripper_body) prim을 자동 탐색."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(robot_root_path)
    candidates = {}
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            candidates[prim.GetName()] = prim
    for preferred in ("link_6", "gripper_body", "quick_changer", "angle_bracket"):
        if preferred in candidates:
            return candidates[preferred]
    raise RuntimeError(
        f"{robot_root_path} 아래에서 끝단 RigidBody를 찾지 못했습니다. 후보: {list(candidates)}"
    )


def attach_grasp_joint(
    stage,
    joint_path: str,
    ee_prim,
    bar_prim,
    grasp_world_pos: np.ndarray,
    mode: str,
    is_follower: bool,
):
    """로봇 끝단 강체와 긴 물체 사이에 폐쇄 사슬 파지 Joint 생성 (d6 또는 fixed)."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    existing = stage.GetPrimAtPath(joint_path)
    if existing.IsValid():
        stage.RemovePrim(joint_path)

    xform_cache = UsdGeom.XformCache()
    M0 = xform_cache.GetLocalToWorldTransform(ee_prim).RemoveScaleShear()
    M1 = xform_cache.GetLocalToWorldTransform(bar_prim).RemoveScaleShear()

    # 파지 앵커: 위치는 gripper_center 월드 좌표, 자세는 bar의 현재 월드 자세
    M_anchor = Gf.Matrix4d(M1)
    M_anchor.SetTranslateOnly(Gf.Vec3d(*grasp_world_pos.tolist()))

    # OpenUSD row-vector 변환: M_anchor = rel * M_body -> rel = M_anchor * M_body^-1
    rel0 = M_anchor * M0.GetInverse()
    rel1 = M_anchor * M1.GetInverse()

    p0 = rel0.ExtractTranslation()
    q0 = rel0.ExtractRotationQuat()
    p1 = rel1.ExtractTranslation()
    q1 = rel1.ExtractRotationQuat()

    if mode == "fixed":
        joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
    else:
        joint = UsdPhysics.Joint.Define(stage, joint_path)

    joint.CreateBody0Rel().SetTargets([Sdf.Path(ee_prim.GetPath())])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(bar_prim.GetPath())])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(q0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(float(p1[0]), float(p1[1]), float(p1[2])))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(q1))
    # 두 Articulation이 하나의 강체를 공유하므로 반드시 Maximal-coordinate 루프 조인트로 설정
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateBreakForceAttr(600.0)
    joint.CreateBreakTorqueAttr(100.0)

    if mode == "d6":
        # Leader는 고강성 고정, Follower는 유연(Compliant) 스프링-댐퍼로 내부 응력 완화
        trans_k = 12000.0 if is_follower else 50000.0
        trans_d = 600.0 if is_follower else 2500.0
        rot_k = 1200.0 if is_follower else 6000.0
        rot_d = 120.0 if is_follower else 300.0

        jprim = joint.GetPrim()
        for axis in ("transX", "transY", "transZ"):
            drv = UsdPhysics.DriveAPI.Apply(jprim, axis)
            drv.CreateTypeAttr("force")
            drv.CreateStiffnessAttr(trans_k)
            drv.CreateDampingAttr(trans_d)
            drv.CreateTargetPositionAttr(0.0)
        for axis in ("rotX", "rotY", "rotZ"):
            drv = UsdPhysics.DriveAPI.Apply(jprim, axis)
            drv.CreateTypeAttr("force")
            drv.CreateStiffnessAttr(rot_k)
            drv.CreateDampingAttr(rot_d)
            drv.CreateTargetPositionAttr(0.0)

    return joint


# ============================================================
# 메인 실행
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="두 대의 M0609+RG2 Leader-Follower 폐쇄 사슬 협동 검증"
    )
    parser.add_argument(
        "--solver",
        choices=("auto", "pinocchio", "lula"),
        default="auto",
        help="IK/FK 오픈소스 솔버 선택 (기본: auto -> Pinocchio 우선, 미설치 시 Lula)",
    )
    parser.add_argument(
        "--grasp-mode",
        choices=("d6", "fixed", "friction"),
        default="d6",
        help="파지 방식: d6(유연 D6 조인트, 권장), fixed(강체 고정), friction(순수 마찰 비교용)",
    )
    parser.add_argument(
        "--follower-mode",
        choices=("admittance", "rigid"),
        default="admittance",
        help="Follower 추종 방식: admittance(물체 오차 유연 보정) / rigid(순수 기구학 추종)",
    )
    parser.add_argument(
        "--bar-mass",
        type=float,
        default=1.5,
        help="긴 물체 질량 (kg, 기본 1.5 kg)",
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
    from isaacsim.core.api.objects import VisualCuboid
    from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import UsdGeom, UsdPhysics

    # ============================================================
    # 1. 씬, 두 대의 M0609+RG2, 긴 물체 생성
    # ============================================================
    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 120.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()
    omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")
    set_camera_view(eye=[1.75, -0.95, 1.15], target=[0.35, 0.0, 0.35])

    stage = omni.usd.get_context().get_stage()

    # 솔버 초기화 (초기 EE 위치 계산에 바로 사용)
    leader_solver = build_solver(args.solver, LEADER_BASE_POS)
    follower_solver = build_solver(args.solver, FOLLOWER_BASE_POS)
    print(
        f"\n================ 설정 요약 ================\n"
        f"  솔버          : {leader_solver.name}\n"
        f"  파지 방식     : {args.grasp_mode}\n"
        f"  Follower 모드 : {args.follower_mode}\n"
        f"  물체 질량     : {args.bar_mass:.2f} kg (길이 {BAR_SIZE[1]:.2f} m)\n"
        f"===========================================\n"
    )

    init_L_pos, init_L_rot = leader_solver.fk_world(INIT_ARM_RAD)
    init_F_pos, init_F_rot = follower_solver.fk_world(INIT_ARM_RAD)
    init_bar_pos = 0.5 * (init_L_pos + init_F_pos)

    # 두 로봇을 각각 독립된 부모 Xform 아래에 배치 + 고정 베이스(root_joint) 월드 앵커 보정
    leader_path = "/World/LeaderRig/m0609_rg2"
    follower_path = "/World/FollowerRig/m0609_rg2"
    leader_base_prim = spawn_fixed_robot(
        stage, "/World/LeaderRig", leader_path, ROBOT_USD, LEADER_BASE_POS
    )
    follower_base_prim = spawn_fixed_robot(
        stage, "/World/FollowerRig", follower_path, ROBOT_USD, FOLLOWER_BASE_POS
    )

    leader = world.scene.add(
        SingleArticulation(prim_path=leader_path, name="leader_m0609")
    )
    follower = world.scene.add(
        SingleArticulation(prim_path=follower_path, name="follower_m0609")
    )

    # 베이스 구분 표식: 파랑 = Leader, 초록 = Follower
    world.scene.add(
        VisualCuboid(
            prim_path="/World/LeaderMarker",
            name="leader_marker",
            position=LEADER_BASE_POS + np.array([-0.22, 0.0, 0.02]),
            scale=np.array([0.08, 0.08, 0.04]),
            color=np.array([0.1, 0.45, 0.95]),
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/FollowerMarker",
            name="follower_marker",
            position=FOLLOWER_BASE_POS + np.array([-0.22, 0.0, 0.02]),
            scale=np.array([0.08, 0.08, 0.04]),
            color=np.array([0.15, 0.85, 0.35]),
        )
    )

    # 긴 물체 생성 (SingleXFormPrim으로 래핑해 Kinematic 상태 reset 시 PhysX 속도 경고 방지)
    bar_prim = create_long_bar(stage, "/World/LongBar", init_bar_pos, BAR_SIZE, args.bar_mass)
    bar_rb = world.scene.add(SingleXFormPrim(prim_path="/World/LongBar", name="long_bar"))

    world.reset()

    # 실제 스폰된 베이스 위치 확인 출력
    if leader_base_prim is not None and follower_base_prim is not None:
        xcache = UsdGeom.XformCache()
        l_base_w = xcache.GetLocalToWorldTransform(leader_base_prim).ExtractTranslation()
        f_base_w = xcache.GetLocalToWorldTransform(follower_base_prim).ExtractTranslation()
        print(
            f"[INFO] 베이스 실제 위치: Leader={np.round(list(l_base_w), 3)}, "
            f"Follower={np.round(list(f_base_w), 3)}"
        )

    # 관절 인덱스 매핑
    l_arm = [leader.get_dof_index(f"joint_{i}") for i in range(1, 7)]
    l_finger = leader.get_dof_index("finger_joint")
    l_ctrl = np.array([*l_arm, l_finger])

    f_arm = [follower.get_dof_index(f"joint_{i}") for i in range(1, 7)]
    f_finger = follower.get_dof_index("finger_joint")
    f_ctrl = np.array([*f_arm, f_finger])

    leader_ee_prim = find_ee_rigid_body_prim(stage, leader_path)
    follower_ee_prim = find_ee_rigid_body_prim(stage, follower_path)
    print(f"[INFO] 끝단 강체 탐색 완료: Leader={leader_ee_prim.GetPath()}, Follower={follower_ee_prim.GetPath()}")

    def set_initial_state():
        # 파지 조인트 제거 후 초기 자세로 복귀
        for jp in ("/World/GraspJoint_Leader", "/World/GraspJoint_Follower"):
            p = stage.GetPrimAtPath(jp)
            if p.IsValid():
                stage.RemovePrim(jp)

        q_l0 = np.zeros(leader.num_dof)
        q_l0[l_arm] = INIT_ARM_RAD
        q_l0[l_finger] = GRIP_OPEN
        leader.set_joints_default_state(positions=q_l0)
        leader.set_joint_positions(q_l0)

        q_f0 = np.zeros(follower.num_dof)
        q_f0[f_arm] = INIT_ARM_RAD
        q_f0[f_finger] = GRIP_OPEN
        follower.set_joints_default_state(positions=q_f0)
        follower.set_joint_positions(q_f0)

        UsdPhysics.RigidBodyAPI(bar_prim).GetKinematicEnabledAttr().Set(True)
        bar_rb.set_world_pose(position=init_bar_pos, orientation=BASE_QUAT_WXYZ)

    set_initial_state()

    # ============================================================
    # 2. 키보드 입력 설정 (Isaac Sim 뷰포트 W/E/R 단축키와 충돌 회피)
    # ============================================================
    window = omni.appwindow.get_default_app_window()
    keyboard = window.get_keyboard()
    input_if = carb.input.acquire_input_interface()
    K = carb.input.KeyboardInput

    def pressed(key) -> int:
        return int(input_if.get_keyboard_value(keyboard, key) > 0.0)

    print(
        "[조작키 안내 — Isaac Sim 창 클릭 후 입력]\n"
        "  ↑/↓ : 앞/뒤 (±X)   ←/→ : 좌/우 (±Y)   I/K : 위/아래 (±Z)\n"
        "  J/L : 수평 회전 (Yaw)   U/O : 기울이기 (Roll)   SPACE : 리셋\n"
    )

    # ============================================================
    # 3. 메인 제어 루프
    # ============================================================
    phase = "SETTLE"  # SETTLE -> TELEOP
    phase_start_time = world.current_time
    reset_needed = False

    # 폐쇄 사슬 기준 변환 (SETTLE 종료 시 실측 포즈로 확정)
    T_L_to_F = np.eye(4)
    T_bar_to_F = np.eye(4)
    L0_dist = float(np.linalg.norm(init_F_pos - init_L_pos))

    leader_target_pos = init_L_pos.copy()
    leader_target_rot = init_L_rot.copy()
    admittance_offset = np.zeros(3)

    lin_speed = 0.22  # m/s
    rot_speed = 0.55  # rad/s
    last_wall_t = time.monotonic()
    prev_space = 0
    step_count = 0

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
            leader_target_pos = init_L_pos.copy()
            leader_target_rot = init_L_rot.copy()
            admittance_offset[:] = 0.0
            reset_needed = False
            print("[INFO] 시뮬레이션 리셋 -> 재파지 시작")
            continue

        # SPACE 키로 즉시 리셋
        space_now = pressed(K.SPACE) if window.is_focused() else 0
        if space_now and not prev_space:
            set_initial_state()
            phase = "SETTLE"
            phase_start_time = world.current_time
            leader_target_pos = init_L_pos.copy()
            leader_target_rot = init_L_rot.copy()
            admittance_offset[:] = 0.0
            print("[INFO] SPACE 리셋 -> 초기 파지 자세로 복귀")
        prev_space = space_now

        # --------------------------------------------------------
        # 단계 1: 두 로봇이 긴 물체를 감싸 쥐고 폐쇄 사슬 고정
        # --------------------------------------------------------
        if phase == "SETTLE":
            elapsed = world.current_time - phase_start_time
            prog = float(np.clip(elapsed / SETTLE_TIME, 0.0, 1.0))
            grip_cmd = GRIP_OPEN + prog * (GRIP_CLOSE - GRIP_OPEN)

            leader.apply_action(
                ArticulationAction(
                    joint_positions=np.append(INIT_ARM_RAD, grip_cmd),
                    joint_indices=l_ctrl,
                )
            )
            follower.apply_action(
                ArticulationAction(
                    joint_positions=np.append(INIT_ARM_RAD, grip_cmd),
                    joint_indices=f_ctrl,
                )
            )
            bar_rb.set_world_pose(position=init_bar_pos, orientation=BASE_QUAT_WXYZ)

            if elapsed >= SETTLE_TIME:
                q_L_now = leader.get_joint_positions()[l_arm]
                q_F_now = follower.get_joint_positions()[f_arm]
                p_L0, R_L0 = leader_solver.fk_world(q_L_now)
                p_F0, R_F0 = follower_solver.fk_world(q_F_now)
                b_pos0, b_quat0 = bar_rb.get_world_pose()
                T_L0 = make_tf(p_L0, R_L0)
                T_F0 = make_tf(p_F0, R_F0)
                T_B0 = make_tf(b_pos0, quat_wxyz_to_rot(b_quat0))

                # 폐쇄 사슬 고정 상대 변환 T_{L->F}, T_{bar->F} 기록
                T_L_to_F = inv_tf(T_L0) @ T_F0
                T_bar_to_F = inv_tf(T_B0) @ T_F0
                L0_dist = float(np.linalg.norm(p_F0 - p_L0))

                leader_target_pos = p_L0.copy()
                leader_target_rot = R_L0.copy()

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

                # 긴 물체를 Dynamic 물리로 전환 (이제 두 로봇이 공중에서 실제 하중을 지탱)
                UsdPhysics.RigidBodyAPI(bar_prim).GetKinematicEnabledAttr().Set(False)
                phase = "TELEOP"
                print(
                    f"[READY] 양쪽 파지 완료 (간격 {L0_dist:.3f} m, 모드={args.grasp_mode}). "
                    "이제 방향키로 Leader(파란 마커)를 움직여 보세요!"
                )
            continue

        # --------------------------------------------------------
        # 단계 2: 키보드로 Leader 이동 -> Follower 폐쇄 사슬 추종
        # --------------------------------------------------------
        t_solve_start = time.perf_counter()

        q_L_meas = leader.get_joint_positions()[l_arm]
        q_F_meas = follower.get_joint_positions()[f_arm]

        # 2-1. 키보드 입력으로 Leader 후보 목표 계산
        dx = dy = dz = d_yaw = d_roll = 0.0
        if window.is_focused():
            dx = (pressed(K.UP) - pressed(K.DOWN)) * lin_speed * dt
            dy = (pressed(K.LEFT) - pressed(K.RIGHT)) * lin_speed * dt
            dz = (pressed(K.I) - pressed(K.K)) * lin_speed * dt
            d_yaw = (pressed(K.J) - pressed(K.L)) * rot_speed * dt
            d_roll = (pressed(K.U) - pressed(K.O)) * rot_speed * dt

        cand_pos = leader_target_pos + np.array([dx, dy, dz])
        cand_rot = leader_target_rot
        if abs(d_yaw) > 0.0:
            cand_rot = rot_axis_angle(np.array([0.0, 0.0, 1.0]), d_yaw) @ cand_rot
        if abs(d_roll) > 0.0:
            cand_rot = rot_axis_angle(np.array([1.0, 0.0, 0.0]), d_roll) @ cand_rot

        # 2-2. 양팔 공유 작업공간(Shared Workspace) 검사 후 Leader 목표 확정
        q_L_cand, ok_L = leader_solver.ik_world(cand_pos, cand_rot, q_L_meas)
        T_F_preview = make_tf(cand_pos, cand_rot) @ T_L_to_F
        q_F_preview, ok_F = follower_solver.ik_world(
            T_F_preview[:3, 3], T_F_preview[:3, :3], q_F_meas
        )

        jump_L = np.max(np.abs(q_L_cand - q_L_meas))
        jump_F = np.max(np.abs(q_F_preview - q_F_meas))
        if ok_L and ok_F and jump_L < 0.35 and jump_F < 0.35 and cand_pos[2] > 0.12:
            leader_target_pos = cand_pos
            leader_target_rot = cand_rot
            q_L_cmd = q_L_cand
        else:
            # 작업공간 한계 도달 시 현재 안전 목표 유지
            q_L_cmd, _ = leader_solver.ik_world(leader_target_pos, leader_target_rot, q_L_meas)

        # 2-3. Follower 추종 목표 계산 (Leader의 '실제 측정 포즈' 기준 폐쇄 사슬!)
        p_L_meas, R_L_meas = leader_solver.fk_world(q_L_meas)
        T_F_kin = make_tf(p_L_meas, R_L_meas) @ T_L_to_F
        p_F_des = T_F_kin[:3, 3].copy()
        R_F_des = T_F_kin[:3, :3].copy()

        # Admittance(유연 보정) 모드: 실제 물체 위치와의 미세 오차를 스프링-댐퍼로 흡수
        bar_pos, bar_quat = bar_rb.get_world_pose()
        T_bar_meas = make_tf(bar_pos, quat_wxyz_to_rot(bar_quat))
        T_F_from_bar = T_bar_meas @ T_bar_to_F

        if args.follower_mode == "admittance":
            pos_discrepancy = T_F_from_bar[:3, 3] - p_F_des
            # 비등방성(Anisotropic) 컴플라이언스:
            # 중력 방향(Z축)은 강성 유지(0으로 차단)하여 처짐 누적(침몰)을 방지하고,
            # 수평면(X, Y)의 내부 응력 오차만 소폭 유연하게 흡수
            pos_discrepancy[2] = 0.0
            admittance_offset = 0.80 * admittance_offset + 0.12 * np.clip(
                0.30 * pos_discrepancy, -0.015, 0.015
            )
            admittance_offset[2] = 0.0
            p_F_des = p_F_des + admittance_offset

        q_F_cmd, ok_F_exec = follower_solver.ik_world(p_F_des, R_F_des, q_F_meas)
        if not ok_F_exec:
            q_F_cmd = q_F_meas

        solve_ms = (time.perf_counter() - t_solve_start) * 1000.0

        # 2-4. 두 로봇에 관절 명령 적용 (그리퍼는 계속 파지 유지)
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

        # 2-5. 정량 검증 지표 출력 (0.5초마다)
        step_count += 1
        if step_count % 30 == 0:
            p_F_meas, R_F_meas = follower_solver.fk_world(q_F_meas)
            chain_dist_err_mm = (np.linalg.norm(p_F_meas - p_L_meas) - L0_dist) * 1000.0
            bar_pos_err_mm = np.linalg.norm(T_F_from_bar[:3, 3] - p_F_meas) * 1000.0
            rot_err_deg = np.degrees(np.linalg.norm(rot_log(R_F_meas @ R_L_meas.T)))
            print(
                f"t={world.current_time:5.2f}s | "
                f"L={np.round(p_L_meas, 3)} | F={np.round(p_F_meas, 3)} | "
                f"간격오차={chain_dist_err_mm:+5.2f}mm | "
                f"물체이탈={bar_pos_err_mm:5.2f}mm | "
                f"상대각오차={rot_err_deg:4.2f}deg | "
                f"IK={solve_ms:4.2f}ms"
            )


if __name__ == "__main__":
    raise SystemExit(main())
