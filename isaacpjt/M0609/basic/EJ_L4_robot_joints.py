"""[L4 예제] M0609 로봇 불러오기와 관절 제어

실행: isaac_python L4_robot_joints.py
"""

from pathlib import Path

# ============================================================
# 1. 앱 시작 (Isaac 모듈보다 먼저)
# ============================================================
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# ============================================================
# 2. Isaac 모듈 import (앱을 켠 뒤에)
# ============================================================
import numpy as np
import omni.kit.commands
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction

ROBOT_USD = Path(__file__).resolve().parents[1] / "robot" / "m0609_rg2_d455.usd"  # isaacpjt/M0609/robot

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
# 조명: 화면 위 Lighting 메뉴에서 "Default" 를 고른 것과 같다
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

# (가) 로봇 USD 참조: 파일의 기본 prim(로봇)을 /World/m0609_rg2_d455 에 넣는다
add_reference_to_stage(usd_path=str(ROBOT_USD), prim_path="/World/m0609_rg2_d455")
robot = world.scene.add(SingleArticulation(prim_path="/World/m0609_rg2_d455", name="m0609"))
world.reset()  # reset 후에 관절 정보를 읽을 수 있다

# (나) 관절 정보
print("관절 개수:", robot.num_dof)
for index, name in enumerate(robot.dof_names):
    print(f"  {index:2d} {name}")
arm = [robot.get_dof_index(f"joint_{i}") for i in range(1, 7)]
finger = robot.get_dof_index("finger_joint")
print("arm (팔 관절 6개가 관절 배열의 몇 번째인지):", arm)
print("finger (그리퍼가 관절 배열의 몇 번째인지):", finger)

# ------------------------------------------------------------
# 설정값
# ------------------------------------------------------------
HOME_DEG = [0, 0, 90, 0, 90, 0]  # 홈 자세 (joint_1 = 0 deg)
GRIP_OPEN = 0.0                  # 그리퍼 열기 (rad)
GRIP_CLOSE = 0.9                 # 그리퍼 닫기 (rad)
TOLERANCE_DEG = 1.0              # 목표와 이만큼 이내면 "도착"으로 본다
START_FRAME = 100                # 이 프레임부터 왕복 시작 (그 전에는 홈 자세로 대기)

# 왕복할 두 목표: (joint_1 각도 deg, 그리퍼 rad)
WAYPOINTS = [
    (-45.0, GRIP_CLOSE),  # 왼쪽으로 갈 때 그리퍼 닫기
    (45.0, GRIP_OPEN),    # 오른쪽으로 갈 때 그리퍼 열기
]

# # (다) 순간이동: joint_1 45 deg, 그리퍼 열기
# start = np.zeros(robot.num_dof)
# start[arm] = np.radians([45, 0, 90, 0, 90, 0])  # 팔
# start[finger] = 0.0                             # 그리퍼 열기 (0.0 rad)
# print("순간이동 명령 start (관절 12개, rad):", np.round(start, 3).tolist())
# robot.set_joint_positions(start)
# q = robot.get_joint_positions()
# print(f"순간이동 후 | joint_1 {np.degrees(q[arm[0]]):6.1f} deg | 그리퍼 {abs(q[finger]):.2f} rad")

# ------------------------------------------------------------
# 홈 자세로 순간이동
# ------------------------------------------------------------
home = np.zeros(robot.num_dof)
home[arm] = np.radians(HOME_DEG)
home[finger] = GRIP_OPEN
robot.set_joint_positions(home)
# 순간이동만 하면 모터 목표는 이전 값(0)으로 남아 있어 자세가 무너질 수 있다 → 모터 목표도 홈으로 맞춘다
robot.apply_action(ArticulationAction(joint_positions=home))


def send_target(joint1_deg, grip):
    """joint_1 과 그리퍼 목표만 바꿔서 모터 목표를 보낸다 (나머지 관절은 홈 자세 유지)."""
    target = home.copy()
    target[arm[0]] = np.radians(joint1_deg)
    target[finger] = grip
    robot.apply_action(ArticulationAction(joint_positions=target))


# ============================================================
# 3. 메인 루프 (창이 열려 있는 동안 한 프레임씩 진행)
# ============================================================
# MOVE_FRAME = 100  # 이 프레임에 모터 목표를 보낸다 (그 전까지는 순간이동한 자세 그대로)
# END_FRAME = 150  # 이 프레임까지 출력한다 (joint_1 이 -45 deg 에 도착하는 데 약 37 프레임 걸림)

frame = 0

wp_index = 0      # 지금 향하고 있는 목표 번호 (WAYPOINTS 의 인덱스)
moving = False    # 목표를 보내고 이동 중인지

while simulation_app.is_running():
    world.step(render=True)
    frame += 1
    # if frame == MOVE_FRAME:  # (라) 모터 목표: joint_1 -45 deg, 그리퍼 닫기
    #     target = start.copy()
    #     target[arm] = np.radians([-45, 0, 90, 0, 90, 0])  # 팔
    #     target[finger] = 0.9                              # 그리퍼 닫기 (0.9 rad)
    #     print("모터 목표 명령 target (관절 12개, rad):", np.round(target, 3).tolist())
    #     robot.apply_action(ArticulationAction(joint_positions=target))
    # if MOVE_FRAME <= frame <= END_FRAME:  # 목표를 보낸 뒤 매 프레임 출력
    #     q = robot.get_joint_positions()
    #     print(f"{frame} 프레임 | joint_1 {np.degrees(q[arm[0]]):6.1f} deg | 그리퍼 {abs(q[finger]):.2f} rad")

    if frame < START_FRAME:
        continue

    goal_deg, goal_grip = WAYPOINTS[wp_index]

    # (가) 아직 출발 전이면 현재 목표를 한 번 보낸다
    if not moving:
        send_target(goal_deg, goal_grip)
        moving = True
        continue

    # (나) 도착 판정: joint_1 이 목표 각도와 TOLERANCE_DEG 이내인가?
    q = robot.get_joint_positions()
    joint1_deg = np.degrees(q[arm[0]])
    if abs(joint1_deg - goal_deg) < TOLERANCE_DEG:
        print(f"{frame} 프레임 | joint_1 {joint1_deg:6.1f} deg, {goal_deg:.0f} deg 도착")
        # (다) 도착 확인 후 반대쪽 목표로 전환 → 다음 프레임에 출발
        wp_index = (wp_index + 1) % len(WAYPOINTS)
        moving = False


# ============================================================
# 4. 종료
# ============================================================
simulation_app.close()
