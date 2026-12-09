"""[L3 통합] 장면 객체 추가·조회·이동 + 원뿔 위치/자세 추종 및 각도 출력

실행: isaac_python L3_scene_objects_combined.py
"""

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
from isaacsim.core.api.objects import (
    DynamicCone,
    DynamicCuboid,
    FixedCuboid,
    VisualCone,
    VisualCuboid,
)
from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()

# 조명: 화면 위 Lighting 메뉴에서 "Default" 를 고른 것과 같다
omni.kit.commands.execute("SetLightingMenuModeCommand", lighting_mode="Default")

# --- 큐브 및 벽 객체 추가 ---
# 1) 떨어지는 파란 큐브 (5 cm)
world.scene.add(
    DynamicCuboid(
        prim_path="/World/Blue",
        name="blue",
        position=np.array([0.0, 0.0, 1.0]),
        scale=np.array([0.05, 0.05, 0.05]),
        size=1.0,
        color=np.array([0, 0, 1.0]),
    )
)

# 2) 움직이지 않는 회색 벽 (30 x 3 x 30 cm)
world.scene.add(
    FixedCuboid(
        prim_path="/World/Wall",
        name="wall",
        position=np.array([0.5, 0.0, 0.15]),
        scale=np.array([0.3, 0.03, 0.3]),
        size=1.0,
        color=np.array([0.5, 0.5, 0.5]),
    )
)

# 3) 보이기만 하는 빨간 타겟 큐브 (원점 둘레를 돌며 벽을 통과)
world.scene.add(
    VisualCuboid(
        prim_path="/World/Red",
        name="red_cube",
        position=np.array([0.5, 0.0, 0.15]),
        size=0.05,
        color=np.array([1.0, 0, 0]),
    )
)

# --- 원뿔 객체 추가 ---
# 4) red_cone: DynamicCone, 위치 (0.4, 0.0, 0.5), x축 60 deg 기울기, 반지름 0.05 m, 높이 0.15 m
red_cone_init_quat = euler_angles_to_quat(np.array([60.0, 0.0, 0.0]), degrees=True)
world.scene.add(
    DynamicCone(
        prim_path="/World/RedCone",
        name="red_cone",
        position=np.array([0.4, 0.0, 0.5]),
        orientation=red_cone_init_quat,
        radius=0.05,
        height=0.15,
        color=np.array([1.0, 0.0, 0.0]),
    )
)

# 5) yellow_cone: VisualCone, 위치 (0.4, 0.0, 0.8), 동일 크기, 노란색
world.scene.add(
    VisualCone(
        prim_path="/World/YellowCone",
        name="yellow_cone",
        position=np.array([0.4, 0.0, 0.8]),
        radius=0.05,
        height=0.15,
        color=np.array([1.0, 1.0, 0.0]),
    )
)

world.reset()

# 이름으로 객체 조회
blue = world.scene.get_object("blue")
red_cube = world.scene.get_object("red_cube")
red_cone = world.scene.get_object("red_cone")
yellow_cone = world.scene.get_object("yellow_cone")

# ============================================================
# 3. 메인 루프 (창이 열려 있는 동안 한 프레임씩 진행)
# ============================================================
frame = 0
while simulation_app.is_running():
    world.step(render=True)
    frame += 1

    # 1) 빨간 큐브 타원 궤도 이동 및 z축 회전
    angle = frame / 120.0  # 120 프레임(2초)에 1 rad
    yaw = np.degrees(angle)
    red_cube.set_world_pose(
        position=np.array([0.5 * np.cos(angle), 0.25 * np.sin(angle), 0.15]),
        orientation=euler_angles_to_quat(np.array([0, 0, yaw]), degrees=True),
    )

    # 2) 매 프레임 yellow_cone이 red_cone보다 0.3 m 위에서 같은 자세를 추종
    red_cone_pos, red_cone_quat = red_cone.get_world_pose()
    yellow_cone_pos = red_cone_pos + np.array([0.0, 0.0, 0.3])
    yellow_cone.set_world_pose(position=yellow_cone_pos, orientation=red_cone_quat)

    # 3) 주기적 상태 출력
    if frame % 60 == 0 and frame <= 300:
        blue_pos = blue.get_world_pose()[0]
        red_cube_pos, red_cube_quat = red_cube.get_world_pose()
        red_cube_angles = quat_to_euler_angles(red_cube_quat, degrees=True)
        print(
            f"{frame} 프레임 | blue {np.round(blue_pos, 3)} | "
            f"red_cube {np.round(red_cube_pos, 3)}, 각도(deg) {np.round(red_cube_angles, 1)}"
        )

    if frame % 60 == 0:
        red_cone_angles = quat_to_euler_angles(red_cone_quat, degrees=True)
        print(
            f"{frame} 프레임 | red_cone 위치 {np.round(red_cone_pos, 3)} | "
            f"각도(deg) {np.round(red_cone_angles, 1)}"
        )

# ============================================================
# 4. 종료
# ============================================================
simulation_app.close()


#wnwnwwnwnnw