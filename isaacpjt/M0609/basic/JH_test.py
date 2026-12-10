"""[방향키 연습] Galbot G1 모델 움직이기

실행: isaac_python isaacpjt/M0609/basic/JH_test.py
기본 모델: 프로젝트 안, 프로젝트 옆, 홈 폴더의 galbot-usds/G1/Galbot_G1.usda
다른 모델 경로 사용: 위 명령 끝에 --usd /경로/g1.usd 추가
"""

import argparse
import sys
import time
import traceback
from pathlib import Path


def update_speed(speed, direction, acceleration, max_speed, dt):
    # 키를 떼면 멈추고, 반대 방향을 누르면 0부터 다시 가속한다.
    if direction == 0:
        return 0.0
    if speed * direction < 0:
        speed = 0.0
    return direction * min(abs(speed) + acceleration * dt, max_speed)


# ============================================================
# 1. 앱 시작 (Isaac 모듈보다 먼저)
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Galbot G1 방향키 연습")
    parser.add_argument("--usd", help="Galbot G1 USD 경로")
    args = parser.parse_args()

    # Isaac Sim 5.1 기본 에셋에는 Galbot G1이 없어 로컬 모델을 사용한다.
    usd_path = args.usd
    if usd_path is None:
        project_dir = Path(__file__).resolve().parents[3]
        model_file = "galbot-usds/G1/Galbot_G1.usda"
        model_paths = [
            project_dir / model_file,
            project_dir.parent / model_file,
            Path.home() / model_file,
        ]
        for model_path in model_paths:
            if model_path.is_file():
                usd_path = str(model_path)
                break
        if usd_path is None:
            checked_paths = "\n".join(str(path) for path in model_paths)
            parser.error(
                "Galbot G1 모델이 없습니다. 확인한 경로:\n"
                f"{checked_paths}\n"
                "--usd로 Galbot_G1.usda의 실제 경로를 지정하세요."
            )

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": False})
    try:
        run(simulation_app, usd_path)
    except Exception:
        # Isaac Sim 종료 전에 오류를 터미널에 남긴다.
        traceback.print_exc()
        sys.stderr.flush()
        return 1
    finally:
        simulation_app.close()
    return 0


def run(simulation_app, usd_path):
    # ============================================================
    # 2. 바닥, 조명, Galbot G1 불러오기
    # ============================================================
    import carb.input
    import omni.appwindow
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    if not Sdf.Layer.FindOrOpen(usd_path):
        raise RuntimeError(f"Galbot G1 USD를 열 수 없습니다. --usd를 확인하세요: {usd_path}")

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    stage = omni.usd.get_context().get_stage()

    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(800.0)
    set_camera_view(eye=[4.0, 4.0, 3.0], target=[0.0, 0.0, 0.8])

    # 로봇을 감싸는 부모 Xform의 위치와 자세를 바꾼다.
    motion = UsdGeom.Xform.Define(stage, "/World/GalbotMotion")
    move_x = motion.AddTranslateOp()
    turn_z = motion.AddRotateZOp()
    model = stage.DefinePrim("/World/GalbotMotion/Galbot_G1")
    model.GetReferences().AddReference(usd_path)
    # 로봇 USD에 부모 변환을 무시하는 설정이 있어도 함께 움직이게 한다.
    UsdGeom.Xformable(model).SetResetXformStack(False)

    # ============================================================
    # 3. 방향키 설정과 최대 속도
    # ============================================================
    window = omni.appwindow.get_default_app_window()
    keyboard = window.get_keyboard()
    input_interface = carb.input.acquire_input_interface()
    keys = carb.input.KeyboardInput

    def is_pressed(key):
        return int(input_interface.get_keyboard_value(keyboard, key) > 0.0)

    max_speed = 1.0            # 최대 이동 속도 (m/s)
    acceleration = 0.8         # 이동 가속도 (m/s²)
    max_turn_speed = 90.0      # 최대 회전 속도 (도/s)
    turn_acceleration = 120.0  # 회전 가속도 (도/s²)

    x = 0.0
    yaw = 0.0
    speed = 0.0
    turn_speed = 0.0
    last_time = time.monotonic()

    # ============================================================
    # 4. 메인 루프 (기본 정지 상태에서 화면만 갱신)
    # ============================================================
    while simulation_app.is_running():
        now = time.monotonic()
        # 화면이 잠깐 멈췄다가 돌아올 때 한 번에 크게 움직이지 않게 한다.
        dt = min(now - last_time, 0.05)
        last_time = now

        move_direction = 0
        turn_direction = 0
        if window.is_focused():
            # ↑: 월드 +X, ↓: 월드 -X, ←/→: 제자리에서 왼쪽/오른쪽 회전
            move_direction = is_pressed(keys.UP) - is_pressed(keys.DOWN)
            turn_direction = is_pressed(keys.LEFT) - is_pressed(keys.RIGHT)

        speed = update_speed(speed, move_direction, acceleration, max_speed, dt)
        turn_speed = update_speed(
            turn_speed, turn_direction, turn_acceleration, max_turn_speed, dt
        )

        if speed != 0.0:
            x += speed * dt
            move_x.Set(Gf.Vec3d(x, 0.0, 0.0))
        if turn_speed != 0.0:
            yaw = (yaw + turn_speed * dt) % 360.0
            turn_z.Set(yaw)

        simulation_app.update()


if __name__ == "__main__":
    raise SystemExit(main())
