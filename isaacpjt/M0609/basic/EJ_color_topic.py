#!/usr/bin/env python3
"""
PC B (노트북) — /rgb 영상에서 큐브 색을 판별해 /color_id 발행. 빌드 없이 단독 실행.

    ros_set                                  # 또는 source /opt/ros/jazzy/setup.bash
    python3 color_detector.py                # 기본
    python3 color_detector.py --show         # OpenCV 창으로 판별 화면 보기 (HSV 튜닝용)

발행: /color_id  std_msgs/Int32   0 = none, 1 = blue, 2 = green   (10 Hz)
구독: /rgb       sensor_msgs/Image (Isaac Sim 손목 카메라)
      /sorter_state std_msgs/String (Isaac FSM 상태, 로그용)

필요 패키지: sudo apt install -y python3-opencv python3-numpy   (Jazzy 기본 설치에 보통 포함)
"""
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String

# ============================================================
# 토픽 인터페이스 — Isaac 쪽 EJ_color_cube_pick.py 와 값이 같아야 한다
# ============================================================
TOPIC_RGB = "/rgb"
TOPIC_COLOR_ID = "/color_id"
TOPIC_SORTER_STATE = "/sorter_state"

COLOR_NONE, COLOR_BLUE, COLOR_GREEN = 0, 1, 2
COLOR_NAMES = {COLOR_NONE: "none", COLOR_BLUE: "blue", COLOR_GREEN: "green"}

PUBLISH_HZ = 10.0

# OpenCV HSV 범위: H 0~179, S 0~255, V 0~255
HSV_RANGES = {
    COLOR_BLUE: ((100, 120, 50), (130, 255, 255)),
    COLOR_GREEN: ((40, 120, 50), (85, 255, 255)),
}
DRAW_BGR = {COLOR_BLUE: (255, 0, 0), COLOR_GREEN: (0, 200, 0), COLOR_NONE: (128, 128, 128)}


# ============================================================
# 영상 처리 (ROS 와 무관한 순수 함수)
# ============================================================
def image_msg_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image → BGR ndarray (cv_bridge 없이)"""
    enc = msg.encoding.lower()
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(enc)
    if ch is None:
        raise ValueError(f"지원하지 않는 encoding: {msg.encoding}")
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    img = buf.reshape(msg.height, msg.step)[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    conv = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR, "bgra8": cv2.COLOR_BGRA2BGR}
    return cv2.cvtColor(img, conv[enc]) if enc in conv else img.copy()


def classify(bgr, roi_ratio=0.6, min_area_ratio=0.02):
    """가운데 ROI 안 색별 픽셀 비율 → (색 코드, {색: 비율}, ROI 좌표, {색: 마스크})"""
    h, w = bgr.shape[:2]
    rh, rw = int(h * roi_ratio), int(w * roi_ratio)
    y0, x0 = (h - rh) // 2, (w - rw) // 2
    hsv = cv2.cvtColor(bgr[y0:y0 + rh, x0:x0 + rw], cv2.COLOR_BGR2HSV)
    total = float(rh * rw)
    ratios, masks = {}, {}
    for cid, (lo, hi) in HSV_RANGES.items():
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        ratios[cid], masks[cid] = cv2.countNonZero(m) / total, m
    best = max(ratios, key=ratios.get)
    cid = best if ratios[best] >= min_area_ratio else COLOR_NONE
    return cid, ratios, (x0, y0, rw, rh), masks


# ============================================================
# ROS2 노드
# ============================================================
class ColorDetector(Node):
    def __init__(self, show=False):
        super().__init__("m0609_color_detector")
        self.declare_parameter("roi_ratio", 0.6)        # 화면 가운데 몇 % 만 볼지
        self.declare_parameter("min_area_ratio", 0.02)  # ROI 대비 최소 색 면적
        self.declare_parameter("stable_frames", 3)      # 같은 판정이 연속 몇 프레임이면 확정
        self.declare_parameter("image_timeout", 1.0)    # 이 시간(s) 영상 없으면 none

        self.create_subscription(Image, TOPIC_RGB, self.on_image, qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_SORTER_STATE, self.on_state, 10)
        self.pub = self.create_publisher(Int32, TOPIC_COLOR_ID, 10)
        self.create_timer(1.0 / PUBLISH_HZ, self.publish_result)
        self.create_timer(3.0, self.health_check)

        self.show = show
        self.candidate, self.count, self.confirmed = COLOR_NONE, 0, COLOR_NONE
        self.last_image_time = None
        self.image_count = 0
        self.sorter_state = "-"
        self.get_logger().info(f"구독 {TOPIC_RGB} → 발행 {TOPIC_COLOR_ID} ({PUBLISH_HZ:.0f} Hz)"
                               f"{' | 화면 표시' if show else ''}")

    def on_image(self, msg: Image):
        try:
            bgr = image_msg_to_bgr(msg)
        except ValueError as e:
            self.get_logger().warn(str(e), throttle_duration_sec=5.0)
            return
        p = self.get_parameter
        cid, ratios, roi, masks = classify(bgr, p("roi_ratio").value, p("min_area_ratio").value)

        if cid == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = cid, 1
        if self.count >= p("stable_frames").value and cid != self.confirmed:
            self.confirmed = cid
            self.get_logger().info(
                f"색상 확정: {COLOR_NAMES[cid]} ({cid}) | blue {ratios[COLOR_BLUE]:.3f} "
                f"green {ratios[COLOR_GREEN]:.3f} | PC A 상태 {self.sorter_state}")

        if self.image_count == 0:
            self.get_logger().info(f"첫 영상 수신: {msg.width}×{msg.height} {msg.encoding}")
        self.image_count += 1
        self.last_image_time = self.get_clock().now()

        if self.show:
            self.draw(bgr, cid, ratios, roi, masks)

    def draw(self, bgr, cid, ratios, roi, masks):
        x0, y0, rw, rh = roi
        vis = bgr.copy()
        cv2.rectangle(vis, (x0, y0), (x0 + rw, y0 + rh), DRAW_BGR[cid], 2)
        cv2.putText(vis, f"{COLOR_NAMES[cid]}  B {ratios[COLOR_BLUE]:.2f}  G {ratios[COLOR_GREEN]:.2f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, DRAW_BGR[cid], 2)
        mask_vis = np.zeros((rh, rw, 3), np.uint8)
        mask_vis[masks[COLOR_BLUE] > 0] = DRAW_BGR[COLOR_BLUE]
        mask_vis[masks[COLOR_GREEN] > 0] = DRAW_BGR[COLOR_GREEN]
        H = vis.shape[0]
        mask_vis = cv2.resize(mask_vis, (rw * H // rh, H), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("color_detector  (q: 창 닫기)", np.hstack([vis, mask_vis]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self.show = False
            cv2.destroyAllWindows()

    def on_state(self, msg: String):
        if msg.data != self.sorter_state:
            self.get_logger().info(f"PC A 상태: {self.sorter_state} → {msg.data}")
            self.sorter_state = msg.data

    def publish_result(self):
        timeout = self.get_parameter("image_timeout").value
        stale = self.last_image_time is None or \
            (self.get_clock().now() - self.last_image_time).nanoseconds * 1e-9 > timeout
        if stale and self.confirmed != COLOR_NONE:
            self.get_logger().warn(f"{TOPIC_RGB} 끊김 → none")
            self.confirmed = COLOR_NONE
        self.pub.publish(Int32(data=int(self.confirmed)))

    def health_check(self):
        if self.image_count == 0:
            self.get_logger().warn(
                f"아직 {TOPIC_RGB} 수신 없음 → Isaac Play 상태? 두 PC ROS_DOMAIN_ID 같음? "
                "fastdds_whitelist.xml 에 상대 IP 있음? (ros2 topic list 로 확인)")


def main():
    argv = remove_ros_args(sys.argv)
    rclpy.init(args=sys.argv)
    node = ColorDetector(show="--show" in argv)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()