"""ROS 2 worker for JH_SY_Mission.py, run by system Python."""
import base64
import json
import queue
import sys
from datetime import datetime
from pathlib import Path
from threading import Thread

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import Int32

RGB_TOPIC = "/rgb"
BAG_ROOT = Path(__file__).resolve().parents[3] / "bags"
COLOR_NAMES = {1: "blue", 2: "green"}


def save_bag(image, timestamp, color):
    import rosbag2_py
    from rclpy.serialization import serialize_message

    BAG_ROOT.mkdir(parents=True, exist_ok=True)
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = BAG_ROOT / f"color_sort_{COLOR_NAMES[color]}_{suffix}"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    try:
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=0, name=RGB_TOPIC, type="sensor_msgs/msg/Image", serialization_format="cdr",
        ))
        writer.write(RGB_TOPIC, serialize_message(image), timestamp)
    finally:
        writer.close()
    return path


def main():
    rclpy.init()
    node = rclpy.create_node("color_sort_mission")
    publisher = node.create_publisher(
        Image, RGB_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    subscription = node.create_subscription(
        Int32, "/color_id", lambda msg: print(f"color {msg.data}", flush=True), 10,
    )
    incoming = queue.SimpleQueue()

    def read_commands():
        for line in sys.stdin:
            incoming.put(line)
        incoming.put(None)

    Thread(target=read_commands, daemon=True).start()
    print("ready", flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            try:
                line = incoming.get_nowait()
            except queue.Empty:
                continue
            if line is None:
                break
            data = json.loads(line)
            now = node.get_clock().now()
            image = Image(
                height=data["height"], width=data["width"], encoding="rgb8",
                step=data["width"] * 3, data=base64.b64decode(data["rgb"]),
            )
            image.header.stamp = now.to_msg()
            image.header.frame_id = "pregrasp_camera_optical"
            if data["bag_color"] is not None:
                path = save_bag(image, now.nanoseconds, data["bag_color"])
                print(f"bag {path}", flush=True)
            publisher.publish(image)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
