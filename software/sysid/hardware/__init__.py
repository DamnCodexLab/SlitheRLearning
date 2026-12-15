"""PC <-> robot I/O: serial bridge to the sysid_bridge firmware, camera recording, run supervisor."""
from .camera import Arena, CameraRecorder
from .serial_bridge import HardwareConfig, HardwareRobot, SerialBridge
