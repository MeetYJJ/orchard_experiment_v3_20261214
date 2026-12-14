import threading
import time

import rclpy
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from PyQt5.QtCore import QThread, pyqtSignal
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger


class TriggerServiceWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, service_name, timeout_sec=120.0, parent=None, *, service_type=Trigger, request=None):
        super().__init__(parent)
        self.service_name = str(service_name)
        self.timeout_sec = float(timeout_sec)
        self.service_type = service_type
        self.request = service_type.Request() if request is None else request
        self.response = None
        self._cancel_requested = False
        self._submitted = False
        self._dispatch_lock = threading.Lock()

    def run(self):
        node = None
        executor = None
        try:
            suffix = self.service_name.strip("/").replace("/", "_")
            node = rclpy.create_node(
                "rml63_gui_{}_{:x}".format(suffix, id(self))
            )
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            client = node.create_client(self.service_type, self.service_name)
            deadline = time.monotonic() + min(10.0, self.timeout_sec)
            while (
                rclpy.ok()
                and not self._cancel_requested
                and not client.wait_for_service(timeout_sec=0.2)
            ):
                if time.monotonic() >= deadline:
                    self.completed.emit(
                        False,
                        "服务不可用：{}".format(self.service_name),
                    )
                    return
            with self._dispatch_lock:
                future = None
                if not self._cancel_requested and rclpy.ok():
                    future = client.call_async(self.request)
                    self._submitted = True
            if future is None:
                self.completed.emit(False, "请求已取消")
                return
            deadline = time.monotonic() + self.timeout_sec
            while (
                rclpy.ok()
                and not self._cancel_requested
                and not future.done()
                and time.monotonic() < deadline
            ):
                executor.spin_once(timeout_sec=0.05)
            if self._cancel_requested:
                future.cancel()
                self.completed.emit(False, "请求已取消")
                return
            if not future.done():
                future.cancel()
                self.completed.emit(
                    False, "服务调用超时：{}".format(self.service_name)
                )
                return
            response = future.result()
            if response is None:
                self.completed.emit(False, "服务未返回响应")
                return
            self.response = response
            self.completed.emit(bool(response.success), str(response.message))
        except Exception as exc:
            self.completed.emit(False, str(exc))
        finally:
            if executor is not None and node is not None:
                executor.remove_node(node)
                executor.shutdown()
            if node is not None:
                node.destroy_node()

    def cancel(self):
        with self._dispatch_lock:
            self._cancel_requested = True

    def cancel_if_unsent(self):
        with self._dispatch_lock:
            if not self._submitted:
                self._cancel_requested = True


class ParameterServiceWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, node_name, values, parent=None):
        super().__init__(parent)
        self.node_name = str(node_name).rstrip("/")
        self.values = dict(values)
        self._cancel_requested = False

    def run(self):
        node = None
        executor = None
        try:
            suffix = self.node_name.strip("/").replace("/", "_")
            node = rclpy.create_node(
                "rml63_gui_parameter_setter_{}_{:x}".format(
                    suffix, id(self)
                )
            )
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            request = SetParametersAtomically.Request()
            request.parameters = [
                Parameter(name=name, value=value).to_parameter_msg()
                for name, value in self.values.items()
            ]
            response = self._call(node, executor, SetParametersAtomically, "set_parameters_atomically", request)
            if not response.result.successful:
                raise RuntimeError(response.result.reason or "控制节点拒绝参数")
            tcp = [parameter for parameter in request.parameters
                   if parameter.name in ("gripper_tcp_xyz_m", "gripper_tcp_rpy_deg")]
            if tcp:
                try:
                    readback = self._call(node, executor, GetParameters, "get_parameters",
                                          GetParameters.Request(names=[parameter.name for parameter in tcp]))
                except Exception as exc:
                    raise RuntimeError(f"节点已接受参数，但未能核对 TCP 回读：{exc}") from exc
                if list(readback.values) != [parameter.value for parameter in tcp]:
                    raise RuntimeError("节点接受参数后，TCP 回读与设置值不一致")
                self.completed.emit(True, "TCP 参数已应用并回读核对")
                return
            self.completed.emit(True, "参数已立即应用")
        except Exception as exc:
            self.completed.emit(False, str(exc))
        finally:
            if executor is not None and node is not None:
                executor.remove_node(node)
                executor.shutdown()
            if node is not None:
                node.destroy_node()

    def _call(self, node, executor, service_type, name, request):
        service_name = f"{self.node_name}/{name}"
        client = node.create_client(service_type, service_name)
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and not self._cancel_requested:
            if client.wait_for_service(timeout_sec=0.2):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"参数服务不可用：{service_name}")
        else:
            raise RuntimeError("参数更新已取消")
        future = client.call_async(request)
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and not self._cancel_requested and not future.done() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        if self._cancel_requested or not rclpy.ok():
            future.cancel()
            raise RuntimeError("参数更新已取消")
        if not future.done():
            future.cancel()
            raise RuntimeError(f"参数服务超时：{service_name}")
        response = future.result()
        if response is None:
            raise RuntimeError(f"参数服务未返回响应：{service_name}")
        return response

    def cancel(self):
        self._cancel_requested = True
