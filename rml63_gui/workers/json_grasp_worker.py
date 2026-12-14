from threading import Event, Lock

from PyQt5.QtCore import QThread, pyqtSignal

from simulation.mujoco.moveit.probe_realman_json import REPORT_DIR, run_probe


class JsonGraspWorker(QThread):
    completed = pyqtSignal(object)
    report_path = REPORT_DIR / "realman_json_reachability.json"

    def __init__(self, apple_id, captured_after, parent=None):
        super().__init__(parent)
        self.apple_id = apple_id
        self.captured_after = captured_after
        self.cancelled = Event()
        self.dispatch_lock = Lock()

    def cancel(self):
        with self.dispatch_lock:
            self.cancelled.set()

    def dispatch(self, client, request):
        with self.dispatch_lock:
            if self.cancelled.is_set():
                raise RuntimeError("JSON request cancelled before dispatch")
            return client.call_async(request)

    def run(self):
        try:
            report = run_probe(self.report_path, apple_id=self.apple_id, captured_after=self.captured_after,
                               dispatch=self.dispatch, cancelled=self.cancelled.is_set)
        except Exception as exc:
            report = dict(status="ERROR", reason=str(exc))
        self.completed.emit(report)
