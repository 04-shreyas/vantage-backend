import queue
import threading

_streams: dict = {}
_lock = threading.Lock()


def create_stream(report_id: str):
    with _lock:
        _streams[report_id] = queue.Queue()


def push_update(report_id: str, message: str):
    with _lock:
        q = _streams.get(report_id)
    if q:
        q.put(message)


def get_stream(report_id: str):
    with _lock:
        return _streams.get(report_id)


def close_stream(report_id: str, final_message: str = "complete"):
    push_update(report_id, final_message)
    with _lock:
        _streams.pop(report_id, None)