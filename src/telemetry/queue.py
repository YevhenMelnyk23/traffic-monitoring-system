import os
import queue
import threading
import time
import uuid

from .store import EventStore


class WatchdogSupervisor:
    def __init__(self, name, step, interval=0.2):
        self.step, self.interval = step, interval
        self.stop = threading.Event()
        self.restarts, self.last_error = 0, None
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self):
        delay = self.interval
        while not self.stop.is_set():
            try:
                busy = self.step()
                self.last_error = None
                delay = self.interval
                if not busy:
                    self.stop.wait(delay)
            except Exception as exc:
                self.restarts += 1
                self.last_error = type(exc).__name__
                self.stop.wait(delay)
                delay = min(delay * 2, 10)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)


class TelemetryQueue:
    """Producer touches RAM only. The supervised writer retains a failed batch for retry."""

    def __init__(self, path=None, capacity=4096, relay=True):
        self.store = EventStore(path) if path is not None else EventStore()
        self.buffer = queue.Queue(maxsize=capacity)
        self.batch = []
        self.dropped = 0
        self.writer = WatchdogSupervisor("sqlite-outbox", self._persist, 0.03)
        self.agent = self.sender = None
        if (
            relay
            and not os.getenv("TRAFFIC_EXTERNAL_AGENT")
            and (os.getenv("REDIS_URL") or os.getenv("MQTT_HOST"))
        ):
            from .agent import RelayAgent

            self.agent = RelayAgent(self.store)
            self.sender = WatchdogSupervisor("mqtt-relay", self.agent.step, 0.4)

    def emit(self, kind, **fields):
        event = dict(fields, kind=kind, uuid=str(uuid.uuid4()), occurred=time.time())
        try:
            self.buffer.put_nowait(event)
        except queue.Full:
            self.dropped += 1
            return None
        return event["uuid"]

    def _persist(self):
        if not self.batch:
            for _ in range(128):
                try:
                    self.batch.append(self.buffer.get_nowait())
                except queue.Empty:
                    break
        if not self.batch:
            return False
        self.store.put(self.batch)
        for _ in self.batch:
            self.buffer.task_done()
        self.batch.clear()
        return True

    def close(self):
        self.writer.close()
        while self._persist():
            pass
        if self.sender:
            self.sender.close()
            self.agent.close()
