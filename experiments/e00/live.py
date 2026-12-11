"""Unbuffered run logs, metrics, and TensorBoard scalars."""
import json
import threading
import time
from datetime import datetime


class Live:
    def __init__(self, directory, *, heartbeat_s=12):
        self.directory = directory
        self.start = self.last = time.monotonic()
        self.stage = "START"
        self.operation = "initialization"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.log = (directory / "train.log").open("a", encoding="utf-8", buffering=1)
        self.metrics = (directory / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)
        self.writer = None
        self.heartbeat_s = heartbeat_s
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.thread.start()

    def enable_tensorboard(self):
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        self.writer = EventFileWriter(str(self.directory / "tb"), flush_secs=5)

    def phase(self, stage, operation):
        self.stage, self.operation = stage, operation
        self.emit("START", operation)

    def emit(self, event, message="", *, step=None, scalars=None, **details):
        with self.lock:
            now = time.monotonic()
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            line = f"[{stamp}] {self.stage} {event} | {message} | elapsed={now-self.start:.1f}s"
            print(line, flush=True)
            print(line, file=self.log, flush=True)
            self.metrics.write(json.dumps(dict(time=stamp, elapsed_s=now-self.start,
                stage=self.stage, event=event, message=message, step=step,
                scalars=scalars, **details), allow_nan=False) + "\n")
            if self.writer is not None and scalars:
                from tensorboard.compat.proto.event_pb2 import Event
                from tensorboard.compat.proto.summary_pb2 import Summary
                summary = Summary(value=[Summary.Value(tag=label, simple_value=value)
                                         for label, value in scalars.items()])
                self.writer.add_event(Event(wall_time=time.time(), step=step, summary=summary))
                self.writer.flush()
            if event != "HEARTBEAT":
                self.last = time.monotonic()

    def heartbeat(self):
        while not self.stop.wait(1):
            delay = time.monotonic()-self.last
            if delay >= self.heartbeat_s:
                self.emit("HEARTBEAT", f"{self.operation}; last progress {delay:.0f}s ago")
                self.stop.wait(self.heartbeat_s - 1)

    def close(self):
        self.stop.set()
        self.thread.join()
        if self.writer:
            self.writer.close()
        self.metrics.close()
        self.log.close()
