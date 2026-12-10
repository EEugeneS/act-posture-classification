"""Publish one immutable TensorBoard event file per checkpointed epoch."""

import json
import math
import os
import time
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile

from ray.train.v2.api.callback import UserCallback

RECORD_NAME = "tensorboard_metrics.json"


def stage_metrics(directory, epoch, metrics):
    values = {
        name: float(value) for name, value in metrics.items()
        if type(value) is not bool and isinstance(value, Real) and math.isfinite(value)
    }
    record = {"epoch": epoch, "wall_time": time.time(), "metrics": values}
    (directory / RECORD_NAME).write_text(json.dumps(record, allow_nan=False))


def publish_metrics(directory, checkpoint_dir):
    source = checkpoint_dir / RECORD_NAME
    if not source.is_file():
        return
    record = json.loads(source.read_text())
    epoch = record["epoch"]
    target = directory / f"events.out.tfevents.{epoch:012d}"
    if target.exists():
        return

    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    directory.mkdir(parents=True, exist_ok=True)
    values = [Summary.Value(tag=name, simple_value=value)
              for name, value in record["metrics"].items()]
    now = record["wall_time"]
    header = Event(wall_time=now, file_version="brain.Event:2")
    event = Event(wall_time=now, step=epoch, summary=Summary(value=values))
    with NamedTemporaryFile(dir=directory, prefix=".epoch-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            writer = RecordWriter(stream)
            writer.write(header.SerializeToString())
            writer.write(event.SerializeToString())
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
            # The final name becomes visible only when the file is complete.
            # Publishing again after a retry leaves the committed event in place.
            try:
                os.link(pending, target)
            except FileExistsError:
                pass
        finally:
            pending.unlink(missing_ok=True)


class EpochEvents(UserCallback):
    def __init__(self, directory):
        self.directory = directory

    def after_report(self, run_context, metrics, checkpoint):
        if checkpoint is not None:
            with checkpoint.as_directory() as path:
                publish_metrics(self.directory, Path(path))
