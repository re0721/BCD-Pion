"""Dependency-free, wall-clock progress messages for long training runs.

This module only formats stdout. It does not schedule evaluations, change task
boundaries, inspect random generators, or modify saved experiment results.
"""

import json
import math
import statistics
import time


def _duration(seconds, *, estimate=False):
    """Format elapsed time (floor) or a remaining-time estimate (ceiling)."""
    if seconds is None or not math.isfinite(seconds):
        return "--"
    seconds = max(0.0, seconds)
    seconds = math.ceil(seconds) if estimate else math.floor(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"


def _label(value):
    value = str(value)
    # Keep normal labels compact while ensuring each message occupies one line.
    if not value or any(char.isspace() or char in '\\"' for char in value):
        return json.dumps(value, ensure_ascii=False)
    return value


def _number(value):
    if value is None:
        return "--"
    value = float(value)
    return f"{value:.3f}" if math.isfinite(value) else "--"


class TrainingProgressLogger:
    """Print task/global progress, approximate ETAs, and actual evaluation data.

    ``start_time`` and ``clock`` must use the same clock; the default clock is
    ``time.perf_counter``. SPS and ETAs use all wall-clock time since start_time,
    including initialization and evaluations already performed. They do not
    predict additional future evaluation overhead. ``warmup_steps`` suppresses
    unstable early estimates, but never suppresses a zero remaining budget.
    """

    def __init__(
        self, *, run_steps, task_steps, algorithm, experiment_id, seed,
        env_name, start_time, interval_seconds=60, warmup_steps=1,
        clock=None, printer=None,
    ):
        for name, value in (("run_steps", run_steps), ("task_steps", task_steps)):
            if not math.isfinite(value) or value <= 0 or int(value) != value:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(interval_seconds) or interval_seconds < 0:
            raise ValueError("interval_seconds must be finite and nonnegative")
        if not math.isfinite(warmup_steps) or warmup_steps < 0:
            raise ValueError("warmup_steps must be finite and nonnegative")
        if not math.isfinite(start_time):
            raise ValueError("start_time must be finite")
        self.run_steps = int(run_steps)
        self.task_steps = int(task_steps)
        self.task_count = (self.run_steps + self.task_steps - 1) // self.task_steps
        self.start_time = float(start_time)
        self.interval_seconds = float(interval_seconds)
        self.warmup_steps = warmup_steps
        self.clock = time.perf_counter if clock is None else clock
        self.printer = print if printer is None else printer
        self._last_progress_time = None
        self._last_metadata = None
        self._identity = (
            f"experiment_id={_label(experiment_id)} algorithm={_label(algorithm)} "
            f"seed={_label(seed)} env={_label(env_name)}"
        )

    def _emit(self, event, body):
        event = " ".join(str(event).split())
        self.printer(f"[{event}] {self._identity} {body}", flush=True)

    def _elapsed(self, now):
        return max(0.0, now - self.start_time)

    def _position(self, total_steps, metadata):
        total_steps = max(0, int(total_steps))
        metadata = {} if metadata is None else metadata
        task_id = metadata.get("task_id")
        if task_id is None:
            # Without explicit metadata, a boundary belongs to the completed
            # task, not the next task at step zero. Explicit IDs always win.
            task_id = max(1, (total_steps + self.task_steps - 1) // self.task_steps)
        task_id = int(task_id)
        task_name = metadata.get("task_name", f"task_{task_id}")
        outside = task_id < 1 or task_id > self.task_count
        offset = (task_id - 1) * self.task_steps
        budget = 0 if outside else min(self.task_steps, self.run_steps - offset)
        local_steps = max(0, min(budget, total_steps - offset))
        task_state = " task_state=outside_planned_sequence" if outside else ""
        fields = (
            f"task={task_id}/{self.task_count} task_name={_label(task_name)} "
            f"task_step={local_steps}/{budget} "
            f"global_step={total_steps}/{self.run_steps} "
            f"progress={100.0 * total_steps / self.run_steps:.2f}%{task_state}"
        )
        return total_steps, fields, None if outside else budget - local_steps

    def _rate(self, total_steps, elapsed):
        return total_steps / elapsed if elapsed > 0 and total_steps > 0 else None

    def _eta(self, remaining, total_steps, rate):
        if remaining is None:
            return "--"
        if remaining <= 0:
            return _duration(0)
        if total_steps < self.warmup_steps or rate is None or rate <= 0:
            return "--"
        return _duration(remaining / rate, estimate=True)

    def progress(self, total_steps, metadata, *, event="TRAIN", force=False,
                 recent_return=None, online_return_mean_5=None):
        """Print at most once per interval, except for explicit forced events."""
        now = self.clock()
        if (not force and self._last_progress_time is not None
                and now - self._last_progress_time < self.interval_seconds):
            return False
        self._last_progress_time = now
        self._last_metadata = dict(metadata) if metadata is not None else None
        total_steps, position, task_remaining = self._position(total_steps, metadata)
        elapsed = self._elapsed(now)
        rate = self._rate(total_steps, elapsed)
        body = (
            f"{position} elapsed={_duration(elapsed)} SPS={_number(rate)} "
            f"eta_task~={self._eta(task_remaining, total_steps, rate)} "
            f"eta_run~={self._eta(max(0, self.run_steps - total_steps), total_steps, rate)}"
        )
        if recent_return is not None:
            body += f" recent_episode_return={_number(recent_return)}"
        if online_return_mean_5 is not None:
            body += f" online_return_mean_5={_number(online_return_mean_5)}"
        self._emit(event, body)
        return True

    def evaluation_start(self, total_steps, metadata, *, kind, episodes):
        """Announce an evaluation without estimating its as-yet unknown cost."""
        now = self.clock()
        self._last_metadata = dict(metadata) if metadata is not None else None
        _, position, _ = self._position(total_steps, metadata)
        self._emit(
            "EVAL START",
            f"{position} kind={_label(kind)} requested_episodes={int(episodes)} "
            f"elapsed={_duration(self._elapsed(now))}",
        )
        return now

    def evaluation_end(self, total_steps, metadata, *, kind, metrics,
                       episode_returns, started_at):
        """Print actual per-episode returns, summary statistics, and duration."""
        now = self.clock()
        self._last_metadata = dict(metadata) if metadata is not None else None
        _, position, _ = self._position(total_steps, metadata)
        returns = [float(value) for value in episode_returns]
        count = len(returns)
        finite_returns = bool(returns) and all(math.isfinite(value) for value in returns)
        # Prefer the training code's summary. Fallbacks use only actual observed
        # returns and the same sample-standard-deviation convention (ddof=1).
        fallbacks = {}
        if finite_returns:
            fallbacks = {
                "mean_eval_return": statistics.mean(returns),
                "std_eval_return": statistics.stdev(returns) if count > 1 else 0.0,
                "min_eval_return": min(returns),
                "max_eval_return": max(returns),
            }
        values = {key: metrics.get(key, fallbacks.get(key)) for key in (
            "mean_eval_return", "std_eval_return", "min_eval_return", "max_eval_return"
        )}
        std = values["std_eval_return"]
        stderr = float(std) / math.sqrt(count) if count and std is not None else None
        body = (
            f"{position} kind={_label(kind)} eval_episodes={count} "
            f"return_mean={_number(values['mean_eval_return'])} "
            f"return_std={_number(std)} std_kind=sample_episode_std "
            f"return_stderr={_number(stderr)} "
            f"return_min={_number(values['min_eval_return'])} "
            f"return_max={_number(values['max_eval_return'])}"
        )
        if "mean_eval_success" in metrics:
            body += f" success_rate={_number(metrics['mean_eval_success'])}"
        body += (
            f" episode_returns=[{', '.join(_number(value) for value in returns)}] "
            f"duration={_duration(max(0.0, now - started_at))} "
            f"elapsed={_duration(self._elapsed(now))}"
        )
        self._emit("EVAL RESULT", body)

    def finish(self, total_steps):
        """Print final observed progress and total elapsed wall-clock time."""
        now = self.clock()
        total_steps, position, _ = self._position(total_steps, self._last_metadata)
        elapsed = self._elapsed(now)
        self._emit(
            "DONE",
            f"{position} elapsed={_duration(elapsed)} "
            f"SPS={_number(self._rate(total_steps, elapsed))}",
        )
