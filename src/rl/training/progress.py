"""Small terminal display; no extra dependencies or model evaluations."""

import sys
import time
from typing import Self


def duration(seconds: float | None) -> str:
    """Format an elapsed time or ETA as hours:minutes:seconds."""
    if seconds is None:
        return "--:--:--"
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class TrainingProgress:
    """Update one terminal line, or print occasional lines when output is redirected."""

    def __init__(
        self,
        total: int,
        completed: int,
        enabled: bool,
        elapsed: float = 0.0,
        checkpoint_iteration: int | None = None,
    ) -> None:
        self.total, self.initial, self.completed = total, completed, completed
        self.enabled = enabled
        self.offset = elapsed
        self.started = time.perf_counter()
        self.checkpoint_iteration = checkpoint_iteration
        self.metrics = None
        self.stream = sys.stderr
        self.tty = self.stream.isatty()

    @property
    def elapsed_seconds(self) -> float:
        return self.offset + time.perf_counter() - self.started

    def __enter__(self) -> Self:
        self.render()
        return self

    def update(self, completed: int, metrics: dict, checkpoint_iteration: int | None) -> None:
        """Show current progress without consuming random draws or changing the policy."""
        saved = checkpoint_iteration != self.checkpoint_iteration
        self.completed, self.metrics, self.checkpoint_iteration = completed, metrics, checkpoint_iteration
        if self.tty or saved or completed % 10 == 0 or completed == self.total:
            self.render()

    def render(self) -> None:
        if not self.enabled:
            return
        session = time.perf_counter() - self.started
        count = self.completed - self.initial
        rate = session / count if count else None
        eta = (self.total - self.completed) * rate if rate is not None else None
        if self.completed == self.total:
            eta = 0.0
        fraction = self.completed / self.total
        filled = int(10 * fraction)
        speed = f"{rate:.2f}s/it" if rate is not None else "--s/it"
        line = (
            f"PPO [{'#' * filled}{'-' * (10 - filled)}] {self.completed}/{self.total} "
            f"({100 * fraction:.1f}%) | elapsed {duration(self.offset + session)} "
            f"| ETA {duration(eta)} | {speed}"
        )
        if self.metrics is not None:
            line += f" | reward {self.metrics['mean_reward']:.4g} | loss {self.metrics['loss']:.4g}"
        saved = "-" if self.checkpoint_iteration is None else str(self.checkpoint_iteration)
        line += f" | saved {saved}"
        self.stream.write(("\r\033[K" if self.tty else "") + line + ("" if self.tty else "\n"))
        self.stream.flush()

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.enabled and self.tty:
            self.stream.write("\n")
            self.stream.flush()
        if self.enabled and exc_type is not None:
            saved = self.checkpoint_iteration
            print(
                (
                    f"Training interrupted; latest checkpoint iteration: {saved}. "
                    "Resume the same run with --resume."
                )
                if saved is not None
                else "Training interrupted; no checkpoint was configured.",
                file=self.stream,
                flush=True,
            )
