"""When a piece of work must stop, shared by everything it may wait for.

codes-mcp gives each request one :class:`Deadline` when it arrives. Git, the
database, the embedding and the queue for a worker thread all count against it.
Standard library only.
"""

import time


class OutOfTime(Exception):
    """A piece of work ran past its :class:`Deadline` and was stopped.

    Says nothing about what it was waiting for: a clone, a database or an
    embedding service may be fine, and the work too much.
    """


class Deadline:
    """When a piece of work must stop, on the monotonic clock.

    Args:
        seconds: How long the work may take from now.
    """

    def __init__(self, seconds: float) -> None:
        self.start = time.monotonic()
        self.end = self.start + seconds

    def left(self) -> float:
        """Seconds left before the deadline.

        Raises:
            OutOfTime: If none are.
        """
        left = self.end - time.monotonic()
        if left <= 0:
            raise OutOfTime("the deadline has passed")
        return left
