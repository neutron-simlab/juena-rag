"""Database waits that end at a :class:`~juena_rag.deadline.Deadline`.

Two things can hold a query up: a free connection from the pool, and PostgreSQL
itself, mostly behind another session's lock. Both limits hold for one borrowed
connection's transaction and go with it, so other users of the same pool, such as
``/v1``, keep their own behaviour.

Not covered: a server that stops answering on the network altogether. PostgreSQL
enforces the statement limit, so it has to be reachable to do so.
"""

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from psycopg import Connection
from psycopg.errors import QueryCanceled
from psycopg_pool import ConnectionPool, PoolTimeout

from juena_rag.deadline import Deadline, OutOfTime

#: PostgreSQL measures the limit on its own clock, which may run this much ahead of
#: ours, in seconds. A statement cancelled earlier was not cancelled by the limit.
_CLOCK_SLACK = 0.05


@contextmanager
def connection_until(
    pool: ConnectionPool[Any], deadline: Deadline | None
) -> Iterator[Connection[Any]]:
    """Borrow a connection, waiting for a free one only until the deadline.

    Call :func:`stop_at` before each statement run on it.

    Args:
        pool: The pool to borrow from.
        deadline: When to stop. None means the pool's own timeout.

    Raises:
        OutOfTime: If no connection is free in time, or PostgreSQL cancelled a
            statement at the deadline.
        QueryCanceled: If someone else cancelled it before then, such as an
            administrator.
    """
    if deadline is None:
        with pool.connection() as connection:
            yield connection
        return
    try:
        with pool.connection(timeout=deadline.left()) as connection:
            yield connection
    except PoolTimeout:
        raise OutOfTime("no database connection was free by the deadline") from None
    except QueryCanceled:
        if time.monotonic() < deadline.end - _CLOCK_SLACK:
            raise
        raise OutOfTime("a query was stopped at the deadline") from None


def stop_at(connection: Connection[Any], deadline: Deadline | None) -> None:
    """Have PostgreSQL cancel this transaction's next statement at the deadline.

    ``statement_timeout`` counts from the start of each statement, so it is set
    again, to the time then left, before every one. It includes waiting for locks.

    Args:
        connection: A connection from :func:`connection_until`.
        deadline: When to stop. None changes nothing.

    Raises:
        OutOfTime: If the deadline has already passed.
    """
    if deadline is not None:
        # Rounded up: 0 would mean no limit.
        milliseconds = math.ceil(deadline.left() * 1000)
        connection.execute(
            "SELECT set_config('statement_timeout', %s, true)", (str(milliseconds),)
        )
