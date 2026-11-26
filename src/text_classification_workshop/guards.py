"""TODO guards: an unfinished exercise prints a note and the notebook continues with a reference value.

This is what keeps "Run all" working for every participant, whatever state their TODOs are in.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

_NOTED_TODO_IDS: set[str] = set()


def is_unfilled(value: Any) -> bool:  # noqa: ANN401 - any value a participant may write
    return value is None or value is Ellipsis


def need[T](value: T | None, todo_id: str, fallback: T | Callable[[], T]) -> T:
    """Value TODOs: a value left as `...` (or None) prints a note and continues with a placeholder value.

    Returns:
        `value`, or the fallback (called if it is callable).
    """
    if is_unfilled(value):
        print(f"[TODO {todo_id} not filled in] continuing with a placeholder so that 'Run all' keeps going")
        return fallback() if callable(fallback) else fallback  # ty: ignore[invalid-return-type]
    return value  # ty: ignore[invalid-return-type]


def todo[**P, R](todo_id: str, fn: Callable[P, R], ref: Callable[P, R]) -> Callable[P, R]:
    """Function TODOs: call YOUR function; if it fails or returns None / `...`, use the reference implementation.

    The note is printed once per TODO, so that the rest of the notebook keeps working.

    Returns:
        A function with the same signature as `fn`.
    """

    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            out = fn(*args, **kwargs)
            if not is_unfilled(out):
                return out
            why = f"returned {out!r}"
        except NotImplementedError:
            why = "not implemented yet"
        except Exception as e:
            why = f"raised {type(e).__name__}: {str(e)[:120]}"
        if todo_id not in _NOTED_TODO_IDS:
            _NOTED_TODO_IDS.add(todo_id)
            print(f"[TODO {todo_id} not filled in] your function {why} -> using the reference implementation")
        return ref(*args, **kwargs)

    return wrapped


def check(condition: bool | np.bool_, ok_message: str, hint: str) -> bool:
    """Friendly self-check: prints, never stops the notebook.

    Returns:
        The condition.
    """
    print(("  [ok]    " + ok_message) if condition else ("  [check] " + hint))
    return bool(condition)


def try_check(todo_id: str, run_checks: Callable[[], Any]) -> None:
    """Run a check function; an unfinished TODO only prints a note."""
    try:
        run_checks()
    except NotImplementedError:
        print(f"  [TODO {todo_id}] not implemented yet - the reference implementation will be used later on")
    except Exception as e:
        print(f"  [check] TODO {todo_id} raised {type(e).__name__}: {str(e)[:160]}")
