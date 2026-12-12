"""Task registry: a task is a function (text, params) -> JSON-serialisable result.

Each task has a version and a cache lifetime:
  - bump `version` whenever the task's prompt or logic changes, so results
    cached by the old version are never reused;
  - `ttl_days` is how long a result may be reused; 0 means never cache.

Step 1 and 2 only have two dummy tasks so the queue, worker and cache can be
tested end to end. Real tasks (extract, classify, ...) are registered here in
later steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

TaskFunc = Callable[[str, Dict[str, Any]], Any]

DEFAULT_TTL_DAYS = 30


@dataclass(frozen=True)
class Task:
    name: str
    func: TaskFunc
    version: int
    ttl_seconds: float  # 0 means results of this task are never cached


_REGISTRY: Dict[str, Task] = {}


def register(
    name: str, version: int = 1, ttl_days: float = DEFAULT_TTL_DAYS
) -> Callable[[TaskFunc], TaskFunc]:
    """Decorator: make a function available as the task `name`."""
    if version < 1:
        raise ValueError("version must be 1 or higher")
    if ttl_days < 0:
        raise ValueError("ttl_days must not be negative")

    def decorate(func: TaskFunc) -> TaskFunc:
        if name in _REGISTRY:
            raise ValueError(f"task already registered: {name}")
        _REGISTRY[name] = Task(name, func, version, ttl_days * 86400)
        return func

    return decorate


def get(name: str) -> Optional[Task]:
    return _REGISTRY.get(name)


def names() -> List[str]:
    return sorted(_REGISTRY)


@register("echo")
def echo(text: str, params: Dict[str, Any]) -> Any:
    """Return the input unchanged."""
    return text


@register("count_words")
def count_words(text: str, params: Dict[str, Any]) -> Any:
    """Return the word and character counts of the input."""
    return {"words": len(text.split()), "chars": len(text)}
