"""Task registry: a task is a function (text, params) -> JSON-serialisable result.

Step 1 only has two dummy tasks so the queue and worker can be tested end to
end. Real tasks (extract, classify, ...) are registered here in later steps.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

TaskFunc = Callable[[str, Dict[str, Any]], Any]

_REGISTRY: Dict[str, TaskFunc] = {}


def register(name: str) -> Callable[[TaskFunc], TaskFunc]:
    """Decorator: make a function available as the task `name`."""

    def decorate(func: TaskFunc) -> TaskFunc:
        if name in _REGISTRY:
            raise ValueError(f"task already registered: {name}")
        _REGISTRY[name] = func
        return func

    return decorate


def get(name: str) -> Optional[TaskFunc]:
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
