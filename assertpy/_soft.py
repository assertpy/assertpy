"""Soft assertion context shared by builders and polling attempts."""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .assertpy import _SoftBlock

    _Tokens = tuple[contextvars.Token[int], contextvars.Token[_SoftBlock | None], contextvars.Token[str | None] | None]

_soft_ctx: contextvars.ContextVar[int] = contextvars.ContextVar("assertpy_soft_ctx", default=0)
_soft_err: contextvars.ContextVar[_SoftBlock | None] = contextvars.ContextVar("assertpy_soft_err", default=None)
_soft_group: contextvars.ContextVar[str | None] = contextvars.ContextVar("assertpy_soft_group", default=None)


def suspend() -> _Tokens | None:
    """Keep retryable assertions out of the caller's block, even if the probe opens a block of its own."""
    if not _soft_ctx.get():
        return None
    group = _soft_group.set(None) if _soft_group.get() is not None else None
    return _soft_ctx.set(0), _soft_err.set(None), group


def restore(tokens: _Tokens | None) -> None:
    """Restore the caller's collection before delivering the poll's final result."""
    if tokens is None:
        return
    depth, block, group = tokens
    _soft_ctx.reset(depth)
    _soft_err.reset(block)
    if group is not None:
        _soft_group.reset(group)
