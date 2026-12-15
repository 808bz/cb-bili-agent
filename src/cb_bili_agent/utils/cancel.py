"""Cooperative cancellation for background pipeline tasks."""

from __future__ import annotations


class PipelineCancelled(Exception):
    """Raised when a running pipeline task is cancelled by the user.

    Propagates up to the task manager, which marks the task as stopped
    and cleans up temp files. Pipeline steps check the cancel event
    between chunks / subprocess polls and raise this to unwind.
    """
