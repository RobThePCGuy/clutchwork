"""Giving up on a model that nobody is waiting for any more.

A load runs on its own thread. It says how to tell that it has been overtaken, and the long loops of building and
sweeping call `check`, which stops the load there."""
from __future__ import annotations

import threading

_here = threading.local()


class Cancelled(Exception):
    """Another model was picked while this one was being opened."""


def watch(overtaken):
    """Set (or with None, clear) this thread's test for having been overtaken."""
    _here.overtaken = overtaken


def check():
    test = getattr(_here, "overtaken", None)
    if test and test():
        raise Cancelled
