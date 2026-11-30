"""Frozen subtask diversity with paired native flow noise and exact replay."""

from contextlib import contextmanager


@contextmanager
def temporary_method(owner,name,replacement):
    inherited=name not in owner.__dict__; original=getattr(owner,name)
    setattr(owner,name,replacement)
    try:yield original
    finally:
        if inherited:delattr(owner,name)
        else:setattr(owner,name,original)

