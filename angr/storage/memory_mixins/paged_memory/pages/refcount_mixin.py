from __future__ import annotations

from angr.misc import PicklableLock
from angr.rustylib import _PageOwners
from angr.storage.memory_mixins.memory_mixin import MemoryMixin


def _page_lock(lock):
    # Use the same native lock without two Python context-manager calls for
    # each ownership change. Other lock implementations keep their own hooks.
    return lock._lock if type(lock) is PicklableLock else lock


class RefcountMixin(MemoryMixin):
    """
    This mixin adds a locked reference counter and methods to manipulate it, to facilitate copy-on-write optimizations.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init()

    def _init(self):
        # A permanent loader page sets this to None before publication.
        self._owners: _PageOwners | None = _PageOwners()

    @property
    def refcount(self) -> int | None:
        owners = self._owners
        return None if owners is None else owners.value

    @refcount.setter
    def refcount(self, value: int | None) -> None:
        if value is None:
            self._owners = None
        elif self._owners is not None:
            self._owners.value = value
        else:
            owners = _PageOwners(value)
            if "lock" in self.__dict__:
                owners.use_external_lock()
            self._owners = owners

    @property
    def lock(self):
        # Publish a single compatible lock before telling other threads to
        # use it. Ordinary page copies never materialize a Python lock.
        fields = self.__dict__
        if "lock" not in fields:
            fields.setdefault("lock", PicklableLock())
        if self._owners is not None:
            self._owners.use_external_lock()
        return fields["lock"]

    @lock.setter
    def lock(self, lock):
        self.__dict__["lock"] = lock
        if self._owners is not None:
            self._owners.use_external_lock()

    @lock.deleter
    def lock(self):
        del self.__dict__["lock"]

    def __getstate__(self):
        # Keep the existing refcount/lock pickle format. A fresh lock for the
        # serialized copy leaves the original on its native path.
        state = super().__getstate__()
        state.pop("_owners", None)
        if "lock" not in state:
            state["lock"] = PicklableLock()
        state["refcount"] = self.refcount
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        value = self.__dict__.pop("refcount", 1)
        self._owners = None if value is None else _PageOwners(value)
        if self._owners is not None and "lock" in state:
            self._owners.use_external_lock()

    def copy(self, memo):
        o = super().copy(memo)
        o._init()
        return o

    def acquire_unique(self):
        """
        Call this function to return a version of this page which can be used for writing, which may or may not
        be the same object as before. If you use this you must immediately replace the shared reference you previously
        had with the new unique copy.
        """
        owners = self._owners
        if owners is not None:
            unique = owners.try_unique()
            if unique:
                return self
            if unique is None:
                with _page_lock(self.lock):
                    if owners.value == 1:
                        return self
                    owners.value -= 1
        return self.copy({})

    def acquire_shared(self) -> None:
        """
        Call this function to indicate that this page has had a reference added to it and must be copied before it can
        be acquired uniquely again. Creating the object implicitly starts it with one shared reference.
        """
        owners = self._owners
        if owners is not None and not owners.try_share():
            with _page_lock(self.lock):
                owners.value += 1

    def release_shared(self) -> None:
        """
        Call this function to indicate that this page has had a shared reference to it released
        """
        owners = self._owners
        if owners is not None and not owners.try_release():
            with _page_lock(self.lock):
                owners.value -= 1
