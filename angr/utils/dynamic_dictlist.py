from __future__ import annotations

import platform

# Ref: https://github.com/angr/angr/pull/3471#issuecomment-1236515950
LIST2DICT_THRESHOLD = 96 if platform.python_implementation() == "PyPy" else 2048


class DynamicDictList[VT]:
    """
    A list-like container class that internally uses dicts to store values when the number of values is less than the
    threshold `LIST2DICT_THRESHOLD`. Keys must be ints.

    The default thresholds are determined according to experiments described at
    https://github.com/angr/angr/pull/3471#issuecomment-1236515950.
    """

    __slots__ = ("dict_content", "list_content", "max_size")

    def __init__(
        self,
        max_size: int | None = None,
        content: DynamicDictList | dict[int, VT] | list[VT] | None = None,
    ):
        self.list_content: list[VT] | None = None
        self.dict_content: dict[int, VT] | None = None
        self.max_size = max_size

        if content:
            self._initialize_content(content)
        else:
            self.dict_content = {}

    def _initialize_content(self, content) -> None:
        if isinstance(content, DynamicDictList):
            # make a copy
            self.list_content = list(content.list_content) if content.list_content is not None else None
            self.dict_content = dict(content.dict_content) if content.dict_content is not None else None
            return

        # initializing from a list or a dict
        if len(content) < LIST2DICT_THRESHOLD:
            # use a dict
            if isinstance(content, list):
                self.dict_content = dict(enumerate(content))
            else:
                self.dict_content = dict(content)
        else:
            # use a list
            if isinstance(content, list):
                self.list_content = list(content)
            else:
                self.list_content = [None] * self.max_size
                for k, v in content.items():
                    self.list_content[k] = v

    def real_length(self) -> int:
        if self.dict_content is not None:
            return len(self.dict_content)
        return len(self.list_content)

    def __len__(self) -> int:
        return self.max_size

    def __getitem__(self, key: int) -> VT:
        if self.dict_content is not None:
            return self.dict_content.get(key, None)
        return self.list_content[key]

    def __setitem__(self, key: int, value: VT) -> None:
        if self.dict_content is not None:
            self.dict_content[key] = value
            if len(self.dict_content) >= LIST2DICT_THRESHOLD:
                # switch
                self._initialize_content(self.dict_content)
                self.dict_content = None
        else:
            self.list_content[key] = value

    def fill_range(self, start: int, stop: int, value: VT) -> None:
        """Fill a span of valid indices and check for a sparse-to-dense transition once."""
        sparse = self.dict_content
        if sparse is None:
            dense = self.list_content
            # A slice assignment must not resize the page. For negative or
            # out-of-bounds indices retain normal list indexing semantics.
            if start >= 0 and stop <= len(dense):
                dense[start:stop] = [value] * (stop - start)
            else:
                for index in range(start, stop):
                    dense[index] = value
            return
        for index in range(start, stop):
            sparse[index] = value
        if len(sparse) >= LIST2DICT_THRESHOLD:
            self._initialize_content(sparse)
            self.dict_content = None

    def get_uniform(self, start: int, stop: int) -> VT | None:
        """Return the object occupying every index of a nonempty span, or None for holes or mixed spans."""
        sparse = self.dict_content
        if sparse is not None:
            value = sparse.get(start)
            if value is None:
                return None
            # Avoid a range for short reads. A partial write can change
            # any byte of the word, so check them all by identity.
            if (width := stop - start) <= 8:
                if width > 4:
                    if not (value is sparse.get(start + 1) is sparse.get(start + 2) is sparse.get(start + 3)):
                        return None
                    start += 4
                    width -= 4
                    if sparse.get(start) is not value:
                        return None
                if width >= 2 and sparse.get(start + 1) is not value:
                    return None
                if width >= 3 and sparse.get(start + 2) is not value:
                    return None
                if width == 4 and sparse.get(start + 3) is not value:
                    return None
                return value
            for index in range(start + 1, stop):
                if sparse.get(index) is not value:
                    return None
        else:
            dense = self.list_content
            value = dense[start]
            for index in range(start + 1, stop):
                if dense[index] is not value:
                    return None
        return value

    def __iter__(self):
        if self.dict_content is not None:
            for i in range(self.max_size):
                yield self.dict_content.get(i, None)
        else:
            yield from self.list_content
