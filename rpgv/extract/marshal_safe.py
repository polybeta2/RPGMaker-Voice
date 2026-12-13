"""Binary-safe Ruby Marshal 4.8 reader/writer preserving ivar-wrapped binary/zlib strings."""

from __future__ import annotations

import io
from typing import Any

from rubymarshal.classes import RubyString
from rubymarshal.reader import Reader
from rubymarshal.writer import Writer


class BinarySafeReader(Reader):
    """Ruby Marshal 4.8 reader that preserves raw bytes for ivar-wrapped non-UTF8/zlib strings."""

    def read(self, in_ivar: bool = False) -> Any:
        if not in_ivar:
            return super().read(in_ivar=False)
        pos = self.fd.tell()
        token = self.fd.read(1)
        self.fd.seek(pos)
        if token != b'"':
            return super().read(in_ivar=True)
        self.fd.read(1)
        size = self.read_long()
        raw_bytes = self.fd.read(size)
        obj_index = len(self.objects)
        self.objects.append(raw_bytes)
        attributes = self.read_attributes()
        encoding = self._get_encoding(attributes)
        try:
            decoded = raw_bytes.decode(encoding)
            result = RubyString(decoded, attributes)
        except Exception:
            result = RubyString(raw_bytes, attributes)
        self.objects[obj_index] = result
        return result


class BinarySafeWriter(Writer):
    """Ruby Marshal 4.8 writer that preserves raw bytes inside RubyString without re-encoding."""

    def write_ruby_string(self, obj: RubyString) -> None:
        if isinstance(obj.text, bytes):
            self.fd.write(b'I"')
            self.write_long(len(obj.text))
            self.fd.write(obj.text)
            self.write_attributes(obj.attributes)
            return
        super().write_ruby_string(obj)


def marshal_loads(data: bytes) -> Any:
    fd = io.BytesIO(data)
    header = fd.read(2)
    if header != b"\x04\x08":
        raise ValueError(f"Unsupported Ruby Marshal header: {header!r}")
    return BinarySafeReader(fd).read()


def marshal_dumps(obj: Any) -> bytes:
    fd = io.BytesIO()
    fd.write(b"\x04\x08")
    BinarySafeWriter(fd).write(obj)
    return fd.getvalue()
