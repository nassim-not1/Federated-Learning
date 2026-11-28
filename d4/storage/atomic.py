"""Écrit un fichier temporaire dans le même dossier avant remplacement."""

import os
from pathlib import Path
import tempfile
from typing import BinaryIO, Callable, TextIO, TypeVar


T = TypeVar("T")


def atomic_write(
    destination: str | Path,
    writer: Callable[[BinaryIO], T],
) -> T:
    """Écrit puis remplace atomiquement ``destination`` sur le même volume."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            result = writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        return result
    except BaseException:
        try:
            temp_path.unlink(missing_ok=True)
        finally:
            raise


def atomic_write_text(
    destination: str | Path,
    writer: Callable[[TextIO], T],
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> T:
    """Variante texte avec remplacement atomique et suppression du temporaire."""

    def write_binary(stream: BinaryIO) -> T:
        import io

        wrapper = io.TextIOWrapper(stream, encoding=encoding, newline=newline)
        try:
            return writer(wrapper)
        finally:
            wrapper.flush()
            wrapper.detach()

    return atomic_write(destination, write_binary)
