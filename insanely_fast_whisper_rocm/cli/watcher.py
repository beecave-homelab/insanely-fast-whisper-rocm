"""Poll media sources and publish successful transcriptions without duplicates."""

from __future__ import annotations

import glob
import hashlib
import logging
import stat
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal

from insanely_fast_whisper_rocm.utils import constants

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL = 5.0
DEFAULT_STABLE_FOR = 10.0
_MAX_RETRY_DELAY = 60.0


@dataclass(frozen=True)
class _Source:
    root: Path
    pattern: str

    @classmethod
    def parse(cls, value: str) -> _Source:
        path = Path(value).expanduser().absolute()
        if path.is_file():
            return cls(path.parent.resolve(), glob.escape(path.name))
        if path.is_dir():
            return cls(path.resolve(), "**/*")
        if glob.has_magic(str(path)):
            index = next(i for i, part in enumerate(path.parts) if glob.has_magic(part))
            return cls(
                Path(*path.parts[:index]).resolve(), str(Path(*path.parts[index:]))
            )
        if path.suffix.lower() in constants.SUPPORTED_UPLOAD_FORMATS:
            return cls(path.parent.resolve(), glob.escape(path.name))
        return cls(path.resolve(), "**/*")

    def candidates(self) -> Iterator[Path]:
        for path in self.root.glob(self.pattern):
            if path.suffix.lower() not in constants.SUPPORTED_UPLOAD_FORMATS:
                continue
            try:
                if not path.is_file():
                    continue
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                logger.debug("Could not access %s: %s", path, exc)
                continue
            if resolved.is_relative_to(self.root):
                yield resolved


@dataclass(frozen=True)
class _Signature:
    size: int
    mtime_ns: int
    device: int
    inode: int

    @classmethod
    def read(cls, path: Path) -> _Signature:
        stat = path.stat()
        return cls(stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)


@dataclass
class _Pending:
    signature: _Signature
    unchanged_since: float
    attempts: int = 0
    next_attempt: float = 0.0


def _output_state(path: Path) -> Literal["missing", "regular", "occupied"]:
    # lstat intentionally treats even dangling symlinks as occupied output paths.
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return "missing"
    return "regular" if stat.S_ISREG(mode) else "occupied"


class _OutputOccupiedError(RuntimeError):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Output path exists but is not a regular file: {path}")


class DirectoryWatcher:
    """Poll one or more sources, deferring unstable files and retrying failures."""

    def __init__(
        self,
        sources: tuple[str, ...],
        output_dir: Path,
        formats: tuple[str, ...],
        process: Callable[[Path, dict[str, Path]], None],
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        stable_for: float = DEFAULT_STABLE_FOR,
        clock: Callable[[], float] = time.monotonic,
        on_saved: Callable[[Path], None] | None = None,
    ) -> None:
        """Set up polling with the same processing callback for every source.

        ``process`` writes each requested format to its supplied staging path.
        The watcher publishes those files only after the callback succeeds.
        """
        self._sources = tuple(_Source.parse(source) for source in sources)
        self._output_dir = output_dir.resolve()
        self._formats = formats
        self._process = process
        self._poll_interval = poll_interval
        self._stable_for = stable_for
        self._clock = clock
        self._on_saved = on_saved
        self._pending: dict[Path, _Pending] = {}
        self._blocked_outputs: dict[Path, Path] = {}
        roots = {source.root for source in self._sources}
        # Distinguish files from independent source roots, including roots with
        # identical names, while preserving paths below each root.
        self._prefix = {
            root: (
                f"{root.name or 'root'}-"
                f"{hashlib.sha256(str(root).encode()).hexdigest()[:12]}"
                if len(roots) > 1
                else ""
            )
            for root in roots
        }

    def _discover(self) -> dict[Path, Path]:
        discovered: dict[Path, Path] = {}
        for source in self._sources:
            try:
                for path in source.candidates():
                    # Overlapping patterns must not schedule the same file twice.
                    discovered.setdefault(path, source.root)
            except OSError as exc:
                logger.debug("Could not scan %s: %s", source.root, exc)
        return discovered

    def _outputs(self, path: Path, root: Path) -> dict[str, Path]:
        relative = path.relative_to(root)
        # Keep the original media extension: meeting.wav and meeting.mp3 are
        # different recordings and must never collide.
        dest = self._output_dir / self._prefix[root] / relative
        return {fmt: dest.with_name(f"{dest.name}.{fmt}") for fmt in self._formats}

    def _process_stable(
        self, path: Path, outputs: dict[str, Path], signature: _Signature, stop: Event
    ) -> None:
        parent = next(iter(outputs.values())).parent
        if not parent.resolve().is_relative_to(self._output_dir):
            raise RuntimeError("Output subdirectory resolves outside --output-dir")
        parent.mkdir(parents=True, exist_ok=True)
        # Keep temporary and final outputs on the same filesystem for atomic
        # no-clobber publication. A decoder/export exception never creates finals.
        with TemporaryDirectory(prefix=".ifw-watch-", dir=parent) as temp:
            staged = {fmt: Path(temp) / target.name for fmt, target in outputs.items()}
            logger.info("Transcribing %s", path)
            self._process(path, staged)
            if stop.is_set():
                return
            if _Signature.read(path) != signature:
                raise RuntimeError("Input changed during transcription")
            if not all(
                _output_state(output) == "regular" for output in staged.values()
            ):
                raise RuntimeError(
                    "Transcription did not produce all requested outputs"
                )
            for fmt, target in outputs.items():
                if stop.is_set():
                    return
                # A hard link publishes a complete file atomically and fails
                # rather than replacing an occupied destination. In particular,
                # a dangling symlink or a concurrent writer's output is preserved.
                try:
                    target.hardlink_to(staged[fmt])
                except FileExistsError:
                    state = _output_state(target)
                    if state == "occupied":
                        raise _OutputOccupiedError(target) from None
                    if state == "missing":
                        raise  # The competing path disappeared; retry later.
                    logger.debug("Preserving existing output %s", target)
                else:
                    if self._on_saved is not None:
                        self._on_saved(target)

    def _block_output(self, source: Path, target: Path) -> None:
        if self._blocked_outputs.get(source) != target:
            logger.warning(
                "Skipping %s: output %s is occupied by a non-regular file; "
                "waiting for the path to become available",
                source,
                target,
            )
        self._blocked_outputs[source] = target
        self._pending.pop(source, None)

    def scan_once(self, stop: Event) -> None:
        """Discover, settle, deduplicate and process eligible files once."""
        discovered = self._discover()
        logger.debug("Watcher scan: %d media files", len(discovered))
        for path in self._pending.keys() - discovered.keys():
            del self._pending[path]
        for path in self._blocked_outputs.keys() - discovered.keys():
            del self._blocked_outputs[path]
        for path, root in sorted(discovered.items()):
            if stop.is_set():
                break
            outputs = self._outputs(path, root)
            try:
                states = {output: _output_state(output) for output in outputs.values()}
                blocked = next(
                    (output for output, state in states.items() if state == "occupied"),
                    None,
                )
                if blocked is not None:
                    self._block_output(path, blocked)
                    continue
                self._blocked_outputs.pop(path, None)
                if all(state == "regular" for state in states.values()):
                    logger.debug("Skipping %s: output already exists", path)
                    self._pending.pop(path, None)
                    continue
                signature = _Signature.read(path)
                now = self._clock()
                pending = self._pending.get(path)
                if pending is None or signature != pending.signature:
                    logger.debug("Detected new or changing media: %s", path)
                    self._pending[path] = _Pending(signature, now)
                    continue
                if (
                    signature.size == 0
                    or now - pending.unchanged_since < self._stable_for
                    or now < pending.next_attempt
                ):
                    continue
                # Access can disappear between listing and processing. Check
                # readability without loading the complete media into memory.
                with path.open("rb") as media:
                    media.read(1)
            except OSError as exc:
                logger.debug(
                    "Input or output temporarily unavailable for %s: %s", path, exc
                )
                self._pending.pop(path, None)
                continue
            try:
                self._process_stable(path, outputs, signature, stop)
            except _OutputOccupiedError as exc:
                self._block_output(path, exc.path)
            except Exception as exc:
                pending.attempts += 1
                delay = min(_MAX_RETRY_DELAY, 5.0 * 2 ** min(pending.attempts - 1, 4))
                pending.next_attempt = self._clock() + delay
                logger.warning(
                    "Failed to process %s: %s; retrying in %.0fs", path, exc, delay
                )
            else:
                if not stop.is_set():
                    self._pending.pop(path, None)

    def run(self, stop: Event) -> None:
        """Poll until the caller requests a graceful stop."""
        logger.info(
            "Watching %s", ", ".join(str(source.root) for source in self._sources)
        )
        while not stop.is_set():
            self.scan_once(stop)
            stop.wait(self._poll_interval)
