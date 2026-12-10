"""VHDX metadata log recovery.

A VHDX that lost power with a dirty metadata log still carries the log region
GUID in its active header. Disks in that state cannot be opened until the log
has been replayed. This module implements a standalone, streaming recovery
entry point:

* :func:`recover_vhdx` takes an input VHDX (fixed, dynamic or differencing) and
  an output path, validates every on-disk structure independently, replays the
  complete contiguous prefix of log commits and writes a clean, openable VHDX.

The parser in this module deliberately does not use the :class:`VHDX` reader to
make trust decisions: the file identifier, both header slots, both region
tables, the log region boundary and every log entry are parsed and cross
checked from raw bytes. The only borrowed piece of the regular reader is parent
locator resolution/identity verification for differencing disks, which uses the
existing locator rules.

Reference: [MS-VHDX] sections 2.5 (headers/region tables) and 2.6 (metadata
log).
"""

from __future__ import annotations

import itertools
import os
import struct
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from dissect.hypervisor.disk.c_vhdx import (
    ALIGNMENT,
    BAT_REGION_GUID,
    FILE_PARAMETERS_GUID,
    LOG_REGION_GUID,
    MB,
    METADATA_REGION_GUID,
    PARENT_LOCATOR_GUID,
)
from dissect.hypervisor.disk.vhdx import VHDX, ParentLocator, _verify_parent_linkage, open_parent
from dissect.hypervisor.exceptions import VHDXRebaseError, VHDXReplayError

# ---------------------------------------------------------------------------
# On-disk constants (see [MS-VHDX] 2.2, 2.5, 2.6)
# ---------------------------------------------------------------------------

FILE_ID_SIGNATURE = b"vhdxfile"
HEADER_SIGNATURE = b"head"
REGION_SIGNATURE = b"regi"
METADATA_SIGNATURE = b"metadata"
LOG_ENTRY_SIGNATURE = b"loge"
LOG_DESCRIPTOR_SIGNATURE = b"dc\0\0"  # 0x6463 little-endian, two trailing NULs
ZERO_GUID = b"\x00" * 16

HEADER_SLOT_1 = 1 * ALIGNMENT
HEADER_SLOT_2 = 2 * ALIGNMENT
REGION_SLOT_1 = 3 * ALIGNMENT
REGION_SLOT_2 = 4 * ALIGNMENT
LOG_SECTOR = 4096
LOG_HEADER_LEN = 64
LOG_DESCRIPTOR_LEN = 24
# A log entry needs at least its 4 KiB header/descriptor sector plus one data
# sector. The 64 byte entry header and the descriptors share the first sector.
LOG_ENTRY_MIN_LEN = LOG_SECTOR * 2

# struct formats
_S_FILE_ID = struct.Struct("<8s512s")
_S_HEADER = struct.Struct("<4sIQ16s16s16sHHIQ")  # 80 bytes
_S_REGION_HEADER = struct.Struct("<4sII4s")  # 16 bytes
_S_REGION_ENTRY = struct.Struct("<16sQII")  # 32 bytes
_S_METADATA_HEADER = struct.Struct("<8s2sH20s")  # 32 bytes
_S_METADATA_ENTRY = struct.Struct("<16sIIII")  # 32 bytes
_S_LOG_ENTRY = struct.Struct("<4sIIQQI28sB3s")  # 64 bytes, see [MS-VHDX] 2.6.2
_S_LOG_DESCRIPTOR = struct.Struct("<4sIQQ")  # 24 bytes, see [MS-VHDX] 2.6.3
_S_U32 = struct.Struct("<I")
_S_U64 = struct.Struct("<Q")

# CRC-32C (Castagnoli), computed one page at a time so a checksum never needs
# the whole region resident in memory.
_CRC32C_POLY = 0x82F63B78


def _build_crc_table() -> tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ _CRC32C_POLY if crc & 1 else crc >> 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc_table()


class _Crc32C:
    """Incremental CRC-32C over streamed chunks."""

    def __init__(self) -> None:
        self._crc = 0xFFFFFFFF

    def update(self, data: bytes | bytearray | memoryview) -> None:
        crc = self._crc
        table = _CRC32C_TABLE
        for byte in data:
            crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
        self._crc = crc

    def digest(self) -> int:
        return self._crc ^ 0xFFFFFFFF


def crc32c(data: bytes) -> int:
    calc = _Crc32C()
    calc.update(data)
    return calc.digest()


# ---------------------------------------------------------------------------
# Parsed structures
# ---------------------------------------------------------------------------


@dataclass
class HeaderInfo:
    slot_offset: int
    signature: bytes
    checksum: int
    sequence_number: int
    file_write_guid: bytes
    data_write_guid: bytes
    log_guid: bytes
    log_version: int
    version: int
    log_length: int
    log_offset: int


@dataclass
class RegionInfo:
    guid: UUID
    file_offset: int
    length: int
    required: int


@dataclass
class Descriptor:
    signature: bytes
    trailing_bytes: int
    target_offset: int
    length: int
    data_offset: int  # absolute offset of the data page inside the log file


@dataclass
class LogEntry:
    offset: int
    entry_length: int
    tail_offset: int
    sequence_number: int
    descriptors: list[Descriptor]


# ---------------------------------------------------------------------------
# Low level helpers
# ---------------------------------------------------------------------------


def _read_exact(fh: BinaryIO, offset: int, length: int, path: Path, what: str) -> bytes:
    """Read exactly ``length`` bytes or raise a truncation error."""
    fh.seek(offset)
    data = fh.read(length)
    if len(data) != length:
        raise VHDXReplayError(
            f"{path}: {what} truncated: needed {length} bytes at offset 0x{offset:x}, only {len(data)} available"
        )
    return data


def _slot_checksum_ok(fh: BinaryIO, offset: int, path: Path, what: str) -> tuple[bool, bytes]:
    """Validate the CRC-32C of a 64 KiB header/region-table slot."""
    blob = _read_exact(fh, offset, ALIGNMENT, path, what)
    stored = _S_U32.unpack_from(blob, 4)[0]
    zeroed = bytearray(blob)
    zeroed[4:8] = b"\x00\x00\x00\x00"
    return crc32c(zeroed) == stored, blob


def _parse_header(slot_offset: int, blob: bytes) -> HeaderInfo:
    (
        signature,
        checksum,
        sequence_number,
        file_write_guid,
        data_write_guid,
        log_guid,
        log_version,
        version,
        log_length,
        log_offset,
    ) = _S_HEADER.unpack_from(blob, 0)
    return HeaderInfo(
        slot_offset=slot_offset,
        signature=signature,
        checksum=checksum,
        sequence_number=sequence_number,
        file_write_guid=file_write_guid,
        data_write_guid=data_write_guid,
        log_guid=log_guid,
        log_version=log_version,
        version=version,
        log_length=log_length,
        log_offset=log_offset,
    )


def _parse_region_table(blob: bytes) -> tuple[list[RegionInfo], int]:
    signature, checksum, entry_count, _reserved = _S_REGION_HEADER.unpack_from(blob, 0)
    if signature != REGION_SIGNATURE:
        raise VHDXReplayError("region table signature mismatch")  # path added by caller
    entries = []
    cursor = _S_REGION_HEADER.size
    for _ in range(entry_count):
        guid_raw, file_offset, length, required = _S_REGION_ENTRY.unpack_from(blob, cursor)
        cursor += _S_REGION_ENTRY.size
        entries.append(RegionInfo(UUID(bytes_le=guid_raw), file_offset, length, required))
    return entries, checksum


def _stream_entry_crc(fh: BinaryIO, entry_offset: int, entry_length: int, path: Path) -> int:
    """CRC-32C over a whole log entry with its checksum field zeroed.

    The checksum is the uint32 at ``entry_offset + 4`` and always lies in the
    first 4 KiB page, so the zeroing overlay is applied there only.
    """
    calc = _Crc32C()
    fh.seek(entry_offset)
    remaining = entry_length
    while remaining:
        chunk = fh.read(min(LOG_SECTOR, remaining))
        if not chunk:
            raise VHDXReplayError(
                f"{path}: log entry truncated at offset 0x{entry_offset + entry_length - remaining:x}"
            )
        if remaining == entry_length:
            chunk = bytearray(chunk)
            chunk[4:8] = b"\x00\x00\x00\x00"
            chunk = bytes(chunk)
        calc.update(chunk)
        remaining -= len(chunk)
    return calc.digest()


# ---------------------------------------------------------------------------
# Top level entry point
# ---------------------------------------------------------------------------


def recover_vhdx(input_path: Path | str, output_path: Path | str) -> Path:
    """Recover a VHDX with a dirty metadata log into a clean image.

    Args:
        input_path: VHDX to recover. May be a fixed/dynamic disk or a
            differencing disk whose parent is resolved by the existing locator
            rules. The input (and any parent) is opened read-only.
        output_path: Destination that must not yet exist. On failure nothing is
            left at this path (including no partially written temp file).

    Returns:
        The output path.

    Raises:
        VHDXReplayError: any structural or log validation failure. The message
            names the offending file.
    """
    src = Path(input_path)
    out = Path(output_path)
    if not src.is_file():
        raise VHDXReplayError(f"{src}: input VHDX does not exist or is not a regular file")
    if out.exists():
        raise VHDXReplayError(f"{out}: output path already exists; refusing to overwrite")

    # Everything is validated before the temp file is created.
    plan = _build_recovery_plan(src)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "w+b") as tmp_fh:
            _materialize(src, tmp_fh, plan)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        # Re-verify the finished image independently before publishing it.
        _verify_output(tmp_path, plan)
        tmp_path.replace(out)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out


# ---------------------------------------------------------------------------
# Phase 1: full validation, no output file exists yet
# ---------------------------------------------------------------------------


@dataclass
class RecoveryPlan:
    path: Path
    file_size: int
    active_header: HeaderInfo
    header_slot_offsets: tuple[int, int]
    regions: list[RegionInfo]
    log_region: RegionInfo | None
    has_parent: bool
    entries: list[LogEntry]  # complete, contiguous, replayable commit prefix
    torn_tail: bool  # a physically incomplete entry ended the log


def _build_recovery_plan(path: Path) -> RecoveryPlan:
    fh = path.open("rb")
    try:
        file_size = fh.seek(0, os.SEEK_END)
        if file_size < REGION_SLOT_2 + ALIGNMENT:
            raise VHDXReplayError(
                f"{path}: file too small (0x{file_size:x}); VHDX needs at least "
                f"0x{REGION_SLOT_2 + ALIGNMENT:x} bytes for identifier, headers and region tables"
            )

        _validate_file_identifier(fh, path)
        headers = _validate_headers(fh, path)
        active = max(headers, key=lambda h: h.sequence_number)
        regions = _validate_region_tables(fh, path, file_size)
        region_by_guid = {r.guid: r for r in regions}

        has_parent = _read_has_parent(fh, path, region_by_guid)

        log_region = region_by_guid.get(LOG_REGION_GUID)
        _cross_check_header_log(active, log_region, path, file_size)

        if log_region is None:
            # Clean disk: nothing to replay. A straight copy is produced later.
            return RecoveryPlan(
                path=path,
                file_size=file_size,
                active_header=active,
                header_slot_offsets=(HEADER_SLOT_1, HEADER_SLOT_2),
                regions=regions,
                log_region=None,
                has_parent=has_parent,
                entries=[],
                torn_tail=False,
            )

        _verify_parent_if_differencing(path, has_parent, region_by_guid)

        entries, torn_tail = _walk_log(fh, path, file_size, active, log_region, regions)
        return RecoveryPlan(
            path=path,
            file_size=file_size,
            active_header=active,
            header_slot_offsets=(HEADER_SLOT_1, HEADER_SLOT_2),
            regions=regions,
            log_region=log_region,
            has_parent=has_parent,
            entries=entries,
            torn_tail=torn_tail,
        )
    finally:
        fh.close()


def _validate_file_identifier(fh: BinaryIO, path: Path) -> None:
    blob = _read_exact(fh, 0, _S_FILE_ID.size, path, "file identifier")
    signature, _creator = _S_FILE_ID.unpack(blob)
    if signature != FILE_ID_SIGNATURE:
        raise VHDXReplayError(
            f"{path}: invalid file identifier signature {signature!r}, expected {FILE_ID_SIGNATURE!r}"
        )


def _validate_headers(fh: BinaryIO, path: Path) -> list[HeaderInfo]:
    parsed: list[HeaderInfo] = []
    for slot in (HEADER_SLOT_1, HEADER_SLOT_2):
        ok, blob = _slot_checksum_ok(fh, slot, path, f"header slot at 0x{slot:x}")
        if not any(blob):
            # An inactive, fully zeroed slot is allowed; the other slot must be
            # the active one.
            continue
        if blob[:4] != HEADER_SIGNATURE:
            raise VHDXReplayError(f"{path}: header slot at 0x{slot:x} is neither zeroed nor a valid 'head' header")
        if not ok:
            raise VHDXReplayError(f"{path}: header slot at 0x{slot:x} checksum mismatch")
        info = _parse_header(slot, blob)
        parsed.append(info)

    if not parsed:
        raise VHDXReplayError(f"{path}: no valid header slot found")
    if len(parsed) == 2 and parsed[0].sequence_number == parsed[1].sequence_number:
        raise VHDXReplayError(
            f"{path}: both header slots carry sequence number {parsed[0].sequence_number}; no uniquely active header"
        )
    return parsed


def _validate_region_tables(fh: BinaryIO, path: Path, file_size: int) -> list[RegionInfo]:
    tables: list[list[RegionInfo]] = []
    for slot in (REGION_SLOT_1, REGION_SLOT_2):
        ok, blob = _slot_checksum_ok(fh, slot, path, f"region table slot at 0x{slot:x}")
        if not any(blob):
            raise VHDXReplayError(f"{path}: region table slot at 0x{slot:x} is zeroed")
        if not ok:
            raise VHDXReplayError(f"{path}: region table slot at 0x{slot:x} checksum mismatch")
        try:
            entries, _checksum = _parse_region_table(blob)
        except VHDXReplayError as e:
            raise VHDXReplayError(f"{path}: region table slot at 0x{slot:x}: {e}") from e
        tables.append(entries)

    first, second = tables
    if [(e.guid, e.file_offset, e.length, e.required) for e in first] != [
        (e.guid, e.file_offset, e.length, e.required) for e in second
    ]:
        raise VHDXReplayError(f"{path}: the two region table slots disagree")

    seen: set[UUID] = set()
    for region in first:
        if region.guid in seen:
            raise VHDXReplayError(f"{path}: duplicate region table entry for {region.guid}")
        seen.add(region.guid)
        if region.file_offset % ALIGNMENT:
            raise VHDXReplayError(f"{path}: region {region.guid} offset 0x{region.file_offset:x} is not 64 KiB aligned")
        if region.length == 0:
            raise VHDXReplayError(f"{path}: region {region.guid} has a zero length")
        if region.guid != LOG_REGION_GUID and region.length % ALIGNMENT:
            raise VHDXReplayError(f"{path}: region {region.guid} length 0x{region.length:x} must be a 64 KiB multiple")
        end = region.file_offset + region.length
        if region.file_offset >= file_size or end > file_size:
            raise VHDXReplayError(
                f"{path}: region {region.guid} (offset 0x{region.file_offset:x}, length 0x{region.length:x}) "
                f"extends beyond file end 0x{file_size:x}"
            )

    required = {METADATA_REGION_GUID, BAT_REGION_GUID}
    missing = required - seen
    if missing:
        names = ", ".join(str(g) for g in sorted(missing, key=str))
        raise VHDXReplayError(f"{path}: missing required region(s): {names}")
    return first


def _read_has_parent(fh: BinaryIO, path: Path, regions: dict[UUID, RegionInfo]) -> bool:
    metadata_region = regions[METADATA_REGION_GUID]
    blob = _read_exact(fh, metadata_region.file_offset, _S_METADATA_HEADER.size, path, "metadata table header")
    signature, _reserved2, entry_count, _reserved20 = _S_METADATA_HEADER.unpack(blob)
    if signature != METADATA_SIGNATURE:
        raise VHDXReplayError(f"{path}: metadata table signature {signature!r} is invalid")

    table_end = _S_METADATA_HEADER.size + entry_count * _S_METADATA_ENTRY.size
    if table_end > metadata_region.length:
        raise VHDXReplayError(f"{path}: metadata table entry count {entry_count} overflows the metadata region")
    table = _read_exact(
        fh,
        metadata_region.file_offset,
        table_end,
        path,
        "metadata table",
    )
    cursor = _S_METADATA_HEADER.size
    for _ in range(entry_count):
        item_raw, offset, length, _flags, _reserved2 = _S_METADATA_ENTRY.unpack_from(table, cursor)
        cursor += _S_METADATA_ENTRY.size
        item = UUID(bytes_le=item_raw)
        if item == FILE_PARAMETERS_GUID:
            if length < 8 or offset + 8 > metadata_region.length:
                raise VHDXReplayError(f"{path}: file parameters metadata item is truncated")
            raw = _read_exact(fh, metadata_region.file_offset + offset, 8, path, "file parameters")
            _block_size, flags = struct.unpack("<II", raw)
            return bool(flags & 0x2)  # has_parent is bit 1
    raise VHDXReplayError(f"{path}: metadata table has no file parameters item")


def _cross_check_header_log(header: HeaderInfo, log_region: RegionInfo | None, path: Path, file_size: int) -> None:
    header_names_log = header.log_guid != ZERO_GUID
    if header_names_log and log_region is None:
        raise VHDXReplayError(
            f"{path}: active header (slot 0x{header.slot_offset:x}, sequence {header.sequence_number}) "
            f"names log GUID {UUID(bytes_le=header.log_guid)} but no log region exists"
        )
    if not header_names_log and log_region is not None:
        raise VHDXReplayError(f"{path}: log region exists but the active header log GUID is zero")
    if log_region is None:
        return

    if UUID(bytes_le=header.log_guid) != LOG_REGION_GUID:
        raise VHDXReplayError(
            f"{path}: header log GUID {UUID(bytes_le=header.log_guid)} does not match the "
            f"registered log region {LOG_REGION_GUID}"
        )
    if header.log_length != log_region.length:
        raise VHDXReplayError(
            f"{path}: header log_length 0x{header.log_length:x} disagrees with log region "
            f"length 0x{log_region.length:x}"
        )
    if header.log_offset != log_region.file_offset:
        raise VHDXReplayError(
            f"{path}: header log_offset 0x{header.log_offset:x} disagrees with log region "
            f"offset 0x{log_region.file_offset:x}"
        )
    # The region start must be megabyte aligned. Its registered length may end
    # inside a torn final entry after a crash, so only the offset is enforced.
    if log_region.file_offset % MB:
        raise VHDXReplayError(f"{path}: log region offset 0x{log_region.file_offset:x} is not megabyte aligned")
    if log_region.file_offset + log_region.length > file_size:
        raise VHDXReplayError(
            f"{path}: log region extends beyond the file "
            f"(0x{log_region.file_offset + log_region.length:x} > 0x{file_size:x})"
        )


def _verify_parent_if_differencing(
    path: Path,
    has_parent: bool,
    regions: dict[UUID, RegionInfo],
) -> None:
    """Resolve and verify the registered parent using the locator rules.

    The regular :class:`VHDX` constructor refuses dirty disks, so the locator is
    parsed here from raw bytes and parent resolution/identity linkage reuse the
    same helpers as the read path. A parent with the same name and size but a
    different virtual disk id is rejected explicitly.
    """
    if not has_parent:
        return
    try:
        with path.open("rb") as fh:
            metadata_region = regions[METADATA_REGION_GUID]
            locator = _parse_parent_locator(fh, path, metadata_region)
            parent = open_parent(path.parent, locator)
            _verify_parent_linkage(parent, locator, path)
    except VHDXRebaseError as e:
        # Identity mismatch already names both files; keep the dedicated type so
        # callers can distinguish a wrong parent from structural log damage.
        raise VHDXReplayError(str(e)) from e
    except VHDXReplayError:
        raise
    except Exception as e:
        raise VHDXReplayError(f"{path}: failed to resolve/verify registered parent: {e}") from e


def _parse_parent_locator(fh: BinaryIO, path: Path, metadata_region: RegionInfo) -> dict[str, str]:
    """Extract parent locator key/value pairs without using the VHDX reader."""
    blob = _read_exact(
        fh,
        metadata_region.file_offset,
        _S_METADATA_HEADER.size,
        path,
        "metadata table header",
    )
    _signature, _reserved2, entry_count, _reserved20 = _S_METADATA_HEADER.unpack(blob)
    table_end = _S_METADATA_HEADER.size + entry_count * _S_METADATA_ENTRY.size
    table = _read_exact(fh, metadata_region.file_offset, table_end, path, "metadata table")

    locator_guid = PARENT_LOCATOR_GUID
    cursor = _S_METADATA_HEADER.size
    for _ in range(entry_count):
        item_raw, offset, length, _flags, _reserved2 = _S_METADATA_ENTRY.unpack_from(table, cursor)
        cursor += _S_METADATA_ENTRY.size
        if UUID(bytes_le=item_raw) != locator_guid:
            continue
        if length == 0 or offset + length > metadata_region.length:
            raise VHDXReplayError(f"{path}: parent locator metadata item is truncated")
        fh.seek(metadata_region.file_offset + offset)
        parsed = ParentLocator(fh)
        return parsed.entries
    raise VHDXReplayError(f"{path}: differencing disk metadata has no parent locator")


# ---------------------------------------------------------------------------
# Log walking
# ---------------------------------------------------------------------------


def _next_nonzero_offset(fh: BinaryIO, path: Path, start: int, end: int) -> int | None:
    """Return the first 4 KiB-aligned offset in ``[start, end)`` with data."""
    offset = start
    while offset + LOG_SECTOR <= end:
        block = _read_exact(fh, offset, LOG_SECTOR, path, "log scan")
        if any(block):
            return offset
        offset += LOG_SECTOR
    return None


def _has_trailing_partial_data(fh: BinaryIO, path: Path, start: int, end: int) -> bool:
    """Detect a non-zero fragment smaller than one 4 KiB sector at the tail."""
    if start >= end:
        return False
    tail = _read_exact(fh, start, end - start, path, "log tail fragment")
    return any(tail)


def _walk_log(
    fh: BinaryIO,
    path: Path,
    file_size: int,
    header: HeaderInfo,
    log_region: RegionInfo,
    regions: list[RegionInfo],
) -> tuple[list[LogEntry], bool]:
    log_start = log_region.file_offset
    log_end = log_start + log_region.length
    entries: list[LogEntry] = []
    visited: set[int] = set()
    offset = log_start
    last_sequence: int | None = None
    torn_tail = False

    while offset < log_end:
        remaining = log_end - offset

        # A partial header sector at the tail is the physical signature of a
        # write that stopped inside an entry header. Nothing complete follows.
        if remaining < LOG_SECTOR:
            torn_tail = True
            break

        header_blob = _read_exact(fh, offset, LOG_HEADER_LEN, path, "log entry header")
        (
            signature,
            checksum,
            entry_length,
            tail_offset,
            sequence_number,
            descriptor_count,
            _reserved28,
            flushed,
            _flushed_padding,
        ) = _S_LOG_ENTRY.unpack(header_blob)

        if not any(header_blob):
            # A zeroed sector marks unused log space. In a non-wrapping log the
            # chain ends here, but a torn final fragment may be parked at the
            # region's end with a zero gap in between. Skip the gap and keep
            # scanning; only a well-formed terminal fragment is accepted.
            next_offset = _next_nonzero_offset(fh, path, offset + LOG_SECTOR, log_end)
            if next_offset is None:
                # A sub-sector fragment after the last full sector is a write
                # that stopped inside an entry header; it can never be applied.
                if _has_trailing_partial_data(fh, path, offset + LOG_SECTOR, log_end):
                    torn_tail = True
                break
            # A non-zero sector reached across a zero gap must start a
            # well-formed entry. A bad signature there means the tail is garbled:
            # it is tolerated only when it is the region's terminal fragment,
            # otherwise the log is corrupt and must be rejected.
            candidate = _read_exact(fh, next_offset, LOG_HEADER_LEN, path, "log entry header")
            if candidate[:4] != LOG_ENTRY_SIGNATURE:
                later = _next_nonzero_offset(fh, path, next_offset + LOG_SECTOR, log_end)
                if later is None:
                    torn_tail = True
                    break
                raise VHDXReplayError(f"{path}: corrupt log data after a zero gap at offset 0x{next_offset:x}")
            offset = next_offset
            continue
        if signature != LOG_ENTRY_SIGNATURE:
            raise VHDXReplayError(
                f"{path}: bad log entry signature {signature!r} at log offset 0x{offset - log_start:x} "
                f"(file offset 0x{offset:x})"
            )
        if offset in visited:
            raise VHDXReplayError(f"{path}: log entry chain loops back to offset 0x{offset:x}")
        visited.add(offset)

        if entry_length < LOG_ENTRY_MIN_LEN or entry_length % LOG_SECTOR:
            raise VHDXReplayError(
                f"{path}: log entry at 0x{offset:x} has invalid length 0x{entry_length:x} "
                f"(must be a 4 KiB multiple >= 0x{LOG_ENTRY_MIN_LEN:x})"
            )
        if tail_offset % LOG_SECTOR:
            raise VHDXReplayError(f"{path}: log entry at 0x{offset:x} has unaligned tail offset 0x{tail_offset:x}")
        if tail_offset != 0 and (tail_offset < log_start or tail_offset >= log_end):
            raise VHDXReplayError(
                f"{path}: log entry at 0x{offset:x} tail 0x{tail_offset:x} points outside the log region"
            )
        if not flushed:
            raise VHDXReplayError(f"{path}: log entry at 0x{offset:x} is not marked flushed")

        entry_end = offset + entry_length
        if entry_end > log_end:
            # The declared entry cannot physically fit inside the registered log
            # region. This is only acceptable as the terminal power-loss
            # fragment: it must carry a strictly increasing sequence number and
            # be the last data anywhere in the region. Anything else is damage.
            if last_sequence is not None and sequence_number <= last_sequence:
                raise VHDXReplayError(
                    f"{path}: torn log entry at 0x{offset:x} has non-increasing sequence {sequence_number}"
                )
            after = _next_nonzero_offset(fh, path, offset + LOG_SECTOR, log_end)
            # Data belonging to this same fragment is allowed up to log_end; a
            # distinct later entry means this is corruption, not a torn tail.
            if after is not None and after >= log_end:
                raise VHDXReplayError(
                    f"{path}: oversized log entry at 0x{offset:x} is followed by more log data; "
                    "a torn fragment must be the region's terminal entry"
                )
            torn_tail = True
            break
        if entry_end > file_size:
            raise VHDXReplayError(
                f"{path}: log entry at 0x{offset:x} extends beyond file end (0x{entry_end:x} > 0x{file_size:x})"
            )

        # Checksum over the whole entry, checksum field treated as zero.
        actual_crc = _stream_entry_crc(fh, offset, entry_length, path)
        if actual_crc != checksum:
            raise VHDXReplayError(
                f"{path}: log entry at 0x{offset:x} checksum mismatch "
                f"(stored 0x{checksum:08x}, computed 0x{actual_crc:08x})"
            )

        if last_sequence is not None and sequence_number <= last_sequence:
            raise VHDXReplayError(
                f"{path}: log sequence number regressed from {last_sequence} to {sequence_number} "
                f"at entry offset 0x{offset:x}"
            )

        descriptors = _parse_descriptors(fh, path, offset, entry_length, descriptor_count, log_region)
        _validate_targets(path, file_size, log_region, descriptors, sequence_number)

        entries.append(
            LogEntry(
                offset=offset,
                entry_length=entry_length,
                tail_offset=tail_offset,
                sequence_number=sequence_number,
                descriptors=descriptors,
            )
        )
        last_sequence = sequence_number

        if tail_offset == 0:
            # Non-wrapping chain: entries continue contiguously.
            offset = entry_end
        elif tail_offset <= offset and tail_offset in visited:
            # Wrapping ring: the chain loops back to an entry we already
            # processed, so the log has been fully walked.
            break
        else:
            offset = tail_offset

    _validate_chain_continuity(path, entries, log_start)
    return entries, torn_tail


def _parse_descriptors(
    fh: BinaryIO,
    path: Path,
    entry_offset: int,
    entry_length: int,
    descriptor_count: int,
    log_region: RegionInfo,
) -> list[Descriptor]:
    if descriptor_count == 0:
        raise VHDXReplayError(f"{path}: log entry at 0x{entry_offset:x} has no descriptors")
    # The 64 byte entry header is immediately followed by the descriptors; both
    # share the entry's first 4 KiB sector. Data pages begin after it.
    descriptor_span = LOG_SECTOR - LOG_HEADER_LEN
    if descriptor_count * LOG_DESCRIPTOR_LEN > descriptor_span:
        raise VHDXReplayError(
            f"{path}: log entry at 0x{entry_offset:x} declares {descriptor_count} descriptors that do not fit "
            "in its header sector"
        )
    blob = _read_exact(
        fh,
        entry_offset + LOG_HEADER_LEN,
        descriptor_count * LOG_DESCRIPTOR_LEN,
        path,
        "log descriptors",
    )
    descriptors: list[Descriptor] = []
    data_cursor = entry_offset + LOG_SECTOR
    for i in range(descriptor_count):
        signature, trailing_bytes, length, target_offset = _S_LOG_DESCRIPTOR.unpack_from(blob, i * LOG_DESCRIPTOR_LEN)
        if signature != LOG_DESCRIPTOR_SIGNATURE:
            raise VHDXReplayError(
                f"{path}: descriptor {i} of log entry at 0x{entry_offset:x} has bad signature {signature!r}"
            )
        if length == 0 or length % 512:
            raise VHDXReplayError(
                f"{path}: descriptor {i} of log entry at 0x{entry_offset:x} has invalid length 0x{length:x}"
            )
        if target_offset % 512:
            raise VHDXReplayError(
                f"{path}: descriptor {i} of log entry at 0x{entry_offset:x} target 0x{target_offset:x} "
                "is not sector aligned"
            )
        if trailing_bytes > LOG_SECTOR:
            raise VHDXReplayError(
                f"{path}: descriptor {i} of log entry at 0x{entry_offset:x} trailing_bytes {trailing_bytes} "
                "exceeds one sector"
            )
        page_count = (length + LOG_SECTOR - 1) // LOG_SECTOR
        data_span = page_count * LOG_SECTOR
        if data_cursor + data_span > entry_offset + entry_length:
            raise VHDXReplayError(
                f"{path}: descriptor {i} of log entry at 0x{entry_offset:x} data pages overflow the entry"
            )
        descriptors.append(
            Descriptor(
                signature=signature,
                trailing_bytes=trailing_bytes,
                target_offset=target_offset,
                length=length,
                data_offset=data_cursor,
            )
        )
        data_cursor += data_span
    return descriptors


def _validate_targets(
    path: Path,
    file_size: int,
    log_region: RegionInfo,
    descriptors: list[Descriptor],
    sequence_number: int,
) -> None:
    # Ranges inside one commit must not overlap each other; later commits are
    # allowed to overwrite earlier ones (that is what a log chain is for).
    ranges = sorted((d.target_offset, d.length) for d in descriptors)
    for (start_a, len_a), (start_b, _len_b) in itertools.pairwise(ranges):
        if start_b < start_a + len_a:
            raise VHDXReplayError(
                f"{path}: overlapping target ranges 0x{start_a:x}+0x{len_a:x} and 0x{start_b:x} "
                f"inside log sequence {sequence_number}"
            )
    for descriptor in descriptors:
        end = descriptor.target_offset + descriptor.length
        if descriptor.target_offset >= file_size or end > file_size:
            target = f"0x{descriptor.target_offset:x}+0x{descriptor.length:x}"
            raise VHDXReplayError(
                f"{path}: log sequence {sequence_number} targets {target} beyond file end 0x{file_size:x}"
            )
        log_start = log_region.file_offset
        log_end = log_start + log_region.length
        if descriptor.target_offset < log_end and end > log_start:
            raise VHDXReplayError(
                f"{path}: log sequence {sequence_number} target 0x{descriptor.target_offset:x}+0x{descriptor.length:x} "
                "overlaps the log region; a log must never rewrite itself"
            )


def _validate_chain_continuity(path: Path, entries: list[LogEntry], log_start: int) -> None:
    if not entries:
        return
    expected = log_start
    for entry in entries:
        if entry.offset != expected:
            raise VHDXReplayError(
                f"{path}: non-contiguous log chain: entry at 0x{entry.offset:x}, expected 0x{expected:x}"
            )
        if entry.tail_offset not in (0, entry.offset + entry.entry_length):
            raise VHDXReplayError(
                f"{path}: log entry at 0x{entry.offset:x} tail 0x{entry.tail_offset:x} breaks contiguous chain ordering"
            )
        expected = entry.tail_offset or entry.offset + entry.entry_length


# ---------------------------------------------------------------------------
# Phase 2: materialize the output
# ---------------------------------------------------------------------------


def _materialize(src: Path, out_fh: BinaryIO, plan: RecoveryPlan) -> None:
    with src.open("rb") as in_fh:
        # Stream copy, one megabyte at a time.
        in_fh.seek(0, os.SEEK_END)
        total = in_fh.tell()
        in_fh.seek(0)
        remaining = total
        while remaining:
            chunk = in_fh.read(min(MB, remaining))
            if not chunk:
                raise VHDXReplayError(f"{src}: short read while copying image")
            out_fh.write(chunk)
            remaining -= len(chunk)

        if plan.log_region is None:
            # Clean input: byte-identical output, no state rewrite at all.
            return

        for entry in plan.entries:
            for descriptor in entry.descriptors:
                _apply_descriptor(in_fh, out_fh, src, descriptor)

        _finalize_structures(out_fh, plan)


def _apply_descriptor(in_fh: BinaryIO, out_fh: BinaryIO, path: Path, descriptor: Descriptor) -> None:
    """Copy one descriptor's data pages onto the target in 4 KiB pieces."""
    pages = (descriptor.length + LOG_SECTOR - 1) // LOG_SECTOR
    target = descriptor.target_offset
    source = descriptor.data_offset
    left = descriptor.length
    for page in range(pages):
        page_data = _read_page(in_fh, source + page * LOG_SECTOR, path)
        # A partial final page only defines the descriptor's declared bytes;
        # the writer pads the unused tail, so clip it.
        payload = page_data if left >= LOG_SECTOR else page_data[: min(left, descriptor.trailing_bytes or left)]
        out_fh.seek(target)
        out_fh.write(payload)
        target += len(payload)
        left -= len(payload)


def _read_page(fh: BinaryIO, offset: int, path: Path) -> bytes:
    fh.seek(offset)
    data = fh.read(LOG_SECTOR)
    if len(data) != LOG_SECTOR:
        raise VHDXReplayError(f"{path}: short read of log data page at 0x{offset:x}")
    return data


def _finalize_structures(out_fh: BinaryIO, plan: RecoveryPlan) -> None:
    """Rewrite headers/region tables so the replayed image is clean."""
    header = plan.active_header
    base_sequence = header.sequence_number

    # Region tables: drop the log region entry, keep every other region.
    kept = [r for r in plan.regions if r.guid != LOG_REGION_GUID]
    region_blob = _S_REGION_HEADER.pack(REGION_SIGNATURE, 0, len(kept), b"\x00\x00\x00\x00")
    for region in kept:
        region_blob += _S_REGION_ENTRY.pack(
            region.guid.bytes_le,
            region.file_offset,
            region.length,
            region.required,
        )
    region_blob += b"\x00" * (ALIGNMENT - len(region_blob))
    checksum = crc32c(region_blob)
    region_blob = (
        _S_REGION_HEADER.pack(REGION_SIGNATURE, checksum, len(kept), b"\x00\x00\x00\x00")
        + region_blob[_S_REGION_HEADER.size :]
    )
    out_fh.seek(REGION_SLOT_1)
    out_fh.write(region_blob)
    out_fh.seek(REGION_SLOT_2)
    out_fh.write(region_blob)

    # Both header slots become clean headers with strictly increasing sequence
    # numbers; slot 2 wins, matching the usual double-buffer convention.
    new_guid = uuid.uuid4().bytes_le
    for slot_index, slot in enumerate(plan.header_slot_offsets):
        sequence = base_sequence + slot_index + 1
        slot_blob = _S_HEADER.pack(
            HEADER_SIGNATURE,
            0,  # checksum patched below
            sequence,
            new_guid,
            header.data_write_guid,
            ZERO_GUID,
            0,  # log_version
            header.version,
            0,  # log_length
            0,  # log_offset
        ) + b"\x00" * (ALIGNMENT - _S_HEADER.size)
        checksum = crc32c(slot_blob)
        slot_blob = slot_blob[:4] + _S_U32.pack(checksum) + slot_blob[8:]
        out_fh.seek(slot)
        out_fh.write(slot_blob)


# ---------------------------------------------------------------------------
# Phase 3: independent verification of the finished image
# ---------------------------------------------------------------------------


def _verify_output(path: Path, plan: RecoveryPlan) -> None:
    """Re-parse the output file and assert it is a clean, self-consistent VHDX."""
    with path.open("rb") as fh:
        file_size = fh.seek(0, os.SEEK_END)
        if abs(file_size - plan.file_size) > MB:
            raise VHDXReplayError(
                f"{path}: output size 0x{file_size:x} differs from input 0x{plan.file_size:x} by more than 1 MiB"
            )
        _validate_file_identifier(fh, path)
        headers = _validate_headers(fh, path)
        active = max(headers, key=lambda h: h.sequence_number)
        if active.log_guid != ZERO_GUID or active.log_length != 0 or active.log_offset != 0:
            raise VHDXReplayError(f"{path}: output header still references a pending log")
        regions = _validate_region_tables(fh, path, file_size)
        if any(r.guid == LOG_REGION_GUID for r in regions):
            raise VHDXReplayError(f"{path}: output region table still contains the log region")
        # All replayed targets must land inside the new file.
        for entry in plan.entries:
            for descriptor in entry.descriptors:
                if descriptor.target_offset + descriptor.length > file_size:
                    raise VHDXReplayError(f"{path}: replayed target 0x{descriptor.target_offset:x} exceeds output size")

    # Finally, the regular library must be able to open the image and read it.
    if plan.has_parent:
        vhdx = VHDX(path)  # locator rules resolve the verified parent
        if vhdx.parent is None:
            raise VHDXReplayError(f"{path}: recovered differencing disk lost its parent linkage")
    else:
        vhdx = VHDX(path)
    if vhdx.size == 0:
        raise VHDXReplayError(f"{path}: recovered image reports a zero virtual size")
