# References:
# - [MS-VHDX] https://docs.microsoft.com/en-us/openspecs/windows_protocols/ms-vhdx/83e061f8-f6e2-4de1-91bd-5d518a43d477

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final
from uuid import UUID

from dissect.util.stream import AlignedStream

from dissect.hypervisor.disk.c_vhdx import (
    ALIGNMENT,
    BAT_REGION_GUID,
    FILE_PARAMETERS_GUID,
    LOGICAL_SECTOR_SIZE_GUID,
    MB,
    METADATA_REGION_GUID,
    PARENT_LOCATOR_GUID,
    PHYSICAL_SECTOR_SIZE_GUID,
    VHDX_PARENT_LOCATOR_GUID,
    VIRTUAL_DISK_ID_GUID,
    VIRTUAL_DISK_SIZE_GUID,
    c_vhdx,
)
from dissect.hypervisor.exceptions import InvalidSignature, InvalidVirtualDisk, VHDXRebaseError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

log = logging.getLogger(__name__)
log.setLevel(os.getenv("DISSECT_LOG_VHDX", "CRITICAL"))

# A parent locator stores the parent's virtual disk id under this key so that the
# identity of the parent can be verified when a differencing disk is opened.
PARENT_LINKAGE_KEY = "parent_linkage_id"


class VHDX(AlignedStream):
    """Hyper-V VHDX implementation.

    Supports fixed, dynamic and differencing VHDX files.

    Currently, differencing VHDX files must be passed as a pathlib.Path object, with
    the parent VHDX in the same directory, or the registered absolute directory.
    """

    def __init__(self, fh: BinaryIO | Path | str, parent: VHDX | None = None):
        if hasattr(fh, "read"):
            name = getattr(fh, "name", None)
            path = Path(name) if name else None
        else:
            if not isinstance(fh, Path):
                fh = Path(fh)
            path = fh
            fh = path.open("rb")

        self.fh = fh
        self.path = path

        self.file_identifier = c_vhdx.file_identifier(fh)
        if self.file_identifier.signature != b"vhdxfile":
            raise InvalidSignature(f"Invalid file identifier signature: {self.file_identifier.signature}")

        fh.seek(1 * ALIGNMENT)
        header1 = c_vhdx.header(fh)
        fh.seek(2 * ALIGNMENT)
        header2 = c_vhdx.header(fh)

        self.header = header1 if header1.sequence_number > header2.sequence_number else header2
        self.headers = [header1, header2]

        if self.header.signature != b"head":
            raise InvalidSignature(f"Invalid header signature: {self.header.signature}")

        if self.header.log_guid != b"\x00" * 16:
            raise InvalidVirtualDisk(
                f"VHDX {_describe_path(path)} has a pending metadata log replay "
                f"(log_guid={UUID(bytes_le=self.header.log_guid)}); replay it before opening"
            )

        region_table1 = RegionTable(fh, 3 * ALIGNMENT)
        region_table2 = RegionTable(fh, 4 * ALIGNMENT)

        self.region_table = region_table1
        self.region_tables = [region_table1, region_table2]

        metadata_entry = self.region_table.get(METADATA_REGION_GUID)
        self.metadata = MetadataTable(fh, metadata_entry.file_offset, metadata_entry.length)

        self.size = self.metadata.get(VIRTUAL_DISK_SIZE_GUID)
        file_parameters = self.metadata.get(FILE_PARAMETERS_GUID)
        self.block_size = file_parameters.block_size
        self.has_parent = file_parameters.has_parent
        self.sector_size = self.metadata.get(LOGICAL_SECTOR_SIZE_GUID)
        self.id = UUID(bytes_le=self.metadata.get(VIRTUAL_DISK_ID_GUID).virtual_disk_id)
        self._sectors_per_block = self.block_size // self.sector_size
        self._chunk_ratio = ((2**23) * self.sector_size) // self.block_size

        self.parent = None
        self.parent_locator: ParentLocator = None
        if self.has_parent:
            self.parent_locator = self.metadata.get(PARENT_LOCATOR_GUID)
            if self.parent_locator.type != VHDX_PARENT_LOCATOR_GUID:
                raise ValueError(f"Unknown parent locator type: {self.parent_locator.type}")
            if parent is not None:
                if parent.path is not None:
                    # Duplicate the parent with an independent file handle; the
                    # read paths seek on a shared handle, so reusing the caller's
                    # instance would corrupt both streams' file positions.
                    parent = VHDX(parent.path)
                _verify_parent_linkage(parent, self.parent_locator.entries, self.path)
                self.parent = parent
            else:
                self.parent = open_parent(self.path.parent, self.parent_locator.entries)

        bat_entry = self.region_table.get(BAT_REGION_GUID)
        self.bat = BlockAllocationTable(self, bat_entry.file_offset)

        super().__init__(self.size)

    def read_sectors(self, sector: int, count: int) -> bytes:
        log.debug("VHDX::read_sectors(0x%x, 0x%x)", sector, count)
        sectors_read = []

        while count > 0:
            read_count = min(count, self._sectors_per_block)
            read_size = read_count * self.sector_size
            block, sector_in_block = divmod(sector, self._sectors_per_block)
            bat_entry = self.bat.pb(block)
            if bat_entry.state == c_vhdx.PAYLOAD_BLOCK_NOT_PRESENT:
                # The block is not present in this file
                # If we have a parent, read it from there, otherwise keep it empty
                if self.parent:
                    sectors_read.append(self.parent.read_sectors(sector, read_count))
                else:
                    sectors_read.append(b"\x00" * read_size)
            elif bat_entry.state in (
                c_vhdx.PAYLOAD_BLOCK_UNDEFINED,
                c_vhdx.PAYLOAD_BLOCK_ZERO,
                c_vhdx.PAYLOAD_BLOCK_UNMAPPED,
            ):
                # The block is not allocated at all
                # Keep it empty
                sectors_read.append(b"\x00" * read_size)
            elif bat_entry.state == c_vhdx.PAYLOAD_BLOCK_FULLY_PRESENT:
                # The block is fully present in this file
                # Read everything from this file.
                self.fh.seek((bat_entry.file_offset_mb * MB) + (sector_in_block * self.sector_size))
                sectors_read.append(self.fh.read(read_size))
            elif bat_entry.state == c_vhdx.PAYLOAD_BLOCK_PARTIALLY_PRESENT:
                # The block is only partially present in this file
                # Read the sector bitmap to know what to read from this file and what to read from the parent
                sector_bitmap_entry = self.bat.sb(block)

                # A chunk is a group of blocks, the amount of which is determined by the chunk ratio
                # The sector bitmap spans an entire chunk, so we calculate the absolute sector number
                # in the chunk we're in.
                block_in_chunk = block % self._chunk_ratio
                sector_in_chunk = (block_in_chunk * self._sectors_per_block) + sector_in_block

                # The bitmap is packed one bit per sector; load the full byte range
                # covering the requested sectors, starting at the byte holding the
                # first sector so bit index zero matches the first requested sector.
                # This is read before any payload data so later payload seeks on the
                # shared file handle cannot disturb the bitmap read on a subsequent call.
                first_byte_idx, bit_idx = divmod(sector_in_chunk, 8)
                bitmap_byte_count = (bit_idx + read_count + 7) // 8
                self.fh.seek((sector_bitmap_entry.file_offset_mb * MB) + first_byte_idx)
                sector_bitmap = self.fh.read(bitmap_byte_count)

                # Calculate runs from the bitmap and read from the correct source
                relative_sector = 0
                for run_type, run_count in _iter_partial_runs(sector_bitmap, bit_idx, read_count):
                    if run_type == 0:
                        # Read from parent
                        sectors_read.append(self.parent.read_sectors(sector + relative_sector, run_count))
                    else:
                        # Read from this file
                        # Here we are calculating relative to the block again
                        self.fh.seek(
                            (bat_entry.file_offset_mb * MB) + ((sector_in_block + relative_sector) * self.sector_size)
                        )
                        sectors_read.append(self.fh.read(run_count * self.sector_size))

                    relative_sector += run_count

            sector += read_count
            count -= read_count

        return b"".join(sectors_read)

    def _read(self, offset: int, length: int) -> bytes:
        sector = offset // self.sector_size
        count = (length + self.sector_size - 1) // self.sector_size

        return self.read_sectors(sector, count)


class RegionTable:
    def __init__(self, fh: BinaryIO, offset: int):
        self.fh = fh
        self.offset = offset

        fh.seek(offset)
        self.header = c_vhdx.region_table_header(fh)
        if self.header.signature != b"regi":
            raise InvalidSignature(f"Invalid region table signature: {self.header.signature}")

        self.entries = c_vhdx.region_table_entry[self.header.entry_count](fh)
        self.lookup = {UUID(bytes_le=e.guid): e for e in self.entries}

    def get(self, guid: UUID, required: bool = True) -> c_vhdx.region_table_entry | None:
        data = self.lookup.get(guid)
        if not data and required:
            raise InvalidVirtualDisk(f"Missing required region: {guid}")
        return data


class BlockAllocationTable:
    def __init__(self, vhdx: VHDX, offset: int):
        self.vhdx = vhdx
        self.offset = offset
        self.chunk_ratio = vhdx._chunk_ratio

        self._pb_count = (vhdx.size + vhdx.block_size - 1) // vhdx.block_size
        self._sb_count = (self._pb_count + self.chunk_ratio - 1) // self.chunk_ratio

        if vhdx.parent:
            self.entry_count = self._sb_count * (self.chunk_ratio + 1)
        else:
            self.entry_count = self._pb_count + ((self._pb_count - 1) // self.chunk_ratio)

        self.get = lru_cache(4096)(self.get)

    def get(self, entry: int) -> c_vhdx.bat_entry:
        """Get a BAT entry."""
        if entry + 1 > self.entry_count:
            raise ValueError(f"Invalid entry for BAT lookup: {entry} (max entry is {self.entry_count - 1})")

        self.vhdx.fh.seek(self.offset + entry * 8)
        return c_vhdx.bat_entry(self.vhdx.fh)

    def pb(self, block: int) -> c_vhdx.bat_entry:
        """Get a payload block entry for a given block."""
        # Calculate how many interleaved sector bitmap entries there must be for this block
        sb_entries = block // self.chunk_ratio
        return self.get(block + sb_entries)

    def sb(self, block: int) -> c_vhdx.bat_entry:
        """Get a sector bitmap entry for a given block."""
        # Calculate how many interleaved sector bitmap entries there must be for this block
        num_sb = block // self.chunk_ratio
        return self.get(((num_sb + 1) * self.chunk_ratio) + num_sb)


class ParentLocator:
    def __init__(self, fh: BinaryIO):
        self.fh = fh
        self.offset = fh.tell()
        self.header = c_vhdx.parent_locator_header(fh)
        self.type = UUID(bytes_le=self.header.locator_type)
        self._entries = c_vhdx.parent_locator_entry[self.header.key_value_count](fh)

        self.entries: dict[str, str] = {}
        for entry in self._entries:
            fh.seek(self.offset + entry.key_offset)
            key = fh.read(entry.key_length).decode("utf-16-le")
            fh.seek(self.offset + entry.value_offset)
            value = fh.read(entry.value_length).decode("utf-16-le")

            self.entries[key] = value


class MetadataTable:
    METADATA_MAP: Final[dict[UUID, Callable[[BinaryIO], Any]]] = {
        FILE_PARAMETERS_GUID: c_vhdx.file_parameters,
        VIRTUAL_DISK_SIZE_GUID: c_vhdx.virtual_disk_size,
        VIRTUAL_DISK_ID_GUID: c_vhdx.virtual_disk_id,
        LOGICAL_SECTOR_SIZE_GUID: c_vhdx.logical_sector_size,
        PHYSICAL_SECTOR_SIZE_GUID: c_vhdx.physical_sector_size,
        PARENT_LOCATOR_GUID: ParentLocator,
    }

    def __init__(self, fh: BinaryIO, offset: int, length: int):
        self.fh = fh
        self.offset = offset
        self.length = length

        fh.seek(offset)
        self.header = c_vhdx.metadata_table_header(fh)
        if self.header.signature != b"metadata":
            raise InvalidSignature(f"Invalid metadata table signature: {self.header.signature}")

        self.entries = c_vhdx.metadata_table_entry[self.header.entry_count](fh)

        self.lookup = {}
        for entry in self.entries:
            item_id = UUID(bytes_le=entry.item_id)

            fh.seek(self.offset + entry.offset)
            value = self.METADATA_MAP[item_id](fh)
            self.lookup[item_id] = value

    def get(self, guid: UUID, required: bool = True) -> Any | None:
        data = self.lookup.get(guid)
        if not data and required:
            raise InvalidVirtualDisk(f"Missing required region: {guid}")
        return data


def _iter_partial_runs(bitmap: bytes, start_idx: int, length: int) -> Iterator[tuple[int, int]]:
    """Yield ``(run_type, run_count)`` runs for ``length`` sectors in a bitmap.

    The first byte of ``bitmap`` is inspected starting at bit ``start_idx``; all
    subsequent bytes are inspected from bit zero. A set bit represents a sector
    present in the differencing disk, an unset bit a sector inherited from the
    parent.
    """
    if length <= 0:
        return

    current_type = (bitmap[0] >> start_idx) & 1
    current_count = 0

    for byte_idx, byte in enumerate(bitmap):
        first_bit = start_idx if byte_idx == 0 else 0
        for bit_idx in range(first_bit, 8):
            sector_type = (byte >> bit_idx) & 1
            if sector_type == current_type:
                current_count += 1
            else:
                yield (current_type, current_count)
                current_type = sector_type
                current_count = 1

            length -= 1
            if length == 0:
                if current_count:
                    yield (current_type, current_count)
                return

    if current_count:
        yield (current_type, current_count)


def _verify_parent_linkage(parent: VHDX, locator: dict[str, str], child_path: Path | None) -> None:
    """Verify that ``parent`` is the disk registered in the child's parent locator.

    The primary check compares the parent's virtual disk id against the
    ``parent_linkage_id`` recorded in the locator. Older differencing disks may not
    have that key, in which case the registered file name is used as a fallback.
    """
    registered_id = locator.get(PARENT_LINKAGE_KEY)
    if registered_id is not None:
        try:
            registered_uuid = UUID(registered_id)
        except ValueError:
            registered_uuid = None
        if registered_uuid is not None and registered_uuid != parent.id:
            raise VHDXRebaseError(
                f"Parent identity mismatch for differencing disk {_describe_path(child_path)}: "
                f"locator registers parent with virtual disk id {registered_uuid} but "
                f"{_describe_path(parent.path)} has virtual disk id {parent.id}"
            )
        return

    registered_name = locator.get("relative_path")
    if (
        registered_name is not None
        and parent.path is not None
        and Path(registered_name.replace("\\", "/")).name != parent.path.name
    ):
        raise VHDXRebaseError(
            f"Parent identity mismatch for differencing disk {_describe_path(child_path)}: "
            f"locator registers parent file {registered_name!r} but "
            f"{_describe_path(parent.path)} was provided"
        )


def _describe_path(path: Path | None) -> str:
    return str(path) if path is not None else "<file-like object>"


def open_parent(path: Path, locator: dict[str, str]) -> VHDX:
    try:
        filepath = path.joinpath(locator["relative_path"].replace("\\", "/"))
        if not filepath.exists():
            filepath = path.joinpath("/" + locator["absolute_win32_path"].replace("\\", "/"))
        parent = VHDX(filepath)
        _verify_parent_linkage(parent, locator, None)
    except VHDXRebaseError:
        raise
    except Exception as e:
        raise IOError(f"Failed to open parent disk with locator {locator} from path {path}: {e}")
    else:
        return parent


# ---------------------------------------------------------------------------
# VHDX differencing disk rebasing
# ---------------------------------------------------------------------------

# Output differencing disks use the smallest block size allowed by the VHDX
# specification. This keeps the amount of payload data that has to travel with
# the differencing disk small.
REBASE_BLOCK_SIZE: Final = 1 * MB

# CRC-32C (Castagnoli), the checksum algorithm used by the VHDX format.
_CRC32C_POLY = 0x82F63B78
_CRC32C_TABLE = []
for _crc_i in range(256):
    _crc = _crc_i
    for _ in range(8):
        _crc = (_crc >> 1) ^ _CRC32C_POLY if _crc & 1 else _crc >> 1
    _CRC32C_TABLE.append(_crc)
del _crc_i, _crc, _


def _crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _is_range_readable(fh: BinaryIO, offset: int, length: int) -> bool:
    """Check that a full byte range can be read from a regular file handle."""
    if length <= 0:
        return True
    fh.seek(offset)
    return len(fh.read(length)) == length


def _label(path: Path, label: str) -> str:
    return f"{label} ({path})"


def _open_for_rebase(path: Path | str, label: str) -> VHDX:
    """Open a VHDX for a rebase operation, tagging any error with the input path."""
    path = Path(path)
    try:
        return VHDX(path)
    except VHDXRebaseError:
        raise
    except Exception as e:
        raise VHDXRebaseError(f"Failed to decode {label} ({path}): {e}") from e


def _validate_vhdx(vhdx: VHDX, label: str, expect_parent: bool) -> None:
    """Fully validate a rebasing input, including every referenced on-disk region.

    All validation happens before the output file is created, so a corrupt input
    never results in a partially written result.
    """
    name = _label(vhdx.path, label)
    fh = vhdx.fh
    file_size = fh.seek(0, os.SEEK_END)

    if vhdx.header.signature != b"head":
        raise VHDXRebaseError(f"Invalid VHDX header signature in {name}")
    if vhdx.header.log_guid != b"\x00" * 16 or vhdx.header.log_length != 0:
        raise VHDXRebaseError(f"{name} contains a pending log replay, which is not supported")
    if vhdx.sector_size != 512:
        raise VHDXRebaseError(f"{name} does not use a 512 byte logical sector size")
    if vhdx.has_parent != expect_parent:
        if expect_parent:
            raise VHDXRebaseError(f"{name} is not a differencing VHDX")
        raise VHDXRebaseError(f"{name} must be a VHDX without a parent")

    for region_table in vhdx.region_tables:
        if region_table.header.signature != b"regi":
            raise VHDXRebaseError(f"Invalid region table signature in {name}")
        for entry in region_table.entries:
            end = entry.file_offset + entry.length
            if entry.file_offset >= file_size or end > file_size:
                raise VHDXRebaseError(
                    f"Region reference in {name} extends beyond the file: "
                    f"offset 0x{entry.file_offset:x} length 0x{entry.length:x}, file size 0x{file_size:x}"
                )

    metadata_entry = vhdx.region_table.get(METADATA_REGION_GUID)
    metadata_end = metadata_entry.file_offset + metadata_entry.length
    if metadata_end > file_size:
        raise VHDXRebaseError(f"Metadata region in {name} extends beyond the file")
    if vhdx.has_parent:
        locator = vhdx.parent_locator
        # Locator key/value offsets are relative to the start of the locator itself.
        metadata_start = metadata_entry.file_offset
        metadata_end = metadata_entry.file_offset + metadata_entry.length
        for entry in locator._entries:
            for offset, length in (
                (entry.key_offset, entry.key_length),
                (entry.value_offset, entry.value_length),
            ):
                absolute_end = locator.offset + offset + length
                if absolute_end > metadata_end or locator.offset + offset < metadata_start:
                    raise VHDXRebaseError(f"Parent locator entry in {name} references data outside the metadata region")
                if absolute_end > file_size:
                    raise VHDXRebaseError(f"Parent locator entry in {name} references data beyond the file")

    bat_entry = vhdx.region_table.get(BAT_REGION_GUID)
    if bat_entry.file_offset + vhdx.bat.entry_count * 8 > bat_entry.file_offset + bat_entry.length:
        raise VHDXRebaseError(f"Block allocation table in {name} is truncated")
    if bat_entry.file_offset + bat_entry.length > file_size:
        raise VHDXRebaseError(f"Block allocation table in {name} extends beyond the file")

    valid_payload_states = {
        c_vhdx.PAYLOAD_BLOCK_NOT_PRESENT,
        c_vhdx.PAYLOAD_BLOCK_UNDEFINED,
        c_vhdx.PAYLOAD_BLOCK_ZERO,
        c_vhdx.PAYLOAD_BLOCK_UNMAPPED,
        c_vhdx.PAYLOAD_BLOCK_FULLY_PRESENT,
        c_vhdx.PAYLOAD_BLOCK_PARTIALLY_PRESENT,
    }

    for block in range(vhdx.bat._pb_count):
        entry = vhdx.bat.pb(block)
        if entry.state not in valid_payload_states:
            raise VHDXRebaseError(f"Invalid payload block state {entry.state} in {name}")

        if entry.state == c_vhdx.PAYLOAD_BLOCK_FULLY_PRESENT:
            start = entry.file_offset_mb * MB
            if start % MB:
                raise VHDXRebaseError(f"Payload block in {name} is not aligned on a megabyte boundary")
            if start + vhdx.block_size > file_size or not _is_range_readable(fh, start, vhdx.block_size):
                raise VHDXRebaseError(
                    f"Payload block {block} in {name} references data beyond the file: "
                    f"offset 0x{start:x}, file size 0x{file_size:x}"
                )

        elif entry.state == c_vhdx.PAYLOAD_BLOCK_PARTIALLY_PRESENT:
            start = entry.file_offset_mb * MB
            if start % MB or start + vhdx.block_size > file_size:
                raise VHDXRebaseError(f"Partial payload block {block} in {name} references data beyond the file")
            if not _is_range_readable(fh, start, vhdx.block_size):
                raise VHDXRebaseError(f"Partial payload block {block} in {name} is truncated")

            bitmap_entry = vhdx.bat.sb(block)
            if bitmap_entry.state != c_vhdx.SB_BLOCK_PRESENT:
                raise VHDXRebaseError(f"Partial payload block {block} in {name} has no present sector bitmap entry")
            bitmap_start = bitmap_entry.file_offset_mb * MB
            # A sector bitmap covers one full chunk of blocks.
            bitmap_length = min(
                vhdx._chunk_ratio,
                vhdx.bat._pb_count - (block // vhdx._chunk_ratio) * vhdx._chunk_ratio,
            ) * (vhdx._sectors_per_block // 8)
            if bitmap_start % MB or bitmap_start + bitmap_length > file_size:
                raise VHDXRebaseError(f"Sector bitmap for block {block} in {name} references data beyond the file")
            fh.seek(bitmap_start)
            bitmap = fh.read(bitmap_length)
            if len(bitmap) != bitmap_length:
                raise VHDXRebaseError(f"Sector bitmap for block {block} in {name} is truncated")


def rebase_vhdx(
    old_child: Path | str,
    old_parent: Path | str,
    new_parent: Path | str,
    output: Path | str,
) -> Path:
    """Rebase a differencing VHDX onto a replacement parent VHDX.

    The resulting differencing disk preserves every byte visible through the
    ``old_child`` -> ``old_parent`` chain, but resolves its data against
    ``new_parent`` instead. The three input files are opened read-only and are
    never modified. The output is written atomically: it is only created at
    ``output`` after all inputs have been decoded and validated, so a failure
    leaves no partial result behind and a later call in the same process can
    still succeed.

    Args:
        old_child: The differencing VHDX that currently depends on ``old_parent``.
        old_parent: The parentless VHDX registered as the parent of ``old_child``.
        new_parent: The parentless VHDX that should back the resulting disk.
        output: A path that does not yet exist; the rebase result is written here.

    Returns:
        The path of the newly created differencing VHDX.
    """
    old_child_path = Path(old_child)
    old_parent_path = Path(old_parent)
    new_parent_path = Path(new_parent)
    output_path = Path(output)

    if not old_child_path.is_file():
        raise VHDXRebaseError(f"Old differencing disk does not exist: {old_child_path}")
    if not old_parent_path.is_file():
        raise VHDXRebaseError(f"Original parent disk does not exist: {old_parent_path}")
    if not new_parent_path.is_file():
        raise VHDXRebaseError(f"New parent disk does not exist: {new_parent_path}")
    if output_path.exists():
        raise VHDXRebaseError(f"Output path already exists: {output_path}")

    original_parent = _open_for_rebase(old_parent_path, "original parent disk")
    _validate_vhdx(original_parent, "original parent disk", expect_parent=False)

    new_base = _open_for_rebase(new_parent_path, "new parent disk")
    _validate_vhdx(new_base, "new parent disk", expect_parent=False)

    # Opening the child with an explicit parent also verifies that the provided
    # original parent matches the identity registered in the child's locator. The
    # constructor opens a private handle for the parent.
    try:
        child = VHDX(old_child_path, parent=original_parent)
    except VHDXRebaseError:
        raise
    except Exception as e:
        raise VHDXRebaseError(f"Failed to decode old differencing disk ({old_child_path}): {e}") from e
    _validate_vhdx(child, "old differencing disk", expect_parent=True)

    if child.sector_size != original_parent.sector_size or child.sector_size != new_base.sector_size:
        raise VHDXRebaseError("The three input VHDX files do not share the same logical sector size")
    if child.size != original_parent.size or child.size != new_base.size:
        raise VHDXRebaseError("The three input VHDX files do not have the same virtual size")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "w+b") as tmp_fh:
            _write_rebased_vhdx(tmp_fh, child, new_base, new_parent_path.name)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        tmp_path.replace(output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return output_path


def _write_rebased_vhdx(fh: BinaryIO, child: VHDX, new_base: VHDX, new_parent_name: str) -> None:
    """Encode the rebased differencing disk into an open file handle."""
    block_size = REBASE_BLOCK_SIZE
    sector_size = child.sector_size
    virtual_size = child.size
    block_count = (virtual_size + block_size - 1) // block_size
    chunk_ratio = ((2**23) * sector_size) // block_size
    sb_count = (block_count + chunk_ratio - 1) // chunk_ratio
    bat_entry_count = sb_count * (chunk_ratio + 1)

    # Fixed on-disk layout: all structures up to and including the BAT occupy the
    # first three megabytes, payload blocks are allocated afterwards on 1 MiB
    # boundaries.
    file_identifier_offset = 0
    header_offset = 1 * ALIGNMENT
    region_table_offset = 3 * ALIGNMENT
    metadata_offset = 1 * MB
    bat_offset = 2 * MB
    first_payload_offset = 3 * MB

    # File identifier
    fh.seek(file_identifier_offset)
    fh.write(c_vhdx.file_identifier(signature=b"vhdxfile").dumps())
    fh.write(b"\x00" * (ALIGNMENT - fh.tell()))

    # Header (only the first header slot is active)
    header = c_vhdx.header(
        signature=b"head",
        checksum=0,
        sequence_number=1,
        file_write_guid=uuid.uuid4().bytes_le,
        data_write_guid=uuid.uuid4().bytes_le,
        log_guid=b"\x00" * 16,
        log_version=0,
        version=1,
        log_length=0,
        log_offset=0,
    )
    header_data = header.dumps()
    checksum = _crc32c(header_data + b"\x00" * (ALIGNMENT - len(header_data)))
    header.checksum = checksum
    fh.seek(header_offset)
    fh.write(header.dumps())
    fh.write(b"\x00" * (ALIGNMENT - len(header_data)))
    # The second header slot stays inactive (zeroed).
    fh.write(b"\x00" * ALIGNMENT)

    # Metadata region: build its contents first so the length is known.
    metadata_blob = _build_metadata(virtual_size, block_size, new_base.id, new_parent_name)
    metadata_length = len(metadata_blob)

    region_entries = [
        c_vhdx.region_table_entry(
            guid=METADATA_REGION_GUID.bytes_le,
            file_offset=metadata_offset,
            length=max(metadata_length, ALIGNMENT),
            required=1,
        ),
        c_vhdx.region_table_entry(
            guid=BAT_REGION_GUID.bytes_le,
            file_offset=bat_offset,
            length=1 * MB,
            required=1,
        ),
    ]
    region_table = c_vhdx.region_table_header(signature=b"regi", checksum=0, entry_count=len(region_entries))
    region_blob = region_table.dumps() + b"".join(entry.dumps() for entry in region_entries)
    region_blob += b"\x00" * (ALIGNMENT - len(region_blob))
    region_checksum = _crc32c(region_blob)
    region_table.checksum = region_checksum
    region_blob = region_table.dumps() + b"".join(entry.dumps() for entry in region_entries)
    region_blob += b"\x00" * (ALIGNMENT - len(region_blob))

    fh.seek(region_table_offset)
    fh.write(region_blob)
    # The second region table slot is an identical copy.
    fh.write(region_blob)

    fh.seek(metadata_offset)
    fh.write(metadata_blob)
    fh.write(b"\x00" * (max(metadata_length, ALIGNMENT) - metadata_length))

    # Compare the visible bytes of the old chain against the new parent one block
    # at a time and allocate payload blocks only where they differ.
    bat_entries: dict[int, c_vhdx.bat_entry] = {}
    next_payload_offset = first_payload_offset
    for block in range(block_count):
        block_offset = block * block_size
        read_length = min(block_size, virtual_size - block_offset)

        child.seek(block_offset)
        old_data = child.read(read_length)
        new_base.seek(block_offset)
        new_data = new_base.read(read_length)
        if old_data == new_data:
            # Everything the old chain shows here is already provided by the new parent.
            continue

        if not any(old_data):
            # The old chain explicitly shows zeros; PAYLOAD_BLOCK_ZERO needs no payload.
            bat_entries[block] = c_vhdx.bat_entry(state=c_vhdx.PAYLOAD_BLOCK_ZERO, file_offset_mb=0)
            continue

        payload_offset = next_payload_offset
        next_payload_offset += 1 * MB
        fh.seek(payload_offset)
        fh.write(old_data)
        if read_length < block_size:
            fh.write(b"\x00" * (block_size - read_length))
        bat_entries[block] = c_vhdx.bat_entry(
            state=c_vhdx.PAYLOAD_BLOCK_FULLY_PRESENT,
            file_offset_mb=payload_offset // MB,
        )

    # Encode the BAT, interleaving sector bitmap slots (all unused because the
    # output only contains zero and fully present blocks).
    fh.seek(bat_offset)
    written = 0
    for index in range(bat_entry_count):
        block = index - (index // (chunk_ratio + 1))
        is_sb_slot = index % (chunk_ratio + 1) == chunk_ratio
        if is_sb_slot:
            entry = c_vhdx.bat_entry(state=c_vhdx.SB_BLOCK_NOT_PRESENT, file_offset_mb=0)
        else:
            entry = bat_entries.get(block, c_vhdx.bat_entry(state=c_vhdx.PAYLOAD_BLOCK_NOT_PRESENT))
        fh.write(entry.dumps())
        written += 8
    fh.write(b"\x00" * (1 * MB - written))


def _build_metadata(virtual_size: int, block_size: int, parent_id: UUID, parent_name: str) -> bytes:
    """Build the metadata region of a differencing VHDX, including the locator."""
    entry_header_size = len(c_vhdx.metadata_table_header().dumps())

    # Parent locator key/value pairs, encoded as UTF-16-LE without trailing NULs
    # so the existing ParentLocator parser round-trips them cleanly.
    locator_pairs = [
        ("relative_path", parent_name),
        ("absolute_win32_path", f"\\?\\C:\\{parent_name}"),
        (PARENT_LINKAGE_KEY, str(parent_id)),
    ]
    locator_kv = b""
    locator_entries = []
    # Key/value offsets are relative to the start of the whole parent locator, so
    # account for its header and entry table.
    locator_prefix_size = len(c_vhdx.parent_locator_header().dumps())
    locator_prefix_size += len(locator_pairs) * len(c_vhdx.parent_locator_entry().dumps())
    for key, value in locator_pairs:
        key_data = key.encode("utf-16-le")
        value_data = value.encode("utf-16-le")
        key_offset = locator_prefix_size + len(locator_kv)
        locator_kv += key_data
        value_offset = locator_prefix_size + len(locator_kv)
        locator_kv += value_data
        locator_entries.append(
            c_vhdx.parent_locator_entry(
                key_offset=key_offset,
                value_offset=value_offset,
                key_length=len(key_data),
                value_length=len(value_data),
            )
        )

    locator_header = c_vhdx.parent_locator_header(
        locator_type=VHDX_PARENT_LOCATOR_GUID.bytes_le,
        reserved=0,
        key_value_count=len(locator_entries),
    )
    locator_blob = locator_header.dumps() + b"".join(entry.dumps() for entry in locator_entries) + locator_kv

    file_parameters = c_vhdx.file_parameters(block_size=block_size, has_parent=1)
    virtual_disk_id = c_vhdx.virtual_disk_id(virtual_disk_id=uuid.uuid4().bytes_le)
    logical_sector_size = c_vhdx.logical_sector_size(512)
    physical_sector_size = c_vhdx.physical_sector_size(4096)
    size_item = c_vhdx.virtual_disk_size(virtual_size)

    items = [
        (FILE_PARAMETERS_GUID, file_parameters.dumps(), True),
        (VIRTUAL_DISK_SIZE_GUID, size_item.dumps(), True),
        (VIRTUAL_DISK_ID_GUID, virtual_disk_id.dumps(), True),
        (LOGICAL_SECTOR_SIZE_GUID, logical_sector_size.dumps(), True),
        (PHYSICAL_SECTOR_SIZE_GUID, physical_sector_size.dumps(), True),
        (PARENT_LOCATOR_GUID, locator_blob, False),
    ]

    cursor = entry_header_size + len(items) * len(c_vhdx.metadata_table_entry().dumps())
    table_entries = []
    item_blobs = []
    for item_guid, item_data, is_required in items:
        if cursor % 8:
            padding = 8 - (cursor % 8)
            item_blobs.append(b"\x00" * padding)
            cursor += padding
        table_entries.append(
            c_vhdx.metadata_table_entry(
                item_id=item_guid.bytes_le,
                offset=cursor,
                length=len(item_data),
                is_user=0,
                is_virtual_disk=1,
                is_required=1 if is_required else 0,
            )
        )
        item_blobs.append(item_data)
        cursor += len(item_data)

    table_header = c_vhdx.metadata_table_header(signature=b"metadata", entry_count=len(table_entries))
    return table_header.dumps() + b"".join(entry.dumps() for entry in table_entries) + b"".join(item_blobs)
