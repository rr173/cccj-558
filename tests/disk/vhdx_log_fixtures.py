"""Generator for VHDX fixtures carrying a dirty metadata log.

The regular :class:`~tests.disk.vhdx_fixtures.VHDXBuilder` only produces clean
disks. Recovery tests need images whose header points at an 8 MiB log region
containing many interleaved commits plus a power-loss tail fragment. This
module builds those images from scratch with explicit control over every log
entry and byte, and keeps a mirror of the confirmed logical state so tests can
prove byte-exact recovery without trusting the implementation under test.

The writer models Hyper-V's crash semantics: complete entries are checksummed
and marked flushed; the final entry is deliberately cut mid-write.
"""

from __future__ import annotations

import struct
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from dissect.hypervisor.disk.c_vhdx import (
    ALIGNMENT,
    BAT_REGION_GUID,
    LOG_REGION_GUID,
    MB,
    METADATA_REGION_GUID,
    c_vhdx,
)
from dissect.hypervisor.disk.vhdx import _crc32c
from dissect.hypervisor.disk.vhdx_replay import (
    HEADER_SLOT_1,
    HEADER_SLOT_2,
    LOG_DESCRIPTOR_SIGNATURE,
    LOG_ENTRY_SIGNATURE,
    LOG_SECTOR,
    REGION_SLOT_1,
    REGION_SLOT_2,
    ZERO_GUID,
    crc32c,
)
from tests.disk.vhdx_fixtures import SECTOR_SIZE, VHDXBuilder

if TYPE_CHECKING:
    from uuid import UUID

S_HEADER = struct.Struct("<4sIQ16s16s16sHHIQ")
S_REGION_HEADER = struct.Struct("<4sII4s")
S_REGION_ENTRY = struct.Struct("<16sQII")
S_LOG_ENTRY = struct.Struct("<4sIIQQI28sB3s")
S_LOG_DESCRIPTOR = struct.Struct("<4sIQQ")

VIRTUAL_SIZE = 256 * MB
BLOCK_SIZE = 32 * MB
LOG_SIZE = 8 * MB
BLOCK_COUNT = VIRTUAL_SIZE // BLOCK_SIZE
CHUNK_RATIO = ((2**23) * SECTOR_SIZE) // BLOCK_SIZE


def encode_log_entry(
    sequence_number: int,
    writes: list[tuple[int, bytes]],
    *,
    tail_offset: int = 0,
    flushed: bool = True,
) -> bytes:
    """Encode one log entry containing grouped descriptor writes.

    ``writes`` is a list of ``(absolute_target_offset, data)`` pairs. Every
    data length is sector aligned. Descriptors occupy one 4 KiB sector and the
    data pages follow, each padded to a 4 KiB boundary.
    """
    descriptor_count = len(writes)
    descriptors = b""
    data_blob = b""
    for target, data in writes:
        # TrailingBytes is zero when the last page is full, otherwise it is the
        # count of valid bytes in the final partial page.
        remainder = len(data) % LOG_SECTOR
        trailing_bytes = remainder
        descriptors += S_LOG_DESCRIPTOR.pack(
            LOG_DESCRIPTOR_SIGNATURE,
            trailing_bytes,
            len(data),
            target,
        )
        data_blob += data
        if remainder:
            data_blob += b"\x00" * (LOG_SECTOR - remainder)
    # The 64 byte header and descriptors share the entry's first 4 KiB sector.
    if len(descriptors) > LOG_SECTOR - S_LOG_ENTRY.size:
        raise ValueError("too many descriptors to fit in the first log sector")
    first_sector_padding = LOG_SECTOR - S_LOG_ENTRY.size - len(descriptors)

    entry_length = LOG_SECTOR + len(data_blob)
    header_fields = (
        LOG_ENTRY_SIGNATURE,
        0,  # checksum patched below
        entry_length,
        tail_offset,
        sequence_number,
        descriptor_count,
        b"\x00" * 28,
        1 if flushed else 0,
        b"\x00" * 3,
    )
    header = S_LOG_ENTRY.pack(*header_fields)
    entry = header + descriptors + b"\x00" * first_sector_padding + data_blob
    checksum = crc32c(entry[:4] + b"\x00\x00\x00\x00" + entry[8:])
    checksummed_header = S_LOG_ENTRY.pack(
        LOG_ENTRY_SIGNATURE,
        checksum,
        entry_length,
        tail_offset,
        sequence_number,
        descriptor_count,
        b"\x00" * 28,
        1 if flushed else 0,
        b"\x00" * 3,
    )
    return checksummed_header + entry[S_LOG_ENTRY.size :]


class LoggedVHDXBuilder:
    """Builds a clean base VHDX, then appends a controlled metadata log."""

    def __init__(
        self,
        path: Path,
        *,
        has_parent: bool = False,
        parent_name: str | None = None,
        parent_id: UUID | None = None,
        disk_id: UUID | None = None,
    ):
        self.path = Path(path)
        self.has_parent = has_parent
        self.parent_name = parent_name
        self.parent_id = parent_id
        self.disk_id = disk_id or uuid.uuid4()
        # Confirmed block state: block index -> (full block bytes, bitmap bytes or None)
        self.blocks: dict[int, tuple[bytes, bytes | None] | str] = {}
        self._chunk_ratio = CHUNK_RATIO
        self._sectors_per_block = BLOCK_SIZE // SECTOR_SIZE
        self._pb_count = BLOCK_COUNT
        self._sb_count = (self._pb_count + CHUNK_RATIO - 1) // CHUNK_RATIO
        self.log_entries: list[bytes] = []
        self.log_offset = 0
        self.metadata_offset = 1 * MB
        self.bat_offset = 2 * MB
        self.data_start = 3 * MB
        self.log_region_offset = 0
        self._layout: dict[int, int] = {}
        self._bitmap_layout: dict[int, int] = {}
        self._payload_end = 0

    # -- state model --------------------------------------------------------

    def set_full_block(self, block: int, data: bytes) -> None:
        assert len(data) == BLOCK_SIZE
        self.blocks[block] = (data, None)

    def set_partial_block(self, block: int, data: bytes, bitmap: bytes) -> None:
        assert len(data) == BLOCK_SIZE
        assert len(bitmap) == BLOCK_SIZE // SECTOR_SIZE // 8
        self.blocks[block] = (data, bitmap)

    def set_zero_block(self, block: int) -> None:
        self.blocks[block] = "zero"

    def payload_offset(self, block: int) -> int:
        return self._layout[block]

    def bitmap_offset(self, chunk: int) -> int:
        return self._bitmap_layout[chunk]

    # -- clean base image ---------------------------------------------------

    def _compute_layout(self) -> None:
        cursor = self.data_start

        def mb_align(value: int) -> int:
            return ((value + MB - 1) // MB) * MB

        chunks = {
            block // CHUNK_RATIO
            for block, value in self.blocks.items()
            if value not in (None, "zero") and value[1] is not None
        }
        for chunk in sorted(chunks):
            self._bitmap_layout[chunk] = mb_align(cursor)
            cursor = self._bitmap_layout[chunk] + MB
        for block, value in self.blocks.items():
            if value in (None, "zero"):
                continue
            self._layout[block] = mb_align(cursor)
            cursor = self._layout[block] + mb_align(BLOCK_SIZE)
        self._payload_end = cursor
        self.log_region_offset = mb_align(cursor)

    def build_clean_base(self) -> Path:
        """Write the same image without a log region (the no-log reference)."""
        self._compute_layout()
        helper = VHDXBuilder(
            self.path,
            VIRTUAL_SIZE,
            BLOCK_SIZE,
            has_parent=self.has_parent,
            disk_id=self.disk_id,
        )
        for block, value in self.blocks.items():
            if value == "zero":
                helper.set_zero_block(block)
            else:
                data, bitmap = value
                if bitmap is None:
                    helper.set_full_block(block, data)
                else:
                    helper.set_partial_block(block, data, bitmap)
        if self.has_parent:
            helper.set_parent(self.parent_name, self.parent_id)
        return helper.build()

    def build_logged_base(self) -> Path:
        """Write the full image including an 8 MiB zeroed log region."""
        self._compute_layout()
        file_size = self.log_region_offset + LOG_SIZE
        bat_entry_count = (
            self._sb_count * (CHUNK_RATIO + 1)
            if self.has_parent
            else self._pb_count + ((self._pb_count - 1) // CHUNK_RATIO)
        )

        with self.path.open("w+b") as fh:
            # File identifier
            fh.write(c_vhdx.file_identifier(signature=b"vhdxfile").dumps())
            fh.write(b"\x00" * (ALIGNMENT - fh.tell()))

            self._write_headers(fh, with_log=True, base_sequence=2)
            self._write_region_tables(fh, with_log=True)
            self._write_metadata(fh)
            self._write_bat(fh, bat_entry_count)
            self._write_payload(fh)

            # Zeroed log region and any gap before it.
            fh.seek(self.log_region_offset)
            fh.write(b"\x00" * LOG_SIZE)
            fh.truncate(file_size)
        return self.path

    def _write_headers(self, fh: BinaryIO, *, with_log: bool, base_sequence: int) -> None:
        log_guid = LOG_REGION_GUID.bytes_le if with_log else ZERO_GUID
        log_length = LOG_SIZE if with_log else 0
        log_offset = self.log_region_offset if with_log else 0
        file_write_guid = uuid.uuid4().bytes_le
        data_write_guid = uuid.uuid4().bytes_le
        for slot, sequence in ((HEADER_SLOT_1, base_sequence - 1), (HEADER_SLOT_2, base_sequence)):
            header = S_HEADER.pack(
                b"head",
                0,
                sequence,
                file_write_guid,
                data_write_guid,
                log_guid,
                0,
                1,
                log_length,
                log_offset,
            )
            blob = header + b"\x00" * (ALIGNMENT - len(header))
            checksum = _crc32c(blob)
            blob = S_HEADER.pack(
                b"head",
                checksum,
                sequence,
                file_write_guid,
                data_write_guid,
                log_guid,
                0,
                1,
                log_length,
                log_offset,
            ) + b"\x00" * (ALIGNMENT - len(header))
            fh.seek(slot)
            fh.write(blob)

    def _write_region_tables(self, fh: BinaryIO, *, with_log: bool) -> None:
        entries = [
            (METADATA_REGION_GUID, self.metadata_offset, ALIGNMENT, 1),
            (BAT_REGION_GUID, self.bat_offset, 1 * MB, 1),
        ]
        if with_log:
            entries.append((LOG_REGION_GUID, self.log_region_offset, LOG_SIZE, 0))
        header = S_REGION_HEADER.pack(b"regi", 0, len(entries), b"\x00\x00\x00\x00")
        blob = header
        for guid, offset, length, required in entries:
            blob += S_REGION_ENTRY.pack(guid.bytes_le, offset, length, required)
        blob += b"\x00" * (ALIGNMENT - len(blob))
        checksum = _crc32c(blob)
        blob = S_REGION_HEADER.pack(b"regi", checksum, len(entries), b"\x00\x00\x00\x00") + blob[S_REGION_HEADER.size :]
        fh.seek(REGION_SLOT_1)
        fh.write(blob)
        fh.seek(REGION_SLOT_2)
        fh.write(blob)

    def _write_metadata(self, fh: BinaryIO) -> None:
        helper = VHDXBuilder.__new__(VHDXBuilder)
        helper.path = self.path
        helper.virtual_size = VIRTUAL_SIZE
        helper.block_size = BLOCK_SIZE
        helper.has_parent = self.has_parent
        helper.disk_id = self.disk_id
        helper.parent_name = self.parent_name
        helper.parent_id = self.parent_id
        metadata_blob = VHDXBuilder._build_metadata(helper)
        region_length = max(len(metadata_blob), ALIGNMENT)
        fh.seek(self.metadata_offset)
        fh.write(metadata_blob)
        fh.write(b"\x00" * (region_length - len(metadata_blob)))
        self.metadata_length = region_length
        self.metadata_blob = metadata_blob

    def _write_bat(self, fh: BinaryIO, entry_count: int) -> None:
        fh.seek(self.bat_offset)
        for index in range(entry_count):
            block = index - (index // (CHUNK_RATIO + 1))
            is_sb = self.has_parent and index % (CHUNK_RATIO + 1) == CHUNK_RATIO
            if is_sb:
                chunk = index // (CHUNK_RATIO + 1)
                if chunk in self._bitmap_layout:
                    entry = c_vhdx.bat_entry(
                        state=c_vhdx.SB_BLOCK_PRESENT,
                        file_offset_mb=self._bitmap_layout[chunk] // MB,
                    )
                else:
                    entry = c_vhdx.bat_entry(state=c_vhdx.SB_BLOCK_NOT_PRESENT)
            else:
                value = self.blocks.get(block)
                if value is None:
                    entry = c_vhdx.bat_entry(state=c_vhdx.PAYLOAD_BLOCK_NOT_PRESENT)
                elif value == "zero":
                    entry = c_vhdx.bat_entry(state=c_vhdx.PAYLOAD_BLOCK_ZERO)
                else:
                    _data, bitmap = value
                    state = (
                        c_vhdx.PAYLOAD_BLOCK_PARTIALLY_PRESENT
                        if bitmap is not None
                        else c_vhdx.PAYLOAD_BLOCK_FULLY_PRESENT
                    )
                    entry = c_vhdx.bat_entry(
                        state=state,
                        file_offset_mb=self._layout[block] // MB,
                    )
            fh.write(entry.dumps())
        fh.write(b"\x00" * (1 * MB - entry_count * 8))
        self.bat_entry_count = entry_count

    def _write_payload(self, fh: BinaryIO) -> None:
        for block, value in self.blocks.items():
            if value in (None, "zero"):
                continue
            data, bitmap = value
            fh.seek(self._layout[block])
            fh.write(data)
            if bitmap is not None:
                chunk = block // CHUNK_RATIO
                block_in_chunk = block % CHUNK_RATIO
                fh.seek(self._bitmap_layout[chunk] + block_in_chunk * (BLOCK_SIZE // SECTOR_SIZE // 8))
                fh.write(bitmap)

    # -- log commit modelling ----------------------------------------------

    def append_commit(self, sequence_number: int, writes: list[tuple[int, bytes]]) -> None:
        entry = encode_log_entry(sequence_number, writes)
        assert self.log_offset + len(entry) <= LOG_SIZE
        with self.path.open("r+b") as fh:
            fh.seek(self.log_region_offset + self.log_offset)
            fh.write(entry)
        self.log_entries.append(entry)
        self.log_offset += len(entry)

    def append_torn_tail(self, sequence_number: int, writes: list[tuple[int, bytes]]) -> int:
        """Write a torn final entry modelling power loss mid flush.

        The fragment is 4 KiB aligned at the end of the log region. Only its
        header sector physically fits before the boundary (the first data page
        is cut through), while the entry header still declares its full length,
        which therefore runs past the region end. The preceding gap is zeroed,
        so the walker reaches this terminal fragment, sees the declared length
        cross the boundary and classifies it as an incomplete entry that must
        never be applied. Returns the number of bytes physically written.
        """
        entry = encode_log_entry(sequence_number, writes)
        physical = LOG_SECTOR + SECTOR_SIZE
        assert physical < len(entry), "tail must be a real fragment"
        # Place the header sector as the last full 4 KiB sector of the region so
        # the declared length (header sector + data pages) always crosses it.
        self.log_offset = LOG_SIZE - LOG_SECTOR
        with self.path.open("r+b") as fh:
            fh.seek(self.log_region_offset + self.log_offset)
            # Only one header sector fits; the data page write is lost, exactly
            # like a crash during the flush.
            fh.write(entry[:LOG_SECTOR])
        self.log_offset = LOG_SIZE
        return LOG_SECTOR

    # -- helpers for choosing target offsets --------------------------------

    def bat_entry_offset(self, bat_index: int) -> int:
        return self.bat_offset + bat_index * 8

    def payload_sector_offset(self, block: int, sector: int) -> int:
        return self._layout[block] + sector * SECTOR_SIZE
