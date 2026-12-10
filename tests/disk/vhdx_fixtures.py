"""Minimal VHDX file generator used to construct rebasing test fixtures.

This is test-only infrastructure. It produces fully valid (if simple) fixed and
differencing VHDX files, including partially present payload blocks backed by
sector bitmaps. Files are written sequentially and are not sparse, so the
on-disk length of every generated file is deterministic.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import TYPE_CHECKING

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
from dissect.hypervisor.disk.vhdx import PARENT_LINKAGE_KEY, _crc32c

if TYPE_CHECKING:
    from uuid import UUID

SECTOR_SIZE = 512


class VHDXBuilder:
    def __init__(
        self,
        path: Path,
        virtual_size: int,
        block_size: int,
        *,
        has_parent: bool = False,
        disk_id: UUID | None = None,
    ):
        self.path = Path(path)
        self.virtual_size = virtual_size
        self.block_size = block_size
        self.has_parent = has_parent
        self.disk_id = disk_id or uuid.uuid4()
        self.parent_name: str | None = None
        self.parent_id: UUID | None = None
        # Per payload block: None (not present), "zero", or (data, optional bitmap).
        # data is a full block_size bytes blob; bitmap is a per-sector byte when present.
        self.blocks: dict[int, tuple[bytes, bytes | None] | str | None] = {}
        self._sectors_per_block = block_size // SECTOR_SIZE
        self._chunk_ratio = ((2**23) * SECTOR_SIZE) // block_size
        self._pb_count = (virtual_size + block_size - 1) // block_size
        self._sb_count = (self._pb_count + self._chunk_ratio - 1) // self._chunk_ratio

    def set_full_block(self, block: int, data: bytes) -> None:
        assert len(data) == self.block_size
        self.blocks[block] = (data, None)

    def set_zero_block(self, block: int) -> None:
        self.blocks[block] = "zero"

    def set_partial_block(self, block: int, data: bytes, sector_bitmap: bytes) -> None:
        """Register a partially present block.

        ``sector_bitmap`` is the packed VHDX bitmap: one bit per sector, least
        significant bit first, with a set bit meaning the sector is provided by
        the child.
        """
        assert len(data) == self.block_size
        assert len(sector_bitmap) == self._sectors_per_block // 8
        self.blocks[block] = (data, sector_bitmap)

    def set_parent(self, parent_name: str, parent_id: UUID) -> None:
        self.parent_name = parent_name
        self.parent_id = parent_id

    def build(self) -> Path:
        if self.has_parent:
            entry_count = self._sb_count * (self._chunk_ratio + 1)
        else:
            entry_count = self._pb_count + ((self._pb_count - 1) // self._chunk_ratio)

        bat_offset = 2 * MB
        metadata_offset = 1 * MB
        data_cursor = 3 * MB

        # First pass: reserve sector bitmap regions before payload regions so the
        # two can never overlap, then assign payload block offsets. Every region
        # occupies a whole number of megabytes and payload regions span block_size.
        def _mb_align(offset: int) -> int:
            return ((offset + MB - 1) // MB) * MB

        bat_states: dict[int, tuple[int, int]] = {}
        sb_states: dict[int, tuple[int, int]] = {}
        chunks_needed = {
            block // self._chunk_ratio
            for block, value in self.blocks.items()
            if value not in (None, "zero") and value[1] is not None
        }
        for chunk in sorted(chunks_needed):
            bitmap_offset = _mb_align(data_cursor)
            data_cursor = bitmap_offset + MB
            sb_states[chunk] = (c_vhdx.SB_BLOCK_PRESENT, bitmap_offset // MB)

        for block, value in self.blocks.items():
            if value is None:
                bat_states[block] = (c_vhdx.PAYLOAD_BLOCK_NOT_PRESENT, 0)
            elif value == "zero":
                bat_states[block] = (c_vhdx.PAYLOAD_BLOCK_ZERO, 0)
            else:
                data, bitmap = value
                payload_offset = _mb_align(data_cursor)
                data_cursor = payload_offset + _mb_align(self.block_size)
                if bitmap is None:
                    bat_states[block] = (c_vhdx.PAYLOAD_BLOCK_FULLY_PRESENT, payload_offset // MB)
                else:
                    bat_states[block] = (c_vhdx.PAYLOAD_BLOCK_PARTIALLY_PRESENT, payload_offset // MB)

        file_size = data_cursor

        with self.path.open("w+b") as fh:
            # File identifier
            fh.write(c_vhdx.file_identifier(signature=b"vhdxfile").dumps())
            fh.write(b"\x00" * (ALIGNMENT - fh.tell()))

            # Active header
            header = c_vhdx.header(
                signature=b"head",
                checksum=0,
                sequence_number=1,
                file_write_guid=uuid.uuid4().bytes_le,
                data_write_guid=uuid.uuid4().bytes_le,
                log_guid=b"\x00" * 16,
                version=1,
            )
            header_blob = header.dumps()
            header.checksum = _crc32c(header_blob + b"\x00" * (ALIGNMENT - len(header_blob)))
            fh.write(header.dumps())
            fh.write(b"\x00" * (ALIGNMENT - len(header_blob)))
            fh.write(b"\x00" * ALIGNMENT)

            metadata_blob = self._build_metadata()
            metadata_length = max(len(metadata_blob), ALIGNMENT)
            bat_region_length = 1 * MB

            region_entries = [
                c_vhdx.region_table_entry(
                    guid=METADATA_REGION_GUID.bytes_le,
                    file_offset=metadata_offset,
                    length=metadata_length,
                    required=1,
                ),
                c_vhdx.region_table_entry(
                    guid=BAT_REGION_GUID.bytes_le,
                    file_offset=bat_offset,
                    length=bat_region_length,
                    required=1,
                ),
            ]
            region_header = c_vhdx.region_table_header(signature=b"regi", checksum=0, entry_count=len(region_entries))
            region_blob = region_header.dumps() + b"".join(e.dumps() for e in region_entries)
            region_blob += b"\x00" * (ALIGNMENT - len(region_blob))
            region_header.checksum = _crc32c(region_blob)
            region_blob = region_header.dumps() + b"".join(e.dumps() for e in region_entries)
            region_blob += b"\x00" * (ALIGNMENT - len(region_blob))
            fh.write(region_blob)
            fh.write(region_blob)

            fh.seek(metadata_offset)
            fh.write(metadata_blob)
            fh.write(b"\x00" * (metadata_length - len(metadata_blob)))

            # BAT with interleaved sector bitmap slots
            fh.seek(bat_offset)
            for index in range(entry_count):
                block = index - (index // (self._chunk_ratio + 1))
                if index % (self._chunk_ratio + 1) == self._chunk_ratio:
                    chunk = index // (self._chunk_ratio + 1)
                    state, offset_mb = sb_states.get(chunk, (c_vhdx.SB_BLOCK_NOT_PRESENT, 0))
                else:
                    state, offset_mb = bat_states.get(block, (c_vhdx.PAYLOAD_BLOCK_NOT_PRESENT, 0))
                fh.write(c_vhdx.bat_entry(state=state, file_offset_mb=offset_mb).dumps())
            fh.write(b"\x00" * (bat_region_length - entry_count * 8))

            # Payload blocks and sector bitmaps
            for block, value in self.blocks.items():
                if value is None or value == "zero":
                    continue
                data, bitmap = value
                state, offset_mb = bat_states[block]
                fh.seek(offset_mb * MB)
                fh.write(data)
                if bitmap is not None:
                    chunk = block // self._chunk_ratio
                    block_in_chunk = block % self._chunk_ratio
                    _, sb_offset_mb = sb_states[chunk]
                    # The reader indexes the bitmap at the sector's offset within
                    # the whole chunk, so place each sub-bitmap at its block offset.
                    fh.seek(sb_offset_mb * MB + block_in_chunk * (self._sectors_per_block // 8))
                    fh.write(bitmap)

            fh.truncate(file_size)
        return self.path

    def _build_metadata(self) -> bytes:
        entry_header_size = len(c_vhdx.metadata_table_header().dumps())
        entry_size = len(c_vhdx.metadata_table_entry().dumps())

        items: list[tuple[UUID, bytes, bool]] = [
            (
                FILE_PARAMETERS_GUID,
                c_vhdx.file_parameters(block_size=self.block_size, has_parent=self.has_parent).dumps(),
                True,
            ),
            (VIRTUAL_DISK_SIZE_GUID, c_vhdx.virtual_disk_size(self.virtual_size).dumps(), True),
            (VIRTUAL_DISK_ID_GUID, c_vhdx.virtual_disk_id(virtual_disk_id=self.disk_id.bytes_le).dumps(), True),
            (LOGICAL_SECTOR_SIZE_GUID, c_vhdx.logical_sector_size(SECTOR_SIZE).dumps(), True),
            (PHYSICAL_SECTOR_SIZE_GUID, c_vhdx.physical_sector_size(4096).dumps(), True),
        ]

        if self.has_parent:
            pairs = [
                ("relative_path", self.parent_name),
                ("absolute_win32_path", f"\\?\\C:\\{self.parent_name}"),
                (PARENT_LINKAGE_KEY, str(self.parent_id)),
            ]
            kv = b""
            locator_entries = []
            # Offsets are relative to the start of the whole parent locator.
            prefix_size = len(c_vhdx.parent_locator_header().dumps())
            prefix_size += len(pairs) * len(c_vhdx.parent_locator_entry().dumps())
            for key, value in pairs:
                key_data = key.encode("utf-16-le")
                value_data = value.encode("utf-16-le")
                key_offset = prefix_size + len(kv)
                kv += key_data
                value_offset = prefix_size + len(kv)
                kv += value_data
                locator_entries.append(
                    c_vhdx.parent_locator_entry(
                        key_offset=key_offset,
                        value_offset=value_offset,
                        key_length=len(key_data),
                        value_length=len(value_data),
                    )
                )
            locator_blob = (
                c_vhdx.parent_locator_header(
                    locator_type=VHDX_PARENT_LOCATOR_GUID.bytes_le,
                    key_value_count=len(locator_entries),
                ).dumps()
                + b"".join(e.dumps() for e in locator_entries)
                + kv
            )
            items.append((PARENT_LOCATOR_GUID, locator_blob, False))

        cursor = entry_header_size + len(items) * entry_size
        table_entries = []
        blobs = []
        for guid, data, required in items:
            if cursor % 8:
                padding = 8 - (cursor % 8)
                blobs.append(b"\x00" * padding)
                cursor += padding
            table_entries.append(
                c_vhdx.metadata_table_entry(
                    item_id=guid.bytes_le,
                    offset=cursor,
                    length=len(data),
                    is_virtual_disk=1,
                    is_required=1 if required else 0,
                )
            )
            blobs.append(data)
            cursor += len(data)

        header = c_vhdx.metadata_table_header(signature=b"metadata", entry_count=len(table_entries))
        return header.dumps() + b"".join(e.dumps() for e in table_entries) + b"".join(blobs)


def prng_stream(seed: int, length: int) -> bytes:
    """Deterministic, incompressible-looking byte stream.

    ``random.Random.randbytes`` is implemented in C, which keeps generating the
    multi-megabyte parent disk fixtures fast while remaining deterministic.
    """
    import random

    return random.Random(seed or 0x9E3779B9).randbytes(length)


def sector_pattern(marker: int, length: int) -> bytes:
    """A repeating 512-byte sector pattern carrying a one-byte marker."""
    sector = bytes([marker]) * SECTOR_SIZE
    return (sector * ((length // SECTOR_SIZE) + 1))[:length]
