from __future__ import annotations

import shutil
from typing import TYPE_CHECKING
from uuid import UUID

import pytest

from dissect.hypervisor.disk.c_vhdx import MB, c_vhdx
from dissect.hypervisor.disk.vhdx import PARENT_LINKAGE_KEY, VHDX, rebase_vhdx
from dissect.hypervisor.exceptions import InvalidSignature, VHDXRebaseError
from tests.disk.vhdx_fixtures import SECTOR_SIZE, VHDXBuilder, prng_stream, sector_pattern

if TYPE_CHECKING:
    from pathlib import Path

VIRTUAL_SIZE = 128 * MB
CHILD_BLOCK = 32 * MB
REBASE_BLOCK = 1 * MB


def _build_standard_chain(
    tmp_path: Path,
    *,
    partial: bool = True,
    zero_block: bool = True,
    full_block: bool = True,
    inherited_block: bool = True,
) -> tuple[Path, Path, Path, UUID]:
    """Build an old parent, new parent and differencing child.

    The chain exercises every payload block state: inherited, explicit zero,
    fully child-provided and partially child-provided.
    """
    old_parent = tmp_path / "old_base.vhdx"
    new_parent = tmp_path / "new_base.vhdx"
    child = tmp_path / "child.avhdx"

    old = VHDXBuilder(old_parent, VIRTUAL_SIZE, CHILD_BLOCK, has_parent=False)
    if inherited_block:
        old.set_full_block(0, prng_stream(1, CHILD_BLOCK))
    if partial:
        old.set_full_block(1, sector_pattern(0xAA, CHILD_BLOCK))
    old.build()
    old_id = VHDX(old_parent).id

    # The new base is filled with incompressible data that differs from the old base.
    new = VHDXBuilder(new_parent, VIRTUAL_SIZE, CHILD_BLOCK, has_parent=False)
    for block in range(VIRTUAL_SIZE // CHILD_BLOCK):
        new.set_full_block(block, prng_stream(500 + block, CHILD_BLOCK))
    new.build()

    c = VHDXBuilder(child, VIRTUAL_SIZE, CHILD_BLOCK, has_parent=True)
    c.set_parent("old_base.vhdx", old_id)
    if partial:
        block1 = bytearray(CHILD_BLOCK)
        for sector in range(3):
            block1[sector * SECTOR_SIZE : (sector + 1) * SECTOR_SIZE] = bytes([0x77]) * SECTOR_SIZE
        bitmap = bytearray(CHILD_BLOCK // SECTOR_SIZE // 8)
        bitmap[0] = 0x07
        c.set_partial_block(1, bytes(block1), bytes(bitmap))
    if zero_block:
        c.set_zero_block(2)
    if full_block:
        c.set_full_block(3, sector_pattern(0x55, CHILD_BLOCK))
    c.build()

    return old_parent, new_parent, child, old_id


def _visible_bytes(path: Path, parent: Path | None = None) -> bytes:
    vhdx = VHDX(path) if parent is None else VHDX(path, parent=VHDX(parent))
    vhdx.seek(0)
    return vhdx.read(VIRTUAL_SIZE)


def _truncate(path: Path, length: int) -> None:
    with path.open("r+b") as fh:
        fh.truncate(length)


def test_rebase_preserves_all_visible_bytes(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    expected = _visible_bytes(child, old_parent)

    output = tmp_path / "result.avhdx"
    assert rebase_vhdx(child, old_parent, new_parent, output) == output
    assert output.exists()

    # The result is itself a valid differencing VHDX opened by this library.
    result = VHDX(output)
    assert result.has_parent == 1
    assert result.size == VIRTUAL_SIZE
    assert result.sector_size == SECTOR_SIZE
    assert result.parent.path.name == "new_base.vhdx"
    result.seek(0)
    assert result.read(VIRTUAL_SIZE) == expected


def test_rebase_survives_relocation_without_old_chain(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    expected = _visible_bytes(child, old_parent)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    remote = tmp_path / "remote"
    remote.mkdir()
    # The new base keeps its original file name, the result uses a different one.
    shutil.copy2(output, remote / "result.avhdx")
    shutil.copy2(new_parent, remote / "new_base.vhdx")

    relocated = VHDX(remote / "result.avhdx")
    relocated.seek(0)
    assert relocated.read(VIRTUAL_SIZE) == expected

    # Removing the entire old chain must not affect the relocated disk.
    shutil.rmtree(tmp_path / "old_base.vhdx", ignore_errors=True)
    child.unlink()
    relocated = VHDX(remote / "result.avhdx")
    relocated.seek(0)
    assert relocated.read(VIRTUAL_SIZE) == expected


def test_rebase_inherited_but_changed_sectors(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    expected = _visible_bytes(child, old_parent)
    # Block 0 is inherited from the old parent but the new base holds different data.
    result = VHDX(output)
    result.seek(0)
    rebased_block0 = result.read(CHILD_BLOCK)
    assert rebased_block0 == expected[:CHILD_BLOCK]

    new_base = VHDX(new_parent)
    new_base.seek(0)
    assert rebased_block0 != new_base.read(CHILD_BLOCK)


def test_rebase_zeroed_sectors_against_populated_new_base(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    result = VHDX(output)
    # Block 2 is explicitly zero in the old chain while the new base is full of data.
    result.seek(2 * CHILD_BLOCK)
    assert result.read(CHILD_BLOCK) == b"\x00" * CHILD_BLOCK

    result_block = result.bat.pb(2 * (CHILD_BLOCK // REBASE_BLOCK))
    assert result_block.state == c_vhdx.PAYLOAD_BLOCK_ZERO


def test_rebase_partial_and_full_blocks(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    expected = _visible_bytes(child, old_parent)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    result = VHDX(output)
    result.seek(0)
    assert result.read(VIRTUAL_SIZE) == expected

    # Partial block: child sectors are kept, the rest comes from the new base only
    # when it matches the old chain; the merged result must still equal the chain.
    result.seek(CHILD_BLOCK)
    block1 = result.read(CHILD_BLOCK)
    assert block1[: 3 * SECTOR_SIZE] == bytes([0x77]) * (3 * SECTOR_SIZE)
    assert block1[3 * SECTOR_SIZE : 4 * SECTOR_SIZE] == bytes([0xAA]) * SECTOR_SIZE


def test_rebase_wrong_parent_identity_is_rejected(tmp_path: Path) -> None:
    _, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    # A different parentless VHDX with a different virtual disk id.
    stranger = tmp_path / "stranger.vhdx"
    other = VHDXBuilder(stranger, VIRTUAL_SIZE, CHILD_BLOCK, has_parent=False)
    other.set_full_block(0, prng_stream(999, CHILD_BLOCK))
    other.build()

    with pytest.raises(VHDXRebaseError, match="Parent identity mismatch"):
        rebase_vhdx(child, stranger, new_parent, output)
    assert not output.exists()


def test_rebase_rejects_same_name_different_identity_base(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    remote = tmp_path / "remote"
    remote.mkdir()
    shutil.copy2(output, remote / "result.avhdx")
    shutil.copy2(new_parent, remote / "new_base.vhdx")

    # Replace the base with an equal-size, equal-name disk carrying another id.
    (remote / "new_base.vhdx").unlink()
    swapped = VHDXBuilder(remote / "new_base.vhdx", VIRTUAL_SIZE, CHILD_BLOCK, has_parent=False)
    for block in range(VIRTUAL_SIZE // CHILD_BLOCK):
        swapped.set_full_block(block, prng_stream(7000 + block, CHILD_BLOCK))
    swapped.build()

    with pytest.raises(VHDXRebaseError, match="Parent identity mismatch"):
        VHDX(remote / "result.avhdx")


def test_rebase_does_not_modify_inputs(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    digests = {p: p.read_bytes() for p in (old_parent, new_parent, child)}

    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    for path, original in digests.items():
        assert path.read_bytes() == original


def test_rebase_output_must_not_exist(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"
    output.write_bytes(b"existing")
    with pytest.raises(VHDXRebaseError, match="already exists"):
        rebase_vhdx(child, old_parent, new_parent, output)
    assert output.read_bytes() == b"existing"


def test_rebase_representative_size_budget(tmp_path: Path) -> None:
    # 128 MiB virtual disk, 32 MiB child payload blocks, eight non-adjacent 1 MiB
    # regions with one to eight differing sectors; the result must stay <= 24 MiB.
    old_parent = tmp_path / "old_base.vhdx"
    new_parent = tmp_path / "new_base.vhdx"
    child = tmp_path / "child.avhdx"

    old = VHDXBuilder(old_parent, VIRTUAL_SIZE, CHILD_BLOCK)
    old.build()  # entirely empty base
    old_id = VHDX(old_parent).id

    new = VHDXBuilder(new_parent, VIRTUAL_SIZE, CHILD_BLOCK)
    for block in range(VIRTUAL_SIZE // CHILD_BLOCK):
        new.set_full_block(block, prng_stream(1234 + block, CHILD_BLOCK))
    new.build()

    differing_regions = [1, 4, 9, 16, 25, 40, 80, 120]  # 1 MiB aligned, non-adjacent
    c = VHDXBuilder(child, VIRTUAL_SIZE, CHILD_BLOCK, has_parent=True)
    c.set_parent("old_base.vhdx", old_id)
    for region in differing_regions:
        child_block = region // (CHILD_BLOCK // MB)
        block_data = bytearray(CHILD_BLOCK)
        bitmap = bytearray(CHILD_BLOCK // SECTOR_SIZE // 8)
        for sector in range(
            (region % (CHILD_BLOCK // MB)) * (MB // SECTOR_SIZE),
            (region % (CHILD_BLOCK // MB)) * (MB // SECTOR_SIZE) + 5,
        ):
            block_data[sector * SECTOR_SIZE : (sector + 1) * SECTOR_SIZE] = bytes([0x33]) * SECTOR_SIZE
            bitmap[sector // 8] |= 1 << (sector % 8)
        c.set_partial_block(child_block, bytes(block_data), bytes(bitmap))
    c.build()

    expected = _visible_bytes(child, old_parent)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    assert output.stat().st_size <= 24 * MB
    result = VHDX(output)
    result.seek(0)
    assert result.read(VIRTUAL_SIZE) == expected


def test_rebase_invalid_signature(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    corrupt = tmp_path / "corrupt_child.avhdx"
    shutil.copy2(child, corrupt)
    with corrupt.open("r+b") as fh:
        fh.seek(0)
        fh.write(b"notvhdx!")

    with pytest.raises((VHDXRebaseError, InvalidSignature)):
        rebase_vhdx(corrupt, old_parent, new_parent, output)
    assert not output.exists()


def test_rebase_truncated_bat(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    corrupt = tmp_path / "truncated_bat.avhdx"
    shutil.copy2(child, corrupt)
    # Keep the header/metadata but cut the file so part of the BAT region is gone.
    _truncate(corrupt, 2 * MB + 4096)

    with pytest.raises(VHDXRebaseError, match=r"allocation table|beyond the file"):
        rebase_vhdx(corrupt, old_parent, new_parent, output)
    assert not output.exists()


def test_rebase_truncated_sector_bitmap(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    result_vhdx = VHDX(child, parent=VHDX(old_parent))
    bitmap_entry = result_vhdx.bat.sb(1)
    bitmap_offset = bitmap_entry.file_offset_mb * MB

    corrupt = tmp_path / "truncated_bitmap.avhdx"
    shutil.copy2(child, corrupt)
    # Truncate inside the referenced bitmap region.
    _truncate(corrupt, bitmap_offset + 128)

    with pytest.raises(VHDXRebaseError, match=r"bitmap|beyond the file|truncated"):
        rebase_vhdx(corrupt, old_parent, new_parent, output)
    assert not output.exists()


def test_rebase_valid_data_reference_beyond_file(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    result_vhdx = VHDX(child, parent=VHDX(old_parent))
    payload_entry = result_vhdx.bat.pb(3)  # fully present block
    payload_offset = payload_entry.file_offset_mb * MB

    corrupt = tmp_path / "dangling_payload.avhdx"
    shutil.copy2(child, corrupt)
    # Keep the BAT (so the block still looks present) but remove the payload tail.
    _truncate(corrupt, payload_offset + SECTOR_SIZE)

    with pytest.raises(VHDXRebaseError, match=r"beyond the file|truncated"):
        rebase_vhdx(corrupt, old_parent, new_parent, output)
    assert not output.exists()


def test_rebase_error_names_offending_input(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    corrupt_parent = tmp_path / "broken_parent.vhdx"
    shutil.copy2(old_parent, corrupt_parent)
    with corrupt_parent.open("r+b") as fh:
        fh.seek(0)
        fh.write(b"broken!!")

    with pytest.raises(VHDXRebaseError) as exc_info:
        rebase_vhdx(child, corrupt_parent, new_parent, output)
    assert str(corrupt_parent) in str(exc_info.value)
    assert not output.exists()


def test_rebase_can_succeed_after_failure_in_same_process(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"

    corrupt = tmp_path / "corrupt.avhdx"
    shutil.copy2(child, corrupt)
    with corrupt.open("r+b") as fh:
        fh.seek(0)
        fh.write(b"bad-signature")

    with pytest.raises(VHDXRebaseError):
        rebase_vhdx(corrupt, old_parent, new_parent, output)
    assert not output.exists()

    # A subsequent, legitimate call in the same process still works.
    rebase_vhdx(child, old_parent, new_parent, output)
    expected = _visible_bytes(child, old_parent)
    result = VHDX(output)
    result.seek(0)
    assert result.read(VIRTUAL_SIZE) == expected


def test_rebase_locator_records_new_parent_identity(tmp_path: Path) -> None:
    old_parent, new_parent, child, _ = _build_standard_chain(tmp_path)
    output = tmp_path / "result.avhdx"
    rebase_vhdx(child, old_parent, new_parent, output)

    result = VHDX(output)
    entries = result.parent_locator.entries
    assert entries["relative_path"] == "new_base.vhdx"
    assert UUID(entries[PARENT_LINKAGE_KEY]) == VHDX(new_parent).id


def test_iter_partial_runs_unchanged_contract() -> None:
    from dissect.hypervisor.disk.vhdx import _iter_partial_runs

    cases = [
        ((b"\xff", 0, 8), [(1, 8)]),
        ((b"\xff", 4, 4), [(1, 4)]),
        ((b"\x00", 0, 8), [(0, 8)]),
        ((b"\x00", 4, 4), [(0, 4)]),
        ((b"\xff\x00", 0, 8), [(1, 8)]),
        ((b"\xff\x00", 4, 8), [(1, 4), (0, 4)]),
        ((b"\x00\x00", 0, 12), [(0, 12)]),
        ((b"\x00\xff", 4, 8), [(0, 4), (1, 4)]),
        ((b"\xf0\xf0", 0, 16), [(0, 4), (1, 4), (0, 4), (1, 4)]),
        ((b"\x0f\x0f", 0, 16), [(1, 4), (0, 4), (1, 4), (0, 4)]),
        ((b"\x00", 0, 6), [(0, 6)]),
        ((b"\x00", 1, 6), [(0, 6)]),
    ]
    for test_input, expected in cases:
        assert list(_iter_partial_runs(*test_input)) == expected
