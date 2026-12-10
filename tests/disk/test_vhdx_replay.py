"""Tests for VHDX metadata log recovery (:mod:`dissect.hypervisor.disk.vhdx_replay`).

The fixtures model a real crash: 64 complete interleaved commits followed by a
torn 65th entry, an 8 MiB log that crosses a 1 MiB boundary, and every required
corruption flavour. The correctness oracle is independent of the recovery
implementation: a clean reference VHDX is built from the confirmed logical
state and compared byte-for-byte against a full logical read of the output.
"""

from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
import tracemalloc
from pathlib import Path
from uuid import uuid4

import pytest

from dissect.hypervisor.disk.c_vhdx import (
    ALIGNMENT,
    BAT_REGION_GUID,
    LOG_REGION_GUID,
    MB,
)
from dissect.hypervisor.disk.vhdx import VHDX
from dissect.hypervisor.disk.vhdx_replay import (
    HEADER_SLOT_1,
    HEADER_SLOT_2,
    LOG_ENTRY_SIGNATURE,
    LOG_SECTOR,
    REGION_SLOT_1,
    REGION_SLOT_2,
    VHDXReplayError,
    _build_recovery_plan,
    recover_vhdx,
)
from dissect.hypervisor.exceptions import InvalidVirtualDisk, VHDXRebaseError
from tests.disk.vhdx_fixtures import SECTOR_SIZE, VHDXBuilder, prng_stream, sector_pattern
from tests.disk.vhdx_log_fixtures import (
    BLOCK_SIZE,
    LOG_SIZE,
    VIRTUAL_SIZE,
    LoggedVHDXBuilder,
    encode_log_entry,
)

COMMIT_COUNT = 64
MEMORY_BUDGET = 32 * MB
# Repository root injected into isolated child processes so they can import the
# in-tree dissect package without relying on environment-level path config.
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(MB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_bytes(path: Path, parent: Path | None = None) -> bytes:
    vhdx = VHDX(path) if parent is None else VHDX(path, parent=VHDX(parent))
    vhdx.seek(0)
    return vhdx.read(VIRTUAL_SIZE)


def _patch(path: Path, offset: int, data: bytes) -> None:
    with path.open("r+b") as fh:
        fh.seek(offset)
        fh.write(data)


def _read(path: Path, offset: int, length: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(offset)
        return fh.read(length)


# ---------------------------------------------------------------------------
# Fixture construction: crash image + independent confirmed-state reference
# ---------------------------------------------------------------------------


def _build_crash_scenario(tmp_path: Path, *, differencing: bool = False) -> dict:
    """Build a logged disk with 64 commits, a torn tail, and a clean reference."""
    parent_path = None
    parent_id = None
    if differencing:
        parent_path = tmp_path / "base_parent.vhdx"
        parent_builder = VHDXBuilder(parent_path, VIRTUAL_SIZE, BLOCK_SIZE, has_parent=False)
        parent_builder.set_full_block(0, prng_stream(7, BLOCK_SIZE))
        parent_builder.set_full_block(1, sector_pattern(0x11, BLOCK_SIZE))
        parent_builder.build()
        parent_id = VHDX(parent_path).id

    image = tmp_path / ("crash.avhdx" if differencing else "crash.vhdx")
    builder = LoggedVHDXBuilder(
        image,
        has_parent=differencing,
        parent_name=parent_path.name if differencing else None,
        parent_id=parent_id,
    )

    # Initial on-disk state: a few blocks in every interesting state.
    builder.set_full_block(0, prng_stream(1, BLOCK_SIZE))
    builder.set_full_block(2, sector_pattern(0x33, BLOCK_SIZE))
    builder.set_zero_block(4)
    if differencing:
        partial = bytearray(BLOCK_SIZE)
        for sector in range(4):
            partial[sector * SECTOR_SIZE : (sector + 1) * SECTOR_SIZE] = bytes([0x44]) * SECTOR_SIZE
        bitmap = bytearray(BLOCK_SIZE // SECTOR_SIZE // 8)
        bitmap[0] = 0x0F
        builder.set_partial_block(1, bytes(partial), bytes(bitmap))
    builder.build_logged_base()

    reference_path = tmp_path / ("reference.avhdx" if differencing else "reference.vhdx")
    reference = LoggedVHDXBuilder(
        reference_path,
        has_parent=differencing,
        parent_name=parent_path.name if differencing else None,
        parent_id=parent_id,
        disk_id=builder.disk_id,
    )
    reference.blocks = {k: (v if isinstance(v, str) else (bytes(v[0]), v[1])) for k, v in builder.blocks.items()}
    reference.build_clean_base()

    boundary_crossed = False
    for sequence in range(1, COMMIT_COUNT + 1):
        writes, ref_writes = _plan_commit(builder, reference, sequence, differencing)
        builder.append_commit(sequence, writes)
        # Mirror the confirmed bytes into the reference image independently.
        for target, payload in ref_writes:
            _patch(reference_path, target, payload)
        if not boundary_crossed:
            # Assert at least one entry straddles a 1 MiB log boundary.
            start = builder.log_offset
            boundary_crossed = (start // MB) != ((start + len(encode_log_entry(sequence, writes))) // MB)

    assert boundary_crossed, "the log must contain an entry crossing a 1 MiB boundary"

    # 65th entry: a complete header plus a fragment of its data page, parked at
    # the end of the log region with a zero gap before it. Its declared length
    # crosses the region boundary, so a reader must treat it as an incomplete
    # terminal fragment and never apply it.
    torn_block = max(builder._layout)
    torn_payload = bytes([0x99]) * (2 * SECTOR_SIZE)
    builder.append_torn_tail(
        COMMIT_COUNT + 1,
        [(builder.payload_offset(torn_block), torn_payload)],
    )

    return {
        "image": image,
        "reference": reference_path,
        "parent": parent_path,
        "builder": builder,
    }


def _plan_commit(
    builder: LoggedVHDXBuilder,
    reference: LoggedVHDXBuilder,
    sequence: int,
    differencing: bool,
) -> tuple[list, list]:
    """Choose interleaved targets covering headers, metadata, BAT and payload."""
    writes: list[tuple[int, bytes]] = []
    ref_writes: list[tuple[int, bytes]] = []

    if sequence == 1:
        # First commit updates a header slot (reserved padding inside it).
        target = HEADER_SLOT_1 + 0x200
        payload = bytes([sequence & 0xFF]) * SECTOR_SIZE
        writes.append((target, payload))
        # Header bytes are rewritten during finalization, so the reference keeps
        # its clean header; no reference mirror for this target.
    elif sequence == 2:
        # Second commit changes metadata and the BAT in one grouped entry.
        metadata_target = reference.metadata_offset + 0x200
        metadata_payload = bytes([0x5A]) * SECTOR_SIZE
        writes.append((metadata_target, metadata_payload))
        ref_writes.append((metadata_target, metadata_payload))
        # Rewrite the full 512 byte sector containing the first BAT entry, with
        # one bit flipped. Log descriptors require sector-sized writes.
        bat_sector_index = 0
        bat_target = builder.bat_offset + bat_sector_index * SECTOR_SIZE
        original = _read(builder.path, bat_target, SECTOR_SIZE)
        flipped = bytearray(original)
        flipped[0] ^= 0x40
        writes.append((bat_target, bytes(flipped)))
        ref_writes.append((bat_target, bytes(flipped)))
    elif sequence % 5 == 0 and differencing:
        # Sector bitmap targeting for differencing disks. Block 1 is the
        # partially present block built by the differencing fixture.
        block = 1
        chunk = block // reference._chunk_ratio
        bitmap_target = reference.bitmap_offset(chunk) + (block % reference._chunk_ratio) * (
            BLOCK_SIZE // SECTOR_SIZE // 8
        )
        payload = bytes([0x01]) * SECTOR_SIZE
        writes.append((bitmap_target, payload))
        ref_writes.append((bitmap_target, payload))
    elif sequence == 11:
        # A commit larger than 1 MiB so the entry necessarily straddles a 1 MiB
        # log boundary regardless of the current cursor.
        block = min(builder._layout)
        base = builder.payload_offset(block)
        payload = prng_stream(sequence, (MB // SECTOR_SIZE + 8) * SECTOR_SIZE)
        target = base
        writes.append((target, payload))
        ref_writes.append((target, payload))
    elif sequence % 11 == 0:
        # Additional multi-sector commits exercise descriptor data paging.
        block = min(builder._layout)
        base = builder.payload_offset(block)
        payload = prng_stream(sequence, 128 * SECTOR_SIZE)
        target = base + (sequence % (BLOCK_SIZE // SECTOR_SIZE - 128)) * SECTOR_SIZE
        writes.append((target, payload))
        ref_writes.append((target, payload))
    else:
        # Payload block writes, rotating over the blocks present in the layout.
        allocated = sorted(builder._layout)
        block = allocated[sequence % len(allocated)]
        sector = (sequence * 7) % (BLOCK_SIZE // SECTOR_SIZE)
        payload = prng_stream(sequence, SECTOR_SIZE)
        target = builder.payload_offset(block) + sector * SECTOR_SIZE
        writes.append((target, payload))
        ref_writes.append((target, payload))

    return writes, ref_writes


# ---------------------------------------------------------------------------
# Main correctness tests
# ---------------------------------------------------------------------------


def test_dirty_disk_is_rejected_until_replayed(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    with pytest.raises(InvalidVirtualDisk, match="pending metadata log replay"):
        VHDX(scenario["image"])


def test_recovery_matches_confirmed_logical_state_byte_for_byte(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, reference = scenario["image"], scenario["reference"]
    input_hash = _hash_file(image)

    output = tmp_path / "recovered.vhdx"
    recover_vhdx(image, output)

    # The input is never modified.
    assert _hash_file(image) == input_hash
    assert output.stat().st_size - image.stat().st_size <= MB

    # Full-disk logical read, compared sector-by-sector against the reference.
    recovered = _logical_bytes(output)
    expected = _logical_bytes(reference)
    assert len(recovered) == VIRTUAL_SIZE
    for sector in range(VIRTUAL_SIZE // SECTOR_SIZE):
        start = sector * SECTOR_SIZE
        assert recovered[start : start + SECTOR_SIZE] == expected[start : start + SECTOR_SIZE], (
            f"logical sector {sector} diverges after recovery"
        )

    # The library can reopen the result and the log state is gone.
    reopened = VHDX(output)
    assert reopened.header.log_guid == b"\x00" * 16
    assert all(entry.guid != LOG_REGION_GUID for entry in reopened.region_tables[0].entries)
    assert all(entry.guid != LOG_REGION_GUID for entry in reopened.region_tables[1].entries)


def test_torn_tail_bytes_are_not_visible(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    output = tmp_path / "recovered.vhdx"
    torn_block = max(scenario["builder"]._layout)
    recover_vhdx(scenario["image"], output)
    recovered = _logical_bytes(output)
    # The torn 65th entry's 0x99 sectors must not appear anywhere in the image.
    marker = bytes([0x99]) * SECTOR_SIZE
    for sector in range(VIRTUAL_SIZE // SECTOR_SIZE):
        assert recovered[sector * SECTOR_SIZE : (sector + 1) * SECTOR_SIZE] != marker
    assert b"\x99" * SECTOR_SIZE not in recovered
    # Sanity: the torn block is still the confirmed reference content.
    expected = _logical_bytes(scenario["reference"])
    assert (
        recovered[torn_block * BLOCK_SIZE : torn_block * BLOCK_SIZE + BLOCK_SIZE]
        == expected[torn_block * BLOCK_SIZE : torn_block * BLOCK_SIZE + BLOCK_SIZE]
    )


def test_no_complete_entries_only_clears_log_state(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image = scenario["image"]
    builder = scenario["builder"]
    # Build the pre-commit baseline: the same logical content as the logged
    # disk before any entry was applied.
    baseline_path = tmp_path / "baseline.vhdx"
    baseline = LoggedVHDXBuilder(
        baseline_path,
        has_parent=False,
        disk_id=builder.disk_id,
    )
    baseline.blocks = {k: (v if isinstance(v, str) else (bytes(v[0]), v[1])) for k, v in builder.blocks.items()}
    baseline.build_clean_base()

    # Remove all complete entries by zeroing the log, leaving a clean pending
    # header that names a log region but has nothing replayable.
    with image.open("r+b") as fh:
        fh.seek(builder.log_region_offset)
        fh.write(b"\x00" * LOG_SIZE)
    input_hash = _hash_file(image)

    output = tmp_path / "cleared.vhdx"
    recover_vhdx(image, output)
    reopened = VHDX(output)
    assert reopened.header.log_guid == b"\x00" * 16
    # No data bytes are rewritten: logical content equals the pre-log baseline.
    assert _logical_bytes(output) == _logical_bytes(baseline_path)
    assert _hash_file(image) == input_hash


def test_differencing_recovery_preserves_chain_and_relocates(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path, differencing=True)
    image, parent, reference = scenario["image"], scenario["parent"], scenario["reference"]
    output = tmp_path / "recovered.avhdx"
    recover_vhdx(image, output)

    # Identity, BAT and bitmap ownership survive; the parent is still resolved.
    recovered = VHDX(output)
    assert recovered.has_parent == 1
    assert recovered.parent is not None
    assert recovered.parent.id == VHDX(parent).id
    expected = _logical_bytes(reference, parent)
    actual = _logical_bytes(output, parent)
    assert actual == expected

    # Move child and parent together to a new directory: locator resolution by
    # relative path must still work.
    moved = tmp_path / "moved"
    moved.mkdir()
    moved_child = moved / "recovered.avhdx"
    moved_parent = moved / parent.name
    output.rename(moved_child)
    parent.rename(moved_parent)
    relocated = VHDX(moved_child)
    assert relocated.parent.path.name == parent.name
    relocated.seek(0)
    assert relocated.read(VIRTUAL_SIZE) == expected


def test_same_name_same_size_parent_with_other_id_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path, differencing=True)
    image, parent = scenario["image"], scenario["parent"]
    input_hash = _hash_file(image)

    # Build a same-sized parent with a different virtual disk id but same name.
    wrong_dir = tmp_path / "wrong"
    wrong_dir.mkdir()
    wrong_parent = wrong_dir / parent.name
    impostor = VHDXBuilder(wrong_parent, VIRTUAL_SIZE, BLOCK_SIZE, has_parent=False, disk_id=uuid4())
    impostor.set_full_block(0, prng_stream(99, BLOCK_SIZE))
    impostor.build()

    moved_image = wrong_dir / image.name
    image.rename(moved_image)
    output = wrong_dir / "must_not_exist.avhdx"
    with pytest.raises((VHDXRebaseError, VHDXReplayError, InvalidVirtualDisk)):
        recover_vhdx(moved_image, output)
    assert not output.exists()
    assert _hash_file(moved_image) == input_hash


# ---------------------------------------------------------------------------
# Corruption samples: each must report the file and abandon the recovery
# ---------------------------------------------------------------------------


def _expect_failure(image: Path, output: Path, fragment: str) -> None:
    input_hash = _hash_file(image)
    with pytest.raises(VHDXReplayError, match=fragment):
        recover_vhdx(image, output)
    assert not output.exists()
    # No temp prefix left behind in the output directory.
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))
    assert _hash_file(image) == input_hash


def test_bad_checksum_entry_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    builder = scenario["builder"]
    # Flip a byte inside the first entry's data page (guaranteed to change it).
    data_page = builder.log_region_offset + LOG_SECTOR
    original = _read(image, data_page, 1)[0]
    _patch(image, data_page, bytes([original ^ 0xFF]))
    _expect_failure(image, output, "checksum mismatch")


def test_duplicate_sequence_number_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    builder = scenario["builder"]
    from dissect.hypervisor.disk.vhdx_replay import crc32c

    # Locate the second entry by re-encoding the first commit to measure it.
    first_writes, _ = _plan_commit(builder, builder, 1, builder.has_parent)
    first_len = len(encode_log_entry(1, first_writes))
    second_offset = builder.log_region_offset + first_len
    second_writes, _ = _plan_commit(builder, builder, 2, builder.has_parent)
    entry_length = len(encode_log_entry(2, second_writes))

    # Rewrite the full second entry with a sequence number equal to the first,
    # recomputing its checksum over every sector.
    raw = bytearray(_read(image, second_offset, entry_length))
    struct.pack_into("<Q", raw, 20, 1)  # SequenceNumber
    raw[4:8] = b"\x00" * 4
    checksum = crc32c(bytes(raw[:4]) + b"\x00" * 4 + bytes(raw[8:]))
    struct.pack_into("<I", raw, 4, checksum)
    _patch(image, second_offset, bytes(raw))
    _expect_failure(image, output, "sequence number regressed")


def test_target_out_of_bounds_is_rejected(tmp_path: Path) -> None:
    fresh = tmp_path / "oob.vhdx"
    fresh_builder = LoggedVHDXBuilder(fresh)
    fresh_builder.set_full_block(0, prng_stream(3, BLOCK_SIZE))
    fresh_builder.build_logged_base()
    file_size = fresh.stat().st_size
    bad_entry = encode_log_entry(100, [(file_size - SECTOR_SIZE, b"\x77" * (2 * SECTOR_SIZE))])
    with fresh.open("r+b") as fh:
        fh.seek(fresh_builder.log_region_offset)
        fh.write(bad_entry)
    _expect_failure(fresh, tmp_path / "oob_out.vhdx", "beyond file end")


def test_target_overlapping_log_region_is_rejected(tmp_path: Path) -> None:
    fresh = tmp_path / "selflog.vhdx"
    fresh_builder = LoggedVHDXBuilder(fresh)
    fresh_builder.set_full_block(0, prng_stream(4, BLOCK_SIZE))
    fresh_builder.build_logged_base()
    entry = encode_log_entry(1, [(fresh_builder.log_region_offset, b"\x88" * LOG_SECTOR)])
    with fresh.open("r+b") as fh:
        fh.seek(fresh_builder.log_region_offset)
        fh.write(entry)
    _expect_failure(fresh, tmp_path / "selflog_out.vhdx", "overlaps the log region")


def test_region_truncation_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    builder = scenario["builder"]
    # Truncate inside the log region while the header still declares its full
    # length: the region boundary can no longer be satisfied.
    truncated_size = builder.log_region_offset + LOG_SIZE // 2
    with image.open("r+b") as fh:
        fh.truncate(truncated_size)
    _expect_failure(image, output, r"extends beyond the file|beyond file end|truncated")


def test_file_tail_truncation_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    builder = scenario["builder"]
    # Cut the file inside a complete, checksummed entry's data pages.
    first_writes, _ = _plan_commit(builder, builder, 1, builder.has_parent)
    first_entry_len = len(encode_log_entry(1, first_writes))
    cut = builder.log_region_offset + first_entry_len - SECTOR_SIZE
    with image.open("r+b") as fh:
        fh.truncate(cut)
    # The region boundary or an entry now runs past the physical file end.
    _expect_failure(image, output, "beyond file|truncated")


def test_bad_log_signature_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    builder = scenario["builder"]
    _patch(image, builder.log_region_offset, b"xxxx")
    _expect_failure(image, output, "bad log entry signature")


# ---------------------------------------------------------------------------
# Process isolation: failure then success in one process; concurrency
# ---------------------------------------------------------------------------


def test_recovery_succeeds_again_after_failure_in_same_process(tmp_path: Path) -> None:
    (tmp_path / "bad").mkdir()
    (tmp_path / "good").mkdir()
    bad = _build_crash_scenario(tmp_path / "bad")
    good = _build_crash_scenario(tmp_path / "good")
    bad_output = tmp_path / "bad" / "out.vhdx"
    good_output = tmp_path / "good" / "out.vhdx"

    data_page = bad["builder"].log_region_offset + LOG_SECTOR
    original = _read(bad["image"], data_page, 1)[0]
    _patch(bad["image"], data_page, bytes([original ^ 0xFF]))
    with pytest.raises(VHDXReplayError):
        recover_vhdx(bad["image"], bad_output)
    assert not bad_output.exists()

    # The same process must immediately recover a healthy image. Input bytes of
    # both images are unchanged.
    bad_hash = _hash_file(bad["image"])
    recover_vhdx(good["image"], good_output)
    assert good_output.exists()
    assert _logical_bytes(good_output) == _logical_bytes(good["reference"])
    assert _hash_file(bad["image"]) == bad_hash


def test_recovery_memory_stays_under_budget(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    output = tmp_path / "mem.vhdx"
    tracemalloc.start()
    try:
        recover_vhdx(scenario["image"], output)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < MEMORY_BUDGET, f"peak Python allocation {peak} exceeds 32 MiB budget"


def test_concurrent_readers_see_only_old_or_fully_recovered_state(tmp_path: Path) -> None:
    """Two independent reader processes plus an in-process polling thread.

    Reader process A opens the dirty input read-only before recovery and only
    ever sees the old state. Reader process B is launched after the recovery
    entry point returns and must see the complete recovered image. A concurrent
    polling thread additionally proves the output is never visible in a
    cross-entry intermediate state (publication is a single atomic rename).
    """
    scenario = _build_crash_scenario(tmp_path)
    image, reference = scenario["image"], scenario["reference"]
    output = tmp_path / "concurrent.vhdx"
    input_hash = _hash_file(image)

    # Reader A: a separate process opens the input before recovery starts. The
    # dirty image cannot be opened by VHDX(), so it reads raw bytes and holds
    # the read-only handle, confirming the input stays byte-stable.
    reader_a = tmp_path / "reader_a.py"
    reader_a.write_text(_READER_RAW_PROCESS.format(target=str(image)))
    proc_a = subprocess.Popen(
        [sys.executable, "-I", str(reader_a)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc_a.stdout is not None
    first_line = proc_a.stdout.readline().strip()
    assert first_line == "READY"

    driver = tmp_path / "driver.py"
    driver.write_text(
        _CONCURRENCY_DRIVER.format(
            workspace=str(WORKSPACE_ROOT),
            image=str(image),
            output=str(output),
            reference=str(reference),
            input_hash=input_hash,
            virtual_size=VIRTUAL_SIZE,
        )
    )
    result = subprocess.run(
        [sys.executable, "-I", str(driver)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    # Reader A must still see the unchanged old input after recovery finished.
    proc_a.wait(timeout=30)
    assert proc_a.returncode == 0
    assert proc_a.stdout.read().strip() == f"STABLE {input_hash}"

    # Reader B: a fresh process after recovery; it must see the full image.
    reader_b = tmp_path / "reader_b.py"
    reader_b.write_text(
        _READER_VHDX_PROCESS.format(
            workspace=str(WORKSPACE_ROOT),
            target=str(output),
            reference=str(reference),
            virtual_size=VIRTUAL_SIZE,
        )
    )
    proc_b = subprocess.run(
        [sys.executable, "-I", str(reader_b)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b.returncode == 0, proc_b.stderr
    assert proc_b.stdout.strip() == "MATCH"

    # In-process polling observations never include a mixed intermediate state.
    observations = [line for line in result.stdout.splitlines() if line.startswith("OBS ")]
    assert observations
    for line in observations:
        state = line.split(" ", 1)[1]
        assert state in ("OLD", "RECOVERED"), f"reader observed mixed state: {state}"
    assert "OBS RECOVERED" in observations


_READER_RAW_PROCESS = """
import hashlib
import time
from pathlib import Path

TARGET = Path({target!r})


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


before = hash_file(TARGET)
print("READY", flush=True)
# Keep a read-only handle open across the recovery window.
with TARGET.open("rb") as held:
    held.read(4096)
    time.sleep(0.2)
after = hash_file(TARGET)
print("STABLE " + after if before == after else "CHANGED", flush=True)
"""


_READER_VHDX_PROCESS = """
import sys
from pathlib import Path

sys.path.insert(0, {workspace!r})

from dissect.hypervisor.disk.vhdx import VHDX

TARGET = Path({target!r})
REFERENCE = Path({reference!r})
VIRTUAL_SIZE = {virtual_size}

reference = VHDX(REFERENCE)
reference.seek(0)
expected = reference.read(VIRTUAL_SIZE)
vhdx = VHDX(TARGET)
vhdx.seek(0)
print("MATCH" if vhdx.read(VIRTUAL_SIZE) == expected else "MISMATCH", flush=True)
"""


_CONCURRENCY_DRIVER = """
import hashlib
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, {workspace!r})

from dissect.hypervisor.disk.vhdx import VHDX
from dissect.hypervisor.exceptions import InvalidVirtualDisk
from dissect.hypervisor.disk.vhdx_replay import recover_vhdx

IMAGE = Path({image!r})
OUTPUT = Path({output!r})
REFERENCE = Path({reference!r})
INPUT_HASH = {input_hash!r}
VIRTUAL_SIZE = {virtual_size}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_bytes():
    ref = VHDX(REFERENCE)
    ref.seek(0)
    return ref.read(VIRTUAL_SIZE)


expected = reference_bytes()
observations = []


def reader(stop):
    # Bounded polling: observe the old state before publication and the fully
    # recovered state afterwards, then stop. A small sleep prevents a tight
    # spin. The reader never holds the output open across the rename.
    recovered_seen = 0
    for _ in range(2000):
        if stop.is_set() and not OUTPUT.exists():
            break
        if hash_file(IMAGE) != INPUT_HASH:
            observations.append("CORRUPT_INPUT")
            return
        if OUTPUT.exists():
            try:
                vhdx = VHDX(OUTPUT)
                vhdx.seek(0)
                data = vhdx.read(VIRTUAL_SIZE)
                state = "RECOVERED" if data == expected else "MIXED"
            except InvalidVirtualDisk:
                # A partially published file must never be visible: output is
                # exposed only by a single atomic rename.
                state = "OPEN_FAILURE"
            observations.append(state)
            if state == "RECOVERED":
                recovered_seen += 1
                if recovered_seen >= 3:
                    return
        else:
            observations.append("OLD")
        time.sleep(0.001)


stop = threading.Event()
thread = threading.Thread(target=reader, args=(stop,))
thread.start()
# Give the reader a chance to observe the pre-recovery (old) state.
time.sleep(0.05)
recover_vhdx(IMAGE, OUTPUT)
stop.set()
thread.join(timeout=30)
for state in observations:
    print("OBS " + state, flush=True)
print("DONE")
"""


def test_log_entries_cross_one_mib_boundary(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    builder = scenario["builder"]
    # Walk the log and confirm at least one entry's [start, end) spans a MiB.
    offset = 0
    crossed = False
    with scenario["image"].open("rb") as fh:
        while offset < LOG_SIZE:
            fh.seek(builder.log_region_offset + offset)
            header = fh.read(64)
            if not any(header):
                break
            if header[:4] != LOG_ENTRY_SIGNATURE:
                break
            entry_length = struct.unpack("<I", header[8:12])[0]
            start_abs = builder.log_region_offset + offset
            if (start_abs // MB) != ((start_abs + entry_length) // MB):
                crossed = True
            offset += entry_length
    assert crossed


# ---------------------------------------------------------------------------
# Fixed disks, clean passthrough, read-only inputs and structure validation
# ---------------------------------------------------------------------------


def test_clean_disk_without_log_is_copied_unchanged(tmp_path: Path) -> None:
    clean = tmp_path / "clean.vhdx"
    builder = VHDXBuilder(clean, 16 * MB, MB, has_parent=False)
    for index in range(16):
        builder.set_full_block(index, prng_stream(300 + index, MB))
    builder.build()
    before = _hash_file(clean)

    output = tmp_path / "clean_out.vhdx"
    recover_vhdx(clean, output)
    # A disk with no pending log is reproduced byte-for-byte.
    assert output.read_bytes() == clean.read_bytes()
    assert _hash_file(clean) == before


def test_fixed_like_disk_recovery_round_trip(tmp_path: Path) -> None:
    # Fully present payload blocks exercise the fixed-disk read path.
    logged = LoggedVHDXBuilder(tmp_path / "fixed_logged.vhdx")
    for index in range(4):
        logged.set_full_block(index, prng_stream(400 + index, BLOCK_SIZE))
    logged.build_logged_base()
    target = logged.payload_offset(0)
    logged.append_commit(1, [(target, sector_pattern(0x66, SECTOR_SIZE))])
    output = tmp_path / "fixed_recovered.vhdx"
    recover_vhdx(logged.path, output)
    recovered = VHDX(output)
    assert recovered.header.log_guid == b"\x00" * 16
    assert recovered.read(SECTOR_SIZE) == sector_pattern(0x66, SECTOR_SIZE)


def test_input_files_are_opened_read_only(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image = scenario["image"]
    image.chmod(0o400)
    output = tmp_path / "ro_out.vhdx"
    try:
        recover_vhdx(image, output)
        assert output.exists()
    finally:
        image.chmod(0o600)


def test_corrupt_header_checksum_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    # Flip a byte inside the active header slot without fixing its CRC.
    _patch(image, HEADER_SLOT_2 + 0x100, b"\x7f")
    _expect_failure(image, output, "header slot.*checksum mismatch")


def test_corrupt_region_table_checksum_is_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    _patch(image, REGION_SLOT_1 + 0x100, b"\x7f")
    _expect_failure(image, output, "region table slot.*checksum mismatch")


def test_disagreeing_region_tables_are_rejected(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    image, output = scenario["image"], tmp_path / "out.vhdx"
    # Damage only the second slot's BAT region length then fix its checksum so
    # the two slots parse but disagree.
    from dissect.hypervisor.disk.vhdx_replay import crc32c

    blob = bytearray(_read(image, REGION_SLOT_2, ALIGNMENT))
    entry_count = struct.unpack("<I", blob[8:12])[0]
    for index in range(entry_count):
        cursor = 16 + index * 32
        guid = bytes(blob[cursor : cursor + 16])
        if guid == BAT_REGION_GUID.bytes_le:
            struct.pack_into("<I", blob, cursor + 24, MB * 2)
            break
    blob[4:8] = b"\x00" * 4
    checksum = crc32c(bytes(blob))
    struct.pack_into("<I", blob, 4, checksum)
    _patch(image, REGION_SLOT_2, bytes(blob))
    _expect_failure(image, output, "two region table slots disagree")


def test_output_path_must_not_exist(tmp_path: Path) -> None:
    scenario = _build_crash_scenario(tmp_path)
    existing = tmp_path / "exists.vhdx"
    existing.write_bytes(b"placeholder")
    with pytest.raises(VHDXReplayError, match="output path already exists"):
        recover_vhdx(scenario["image"], existing)
    assert existing.read_bytes() == b"placeholder"


def test_missing_input_is_reported_with_filename(tmp_path: Path) -> None:
    with pytest.raises(VHDXReplayError, match="input VHDX does not exist"):
        recover_vhdx(tmp_path / "nope.vhdx", tmp_path / "out.vhdx")


def test_torn_entry_header_stopped_mid_sector_is_not_applied(tmp_path: Path) -> None:
    # A fragment shorter than one 4 KiB header sector at the region end models a
    # write stopping inside an entry header. It must be reported as a torn tail
    # and never applied.
    path = tmp_path / "torn_header.vhdx"
    builder = LoggedVHDXBuilder(path)
    builder.set_full_block(0, prng_stream(1, BLOCK_SIZE))
    builder.build_logged_base()
    builder.append_commit(1, [(builder.payload_offset(0), b"\x55" * LOG_SECTOR)])
    entry = encode_log_entry(2, [(builder.payload_offset(0), b"\x77" * LOG_SECTOR)])
    fragment = 3000  # less than one header sector
    with path.open("r+b") as fh:
        fh.seek(builder.log_region_offset + LOG_SIZE - fragment)
        fh.write(entry[:fragment])

    plan = _build_recovery_plan(path)
    assert plan.torn_tail is True
    assert [e.sequence_number for e in plan.entries] == [1]

    output = tmp_path / "torn_header_out.vhdx"
    recover_vhdx(path, output)
    recovered = VHDX(output)
    assert recovered.read(8) == b"\x55" * 8
    assert b"\x77" * SECTOR_SIZE not in recovered.read(BLOCK_SIZE)


def test_partial_final_data_page_is_replayed_correctly(tmp_path: Path) -> None:
    # A descriptor whose length is not a whole 4 KiB page exercises the
    # trailing-byte clipping path. Two sectors (1 KiB) inside a final page.
    partial_path = tmp_path / "partial.vhdx"
    partial = LoggedVHDXBuilder(partial_path)
    partial.set_full_block(0, prng_stream(1, BLOCK_SIZE))
    partial.build_logged_base()

    partial_length = 2 * SECTOR_SIZE  # 1 KiB, well short of a 4 KiB page
    target = partial.payload_offset(0)
    payload = bytes([0xAB]) * partial_length
    partial.append_commit(1, [(target, payload)])

    output = tmp_path / "partial_out.vhdx"
    recover_vhdx(partial_path, output)
    recovered = VHDX(output)
    assert recovered.read(partial_length) == payload
    # The untouched tail keeps the pre-commit block content.
    recovered.seek(partial_length)
    tail = recovered.read(SECTOR_SIZE)
    original_block = prng_stream(1, BLOCK_SIZE)
    assert tail == original_block[partial_length : partial_length + SECTOR_SIZE]


def test_three_commit_scenario_matches_spec_exactly(tmp_path: Path) -> None:
    """The canonical crash shape from the specification.

    Entry 1 updates a header, entry 2 changes metadata and the BAT together in
    one grouped commit, and entry 3 is only an entry header plus partial data
    (a torn write). Recovery must leave entries 1 and 2 applied and make entry
    3 invisible.
    """
    path = tmp_path / "three.vhdx"
    builder = LoggedVHDXBuilder(path)
    builder.set_full_block(0, prng_stream(1, BLOCK_SIZE))
    builder.build_logged_base()

    # Entry 1: header update.
    builder.append_commit(1, [(HEADER_SLOT_1 + 0x200, b"\x11" * SECTOR_SIZE)])

    # Entry 2: metadata and BAT modified together in a single grouped entry.
    metadata_target = builder.metadata_offset + 0x200
    bat_target = builder.bat_offset
    entry_two = [
        (metadata_target, b"\x22" * SECTOR_SIZE),
        (bat_target, _read(path, bat_target, SECTOR_SIZE)),
    ]
    builder.append_commit(2, entry_two)

    # Entry 3: torn - header sector physically present, data page cut through.
    torn_entry = encode_log_entry(3, [(builder.payload_offset(0), b"\x33" * LOG_SECTOR)])
    fragment_start = LOG_SIZE - LOG_SECTOR
    with path.open("r+b") as fh:
        fh.seek(builder.log_region_offset + fragment_start)
        fh.write(torn_entry[:LOG_SECTOR])

    plan = _build_recovery_plan(path)
    assert [entry.sequence_number for entry in plan.entries] == [1, 2]
    assert plan.torn_tail is True

    output = tmp_path / "three_out.vhdx"
    recover_vhdx(path, output)
    recovered = VHDX(output)
    # Clean log state and the torn marker never reaches any visible byte.
    assert recovered.header.log_guid == b"\x00" * 16
    full = recovered.read(VIRTUAL_SIZE)
    assert b"\x33" * SECTOR_SIZE not in full
    # Entry 2's metadata write is present on the physical image.
    assert _read(output, metadata_target, SECTOR_SIZE) == b"\x22" * SECTOR_SIZE
