from __future__ import annotations


class Error(Exception):
    pass


class InvalidHeaderError(Error):
    pass


class InvalidSignature(Error):
    pass


class InvalidVirtualDisk(Error):
    pass


class VHDXRebaseError(InvalidVirtualDisk):
    """Raised when rebasing a differencing VHDX onto a new parent fails."""


class VHDXReplayError(InvalidVirtualDisk):
    """Raised when a VHDX metadata log cannot be safely replayed.

    The error message always names the offending file so callers processing a
    batch of disks can report which image was rejected.
    """
