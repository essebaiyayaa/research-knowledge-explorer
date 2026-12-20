"""Le garde-fou unitaire refuse une connexion socket."""

from __future__ import annotations

import socket

import pytest


def test_unit_socket_connect_is_blocked() -> None:
    sock = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="connexion reseau interdite"):
            sock.connect(("127.0.0.1", 9))
    finally:
        sock.close()
