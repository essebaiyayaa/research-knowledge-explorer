"""Bloque toute ouverture de socket pendant les tests unitaires."""

from __future__ import annotations

import socket

import pytest


class UnitNetworkBlocked(RuntimeError):
    """Connexion réseau interdite dans tests/unit/."""


def _blocked_connect(self, *args, **kwargs):  # noqa: ANN001
    raise UnitNetworkBlocked("connexion reseau interdite dans les tests unitaires")


@pytest.fixture(autouse=True)
def block_unit_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect)
