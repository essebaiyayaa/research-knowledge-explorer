"""Enveloppe mince de la commande d'évaluation."""

import sys

from rke.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
