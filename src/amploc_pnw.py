#!/usr/bin/env python
"""amploc CLI with the PNWstore wave_source adapter installed.

Drop-in replacement for the `amploc` entry point:

    python src/amploc_pnw.py calc-catalog config/rainier_config.yaml

Use this instead of bare `amploc` for any command that reads waveforms
(calc-catalog, calc-locations, check-configuration, ...).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from amploc_pnwstore import install

install()

from amploc.cli import cli

if __name__ == "__main__":
    cli()
