"""Configure readable logs once when a command starts."""
import logging
import sys


def setup_logging(level="INFO"):
    logging.basicConfig(level=level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
