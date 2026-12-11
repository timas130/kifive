"""``python -m kifive_hub`` = the ``kifive-hub`` command line."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
