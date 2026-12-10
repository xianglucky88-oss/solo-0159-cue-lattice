"""Allow ``python -B -m cuelattice.routing request.json``."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
