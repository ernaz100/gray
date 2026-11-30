"""Where things are on the machine that runs the Replica benchmark (set GRAY_LOCAL to move them)."""
import os
from pathlib import Path

LOCAL = Path(os.environ.get("GRAY_LOCAL", "/home/ericnazarenus/agent-workspace/gray/local"))  # data/, dinov3/, replica-sdk/, env/, env-habitat/
DATA = LOCAL / "data"
REPO = Path(__file__).resolve().parent.parent
WORK = LOCAL / "replica_env"  # rendered views, results, runs/
