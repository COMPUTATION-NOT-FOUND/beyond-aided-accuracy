"""Run the Kotlin lint tasks through the Gradle wrapper on any OS. Backlog P1-04.

pre-commit cannot exec the gradlew shell script on Windows, so this picks gradlew.bat
there and ./gradlew everywhere else.
"""

import os
import subprocess
import sys
from pathlib import Path

TASKS = ["ktlintCheck", "detekt"]


def main() -> int:
    """Run the wrapper from the repository root and return its exit code."""
    root = Path(__file__).resolve().parent.parent
    wrapper = root / ("gradlew.bat" if os.name == "nt" else "gradlew")
    result = subprocess.run([str(wrapper), "-q", *TASKS], cwd=root, check=False)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
