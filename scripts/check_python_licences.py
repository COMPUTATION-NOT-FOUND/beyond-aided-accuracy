"""Fail if a Python dependency has a licence outside the allow list.

Backlog P1-06. Run inside the training environment with
`uv run python ../scripts/check_python_licences.py`.

Runtime dependencies, the closure of `uv export --no-dev`, must all be on the allow list.
Development tools such as mypy and pytest never ship, so they only fail on a GPL family
licence. Anything else outside the allow list is printed as a notice and must appear in
docs/LICENSES.md. A distribution with no readable licence metadata fails whichever group
it is in, so it has to be looked up by a person.
"""

import re
import subprocess
import sys
from importlib import metadata

ALLOWED = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "PSF-2.0",
    # Permissive variants carried by numpy and Pillow. Recorded in docs/LICENSES.md.
    "0BSD",
    "Zlib",
    "CC0-1.0",
    "MIT-CMU",
    "HPND",
    # Permissive parts of torch's expression. Recorded in docs/LICENSES.md.
    "BSL-1.0",
    "Apache-2.0 WITH LLVM-exception",
}

COPYLEFT = re.compile(r"\b(A?GPL|LGPL)\b", re.IGNORECASE)

# Older packages carry only a classifier, not an SPDX expression. Map the common ones.
CLASSIFIER_TO_SPDX = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
}

PROJECT = "roshni-train"

# Packages that carry a permissive licence but no machine readable metadata.
# Each one is verified by hand and recorded in docs/LICENSES.md.
KNOWN: dict[str, str] = {
    # PyPI metadata says only "BSD". The repository LICENSE file is BSD-3-Clause. 2026-09-20.
    "torchvision": "BSD-3-Clause",
    # Pulled in by the kaggle CLI in the train group. Checked by hand 2026-10-02.
    "bleach": "Apache-2.0",
    "protobuf": "BSD-3-Clause",
    "tqdm": "MPL-2.0 AND MIT",
    # Dual licensed, Artistic or GPL-2.0-or-later. Taken under the Artistic licence.
    "text-unidecode": "Artistic-1.0-Perl",
    # Detector training only, never ships. AGPL, from the repository LICENSE files.
    "ultralytics": "AGPL-3.0-only",
    "ultralytics-thop": "AGPL-3.0-only",
}

# Training tools under research licences, accepted by the lead on 2026-10-25 because Roshni
# is a research tool. Allowed in dev groups only, never in the runtime closure.
RESEARCH = {"ultralytics", "ultralytics-thop", "ultralytics-platform"}


def licence_of(dist: metadata.Distribution) -> str | None:
    """Return an SPDX style licence expression for a distribution, or None if unreadable."""
    expression = dist.metadata.get("License-Expression")
    if expression:
        return str(expression).strip()
    for classifier in dist.metadata.get_all("Classifier") or []:
        if classifier in CLASSIFIER_TO_SPDX:
            return CLASSIFIER_TO_SPDX[classifier]
    free_text = dist.metadata.get("License")
    if free_text and str(free_text).strip() in ALLOWED:
        return str(free_text).strip()
    return None


def is_allowed(expression: str) -> bool:
    """OR passes when any alternative passes. AND passes only when every part passes."""
    alternatives = [part.strip("() ") for part in expression.split(" OR ")]
    return any(all(p.strip() in ALLOWED for p in alt.split(" AND ")) for alt in alternatives)


def runtime_names() -> set[str]:
    """Names in the runtime dependency closure, from uv export without dev groups."""
    result = subprocess.run(
        ["uv", "export", "--no-dev", "--no-hashes", "--no-emit-project", "--no-header"],
        check=True,
        capture_output=True,
        text=True,
    )
    names: set[str] = set()
    for line in result.stdout.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("-"):
            continue
        names.add(re.split(r"[=<>!~;\[ ]", cleaned, maxsplit=1)[0].lower())
    return names


def main() -> int:
    """Print every problem and notice, return 1 if any problem was found."""
    runtime = runtime_names()
    problems: list[str] = []
    notices: list[str] = []
    for dist in metadata.distributions():
        name = str(dist.metadata["Name"])
        if name.lower() == PROJECT:
            continue
        licence = KNOWN.get(name) or licence_of(dist)
        label = f"{name} {dist.version}"
        group = "runtime" if name.lower() in runtime else "dev"
        if licence is None:
            problems.append(f"{label} ({group}): no readable licence metadata")
        elif is_allowed(licence):
            continue
        elif group == "dev" and name.lower() in RESEARCH:
            notices.append(f"{label} ({group}): {licence}, research tool, see docs/LICENSES.md")
        elif group == "runtime" or COPYLEFT.search(licence):
            problems.append(f"{label} ({group}): {licence} is not allowed")
        else:
            notices.append(f"{label} ({group}): {licence}, dev tool only, see docs/LICENSES.md")
    for line in sorted(notices):
        print(f"notice: {line}")
    for line in sorted(problems):
        print(f"error: {line}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
