"""Send results to a laboratory information system (LIS) as an HL7 v2 message.

The important part is not the format but the rule: software results leave as
preliminary (P). Only a named person can turn them into final (F).
"""
from __future__ import annotations

import math
import re
from datetime import datetime

# Local codes. Mapping them to the laboratory's own codes is an onboarding task.
CODES = {
    "CD3+ (% of lymphocytes)": ("CD3PCT", "%"),
    "CD4+ (% of CD3+)": ("CD4PCT", "%"),
    "CD8+ (% of CD3+)": ("CD8PCT", "%"),
    "CD4/CD8 ratio": ("CD4CD8", "{ratio}"),
}
ESCAPES = {"\\": "\\E\\", "|": "\\F\\", "^": "\\S\\", "&": "\\T\\", "~": "\\R\\"}
UNESCAPES = {code[1]: char for char, code in ESCAPES.items()}


def escape(text: str) -> str:
    """Characters that HL7 uses as separators must not appear in free text."""
    return "".join(ESCAPES.get(c, " " if c in "\r\n" else c) for c in text)


def unescape(text: str) -> str:
    return re.sub(r"\\([EFSTR])\\", lambda m: UNESCAPES[m.group(1)], text)


def build_oru(sample_id: str, results: dict[str, float], reviewer: str | None = None, when: datetime | None = None) -> str:
    """Build an ORU^R01 result message. Without a reviewer it stays preliminary."""
    if not sample_id.strip():
        raise ValueError("A result without sample ID must never be sent")
    unknown = set(results) - set(CODES)
    if unknown:
        raise ValueError(f"No LIS code for: {sorted(unknown)}")
    empty = [name for name, value in results.items() if not math.isfinite(value)]
    if empty:
        raise ValueError(f"No valid value for: {empty}")
    stamp = (when or datetime.now()).strftime("%Y%m%d%H%M%S")
    status = "F" if reviewer and reviewer.strip() else "P"
    sample = escape(sample_id.strip())
    lines = [
        f"MSH|^~\\&|CYTOLAB|TRAINING|LIS|LAB|{stamp}||ORU^R01|{sample}-{stamp}|T|2.5.1",
        "PID|1||TRAINING^^^LAB",
        f"OBR|1||{sample}|TCELL^T-cell panel^L|||{stamp}||||||||||||||||||{status}",
    ]
    for i, (name, value) in enumerate(results.items(), start=1):
        code, unit = CODES[name]
        obx = [""] * 17
        obx[0:3] = ["OBX", str(i), "NM"]
        obx[3] = f"{code}^{escape(name)}^L"
        obx[5] = f"{value:.2f}"
        obx[6] = unit
        obx[11] = status
        obx[14] = stamp
        obx[16] = escape(reviewer.strip()) if status == "F" else ""
        lines.append("|".join(obx).rstrip("|"))
    return "\r".join(lines) + "\r"


def parse_oru(message: str) -> dict:
    """Read the message back, as the LIS would."""
    out: dict = {"results": {}}
    for line in filter(None, message.split("\r")):
        f = line.split("|")
        if f[0] == "OBR":
            out["sample_id"], out["status"] = unescape(f[3]), f[25]
        elif f[0] == "OBX":
            out["results"][unescape(f[3].split("^")[1])] = {"value": float(f[5]), "unit": f[6], "status": f[11]}
    return out
