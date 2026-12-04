"""Pure card-variable helpers; game data is rebuilt by release_tools.content_db."""
from typing import Any
import re
from gamedb.numeric_audit import card_ctx  # noqa: F401

def upgraded_vars(
    vars_: dict[str, Any], upgrade: dict[str, Any] | None
) -> dict[str, Any]:
    """Apply signed upgrade deltas with case-insensitive keys and synchronized X/XPower values."""
    out = dict(vars_ or {})
    lower = {k.lower(): k for k in out}
    for key, delta in (upgrade or {}).items():
        if not isinstance(delta, str) or not re.fullmatch(r"[+-]\d+", delta):
            continue
        for cand in (key.lower(), key.lower() + "power"):
            if cand in lower:
                out[lower[cand]] = out[lower[cand]] + int(delta)
    for key in tuple(out):
        if key.endswith("Power") and key[:-5] in out:
            out[key[:-5]] = out[key]
    if "OstyDamage" in out and "Damage" in out:
        out["Damage"] = out["OstyDamage"]
    return out
