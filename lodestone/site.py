"""This installation's place in the world: its time zone (docs/LAYERS.md M2: no time zone written in code).

The zone is config.json `server.timezone` (an IANA name such as "Europe/London"), else the TZ environment variable
(a service can set it in its unit, e.g. a systemd drop-in), else a fallback an app registered (the Home app registers Home
Assistant's own configured time zone, so a scripted install on a UTC box still tells local time), else the machine's current
offset (UTC in a container). The first three give a real zone that follows daylight saving; the last is a fixed offset, right
until the clocks change.
"""

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Callable, Dict, Optional, Set, Tuple

from lodestone.system_profile import load_cfg

logger = logging.getLogger("stonesage.site")


_fallback_zone: Optional[Callable[[], str]] = None
_warned: Set[str] = set()


def set_fallback_zone(fn: Optional[Callable[[], str]]) -> None:
    """An app's answer to "which zone is this house in?" when neither config nor TZ names one (Home: Home Assistant's own
    `time_zone`). fn returns an IANA name or "" and must be cheap (cache inside): it is asked on every clock read."""
    global _fallback_zone
    _fallback_zone = fn


def tz_name(cfg: Optional[Dict[str, Any]] = None) -> str:
    """The IANA name in use, or "" when only the machine's offset is known."""
    cfg = load_cfg() if cfg is None else cfg
    name = ((cfg.get("server") or {}).get("timezone") or os.environ.get("TZ") or "").strip().lstrip(":")
    if not name and _fallback_zone is not None:
        try:
            name = str(_fallback_zone() or "").strip()
        except Exception:
            name = ""        # not logged: the log handler stamps its lines with this zone (a log line here would ask for it again)
    return name


def local_tz(cfg: Optional[Dict[str, Any]] = None) -> tzinfo:
    name = tz_name(cfg)
    if name:
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo(name)
        except Exception as e:     # unknown name, or no tz database on this machine
            if name not in _warned:
                _warned.add(name)
                logger.warning("time zone %r not usable (%s); using the machine's offset", name, e)
    return datetime.now().astimezone().tzinfo


class _SiteTZ(tzinfo):
    """The installation's zone as a tzinfo that is looked up at each use (remembered for 5 s), so a zone that only becomes
    known later (Home Assistant answering after start-up) is picked up without a restart."""

    def __init__(self) -> None:
        self._seen: Tuple[float, Optional[tzinfo]] = (-1e9, None)
        self._busy = threading.local()

    def _zone(self) -> tzinfo:
        at, zone = self._seen
        if zone is not None and time.monotonic() - at <= 5:
            return zone
        if getattr(self._busy, "on", False):
            # Looking the zone up logged something, and the log handler stamps its line with this very tzinfo: answer from what
            # we have (or the machine's offset) instead of looking again, or the lookup would never finish.
            return zone or datetime.now().astimezone().tzinfo
        self._busy.on = True
        try:
            zone = local_tz()
            self._seen = (time.monotonic(), zone)
        finally:
            self._busy.on = False
        return zone

    def utcoffset(self, dt: Optional[datetime]) -> Optional[timedelta]:
        return self._zone().utcoffset(dt.replace(tzinfo=None) if dt else dt)

    def dst(self, dt: Optional[datetime]) -> Optional[timedelta]:
        return self._zone().dst(dt.replace(tzinfo=None) if dt else dt)

    def tzname(self, dt: Optional[datetime]) -> Optional[str]:
        return self._zone().tzname(dt.replace(tzinfo=None) if dt else dt)

    def fromutc(self, dt: datetime) -> datetime:
        return dt.replace(tzinfo=timezone.utc).astimezone(self._zone()).replace(tzinfo=self)


SITE_TZ = _SiteTZ()


def now(cfg: Optional[Dict[str, Any]] = None) -> datetime:
    """The current time in the installation's zone (tz-aware)."""
    return datetime.now(local_tz(cfg))


def clock(dt: datetime, cfg: Optional[Dict[str, Any]] = None) -> str:
    """A time of day the way this household says it: "2:04 PM" (default) or "14:04" with config.json
    `server.clock` = "24h". The agent repeats the clock it is shown, so every time it may speak goes through here."""
    cfg = load_cfg() if cfg is None else cfg
    if str((cfg.get("server") or {}).get("clock") or "").lower() == "24h":
        return dt.strftime("%H:%M")
    return f"{dt.hour % 12 or 12}:{dt:%M} {'AM' if dt.hour < 12 else 'PM'}"


def obsidian_vault(cfg: Optional[Dict[str, Any]] = None) -> str:
    """The user's Obsidian vault: config.json obsidian.user_vault_path, else OBSIDIAN_VAULT / OBSIDIAN_VAULT_PATH,
    else "" (no vault configured: callers skip it)."""
    cfg = load_cfg() if cfg is None else cfg
    return ((cfg.get("obsidian") or {}).get("user_vault_path") or os.environ.get("OBSIDIAN_VAULT")
            or os.environ.get("OBSIDIAN_VAULT_PATH") or "")


def describe(cfg: Optional[Dict[str, Any]] = None) -> str:
    """'Europe/London (BST)' for status pages."""
    abbr = datetime.now(local_tz(cfg)).strftime("%Z")
    name = tz_name(cfg)
    return f"{name} ({abbr})" if name and abbr and abbr != name else (name or abbr)
