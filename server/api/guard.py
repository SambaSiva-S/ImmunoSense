"""The security layer: notices odd sessions and refuses ended ones.

Every signed-in request passes through SessionGuard.check():

  1. A session that was signed out is refused at once. Without this, Supabase's
     login pass keeps working until it expires, up to an hour later.
  2. New devices and unusually busy sessions are written down. Nothing is blocked
     for being odd: this is watch-only until we know what normal use looks like.

It looks at counts, times and the kind of device. It never sees what people write.
If it breaks, requests are let through: the login and the database rules still
protect the data, and people keep access to their own health records.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError

from server.api.tracelog import get_trace_id, log
from server.db.models import AccessLog, LoginSession
from server.db.user_context import user_session

RECHECK = 30            # seconds before asking the database about a session again
LAST_SEEN_EVERY = 900   # seconds between "last seen" updates
RETRY_AFTER = 300       # seconds to leave the database alone after a failure
BUSY_READS, BUSY_WINDOW = 150, 300  # a person opening every screen makes about 20 reads
REMEMBER = 5000         # sessions kept in memory


class SessionEnded(Exception):
    """This session was signed out."""


def device_name(user_agent: str | None) -> str:
    """A name people recognise, such as "Chrome on Windows". Nothing more exact is kept."""
    ua = (user_agent or "").lower()
    if "okhttp" in ua:
        return "Android app"
    if "cfnetwork" in ua:
        return "iPhone app"
    system = next((n for k, n in (("iphone", "iPhone"), ("ipad", "iPad"), ("android", "Android"), ("windows", "Windows"),
                                  ("mac os", "Mac"), ("cros", "Chromebook"), ("linux", "Linux")) if k in ua), None)
    browser = next((n for k, n in (("edg", "Edge"), ("firefox", "Firefox"), ("fxios", "Firefox"), ("crios", "Chrome"),
                                   ("chrome", "Chrome"), ("safari", "Safari")) if k in ua), None)
    return f"{browser} on {system}" if browser and system else "Another device"


def _event(user_id: str, kind: str) -> AccessLog:
    return AccessLog(user_id=user_id, accessor_id=user_id, action="security",
                     resource=f"security.{kind}", request_id=get_trace_id())


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)  # SQLite drops the zone


class SessionGuard:
    def __init__(self, session_factory):
        self.sf = session_factory
        self._known: OrderedDict[str, float] = OrderedDict()  # session -> fine until; 0 = ended
        self._reads: dict[str, deque] = {}
        self._told: dict[str, float] = {}
        self._down_until = 0.0
        self._refused: deque = deque(maxlen=10_000)

    # ------------------------------------------------------------ each request

    def check(self, claims: dict, method: str, user_agent: str | None) -> None:
        """Raise SessionEnded if this session was signed out. Never raises anything else."""
        session_id, user_id = str(claims.get("session_id") or ""), str(claims["sub"])
        if not session_id:
            return
        now = time.monotonic()
        until = self._known.get(session_id)
        if until == 0:
            raise SessionEnded
        try:
            if (until is None or until < now) and now >= self._down_until:
                self._look_up(session_id, user_id, claims, user_agent)
                self._remember(session_id, now + RECHECK)
            if method == "GET":
                self._count_read(session_id, user_id, now)
        except SessionEnded:
            self._remember(session_id, 0)
            raise
        except Exception as exc:  # noqa: BLE001 - see the note at the top of this file
            self._down_until = now + RETRY_AFTER
            log.error(f"security layer unavailable, letting requests through: {type(exc).__name__}")

    def _remember(self, session_id: str, until: float) -> None:
        if self._known.get(session_id) == 0:
            return  # ended stays ended, even if an older check finishes late
        self._known[session_id] = until
        self._known.move_to_end(session_id)
        while len(self._known) > REMEMBER:
            gone, _ = self._known.popitem(last=False)
            self._reads.pop(gone, None)
            self._told.pop(gone, None)

    def _look_up(self, session_id: str, user_id: str, claims: dict, user_agent: str | None) -> None:
        now = datetime.now(timezone.utc)
        with user_session(self.sf, user_id) as s:
            row = s.get(LoginSession, session_id)
            if row is not None:
                if row.ended_at is not None:
                    raise SessionEnded
                if now - _utc(row.last_seen) > timedelta(seconds=LAST_SEEN_EVERY):
                    row.last_seen = now
                    s.commit()
                return
            device = device_name(user_agent)
            earlier = s.execute(select(LoginSession.device).where(LoginSession.user_id == user_id)).scalars().all()
            # Someone pressed "sign out other devices" after this login was issued.
            cutoff = s.execute(select(func.max(AccessLog.occurred_at)).where(
                AccessLog.user_id == user_id, AccessLog.resource == "security.others_signed_out")).scalar()
            ended = cutoff is not None and _utc(cutoff).timestamp() > float(claims.get("iat") or 0)
            s.add(LoginSession(session_id=session_id, user_id=user_id, device=device, first_seen=now, last_seen=now,
                               ended_at=now if ended else None, ended_reason="others" if ended else None))
            if earlier and device not in earlier and not ended:
                s.add(_event(user_id, "new_device"))
            try:
                s.commit()
            except IntegrityError:
                return  # two first requests at once: the other one saved it
        if ended:
            raise SessionEnded

    def _count_read(self, session_id: str, user_id: str, now: float) -> None:
        reads = self._reads.setdefault(session_id, deque())
        reads.append(now)
        while reads and reads[0] < now - BUSY_WINDOW:
            reads.popleft()
        if len(reads) > BUSY_READS and now - self._told.get(session_id, -1e9) > 3600:
            self._told[session_id] = now
            with user_session(self.sf, user_id) as s:
                s.add(_event(user_id, "busy_session"))
                s.commit()

    def refused_login(self) -> None:
        """A request arrived with a login that isn't valid."""
        self._refused.append(time.time())

    # ------------------------------------------------------------ for the person

    def end(self, user_id: str, current: str, scope: str) -> int:
        """End this session, or every other one. Returns how many were ended."""
        now = datetime.now(timezone.utc)
        mine = LoginSession.session_id == current if scope == "this" else LoginSession.session_id != current
        with user_session(self.sf, user_id) as s:
            ids = s.execute(select(LoginSession.session_id).where(
                LoginSession.user_id == user_id, LoginSession.ended_at.is_(None), mine)).scalars().all()
            s.execute(update(LoginSession).where(LoginSession.user_id == user_id, LoginSession.session_id.in_(ids))
                      .values(ended_at=now, ended_reason=scope))
            s.add(_event(user_id, "signed_out" if scope == "this" else "others_signed_out"))
            s.commit()
        for i in ids:
            self._remember(i, 0)
        return len(ids)

    def sessions(self, user_id: str, current: str) -> list[dict]:
        with user_session(self.sf, user_id) as s:
            rows = s.execute(select(LoginSession).where(
                LoginSession.user_id == user_id, LoginSession.ended_at.is_(None),
                LoginSession.last_seen > datetime.now(timezone.utc) - timedelta(days=90))
                .order_by(LoginSession.last_seen.desc()).limit(50)).scalars().all()
            return [{"device": r.device, "this_device": r.session_id == current,
                     "first_seen": _utc(r.first_seen).isoformat(), "last_seen": _utc(r.last_seen).isoformat()} for r in rows]

    # ------------------------------------------------------------ for the status page

    def summary(self) -> dict:
        """How often each thing happened in the last day, for everyone together. No names."""
        day_ago = time.time() - 86400
        counts = {"refused_logins": sum(t > day_ago for t in self._refused)}
        with self.sf() as s:
            if s.bind.dialect.name == "postgresql":
                rows = s.execute(text("SELECT kind, times FROM audit.security_summary()")).all()
            else:
                rows = s.execute(select(AccessLog.resource, func.count()).where(AccessLog.action == "security")
                                 .group_by(AccessLog.resource)).all()
        counts.update({kind.removeprefix("security."): n for kind, n in rows})
        return counts
