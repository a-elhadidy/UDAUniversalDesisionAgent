"""CultPass service layer: all reads and writes on the external CultPass database.

Exposed to the agents through the CultPass MCP server (cultpass_mcp_server.py).
Business rules are enforced here in code, not only in prompts: blocked users,
cancelled subscriptions, used-up quota, sold-out events, premium events on a
basic plan, and ownership of reservations. Write actions support dry_run=True,
which validates and returns a summary to confirm with the customer without
changing anything.

Every function returns {"ok": bool, "data": ..., "error": str | None}.
"""
import uuid
from datetime import datetime, timedelta

from sqlalchemy import func, or_

from agentic.config import FREE_CANCELLATION_HOURS, QUOTA_STATUSES
from agentic.tools.context import fail, ok
from agentic.tools.db import cultpass, external_session


def _month_start() -> datetime:
    return datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _quota_used(session, user_id: str) -> int:
    return (
        session.query(cultpass.Reservation)
        .filter(cultpass.Reservation.user_id == user_id,
                cultpass.Reservation.status.in_(QUOTA_STATUSES),
                cultpass.Reservation.created_at >= _month_start())
        .count()
    )


def _fmt_when(when: datetime) -> str:
    return when.strftime("%a %d %b %Y, %H:%M")


def _experience_dict(exp) -> dict:
    return {
        "experience_id": exp.experience_id,
        "title": exp.title,
        "location": exp.location,
        "when": _fmt_when(exp.when),
        "slots_available": exp.slots_available,
        "is_premium": bool(exp.is_premium),
    }


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------

def get_account(customer_id: str) -> dict:
    """Profile + subscription + quota for one CultPass user."""
    with external_session() as session:
        user = session.get(cultpass.User, customer_id)
        if not user:
            return fail("Customer account not found.")
        sub = user.subscription
        used = _quota_used(session, user.user_id)
        return ok({
            "user_id": user.user_id,
            "name": user.full_name,
            "email": user.email,
            "is_blocked": bool(user.is_blocked),
            "subscription": None if not sub else {
                "status": sub.status,
                "tier": sub.tier,
                "monthly_quota": sub.monthly_quota,
                "used_this_month": used,
                "remaining_this_month": max(sub.monthly_quota - used, 0),
                "started_at": sub.started_at.date().isoformat() if sub.started_at else None,
                "ended_at": sub.ended_at.date().isoformat() if sub.ended_at else None,
            },
        })


def find_customer_by_email(email: str) -> dict:
    with external_session() as session:
        user = (session.query(cultpass.User)
                .filter(func.lower(cultpass.User.email) == email.strip().lower())
                .first())
        if not user:
            return fail("No CultPass account uses this email. Ask the customer to check it.")
        return ok({"user_id": user.user_id, "name": user.full_name})


def list_reservations(customer_id: str, include_past: bool = False) -> dict:
    with external_session() as session:
        query = (session.query(cultpass.Reservation, cultpass.Experience)
                 .join(cultpass.Experience)
                 .filter(cultpass.Reservation.user_id == customer_id))
        if not include_past:
            query = query.filter(cultpass.Experience.when >= datetime.now())
        rows = query.order_by(cultpass.Experience.when).all()
        return ok([{"reservation_id": r.reservation_id, "status": r.status, **_experience_dict(e)}
                   for r, e in rows])


def search_experiences(query: str = "", location: str = "", premium_only: bool = False,
                       include_sold_out: bool = False) -> dict:
    with external_session() as session:
        q = session.query(cultpass.Experience).filter(cultpass.Experience.when >= datetime.now())
        for word in [w for w in query.lower().split() if len(w) > 2]:
            pattern = f"%{word}%"
            q = q.filter(or_(cultpass.Experience.title.ilike(pattern),
                             cultpass.Experience.description.ilike(pattern)))
        if location:
            q = q.filter(cultpass.Experience.location.ilike(f"%{location}%"))
        if premium_only:
            q = q.filter(cultpass.Experience.is_premium.is_(True))
        if not include_sold_out:
            q = q.filter(cultpass.Experience.slots_available > 0)
        return ok([_experience_dict(e) for e in q.order_by(cultpass.Experience.when).limit(20)])


# ---------------------------------------------------------------------------
# Actions (dry_run=True validates and describes, without writing)
# ---------------------------------------------------------------------------

def reserve_experience(customer_id: str, experience_id: str, dry_run: bool = True) -> dict:
    with external_session() as session:
        user = session.get(cultpass.User, customer_id)
        exp = session.get(cultpass.Experience, experience_id)
        if user is None:
            return fail("Customer account not found.")
        if exp is None:
            return fail("Experience not found. Use search_experiences to find its id.")
        sub = user.subscription
        if user.is_blocked:
            return fail("The account is blocked; reservations are not possible. Escalate to human support.")
        if not sub or sub.status != "active":
            return fail("The subscription is not active, so reservations are not possible.")
        if exp.when < datetime.now():
            return fail("This experience has already taken place.")
        if exp.slots_available <= 0:
            return fail("This experience is sold out. The customer can tap 'Notify me' in the app.")
        if exp.is_premium and sub.tier != "premium":
            return fail("This is a premium experience and the customer is on the basic plan. "
                        "They can upgrade in 'My Account' > 'Manage Plan'.")
        used = _quota_used(session, user.user_id)
        if used >= sub.monthly_quota:
            return fail(f"Monthly quota used up ({used} of {sub.monthly_quota}). "
                        "It resets on the subscription renewal day.")
        duplicate = (session.query(cultpass.Reservation)
                     .filter_by(user_id=user.user_id, experience_id=exp.experience_id, status="reserved")
                     .first())
        if duplicate:
            return fail(f"The customer already has reservation {duplicate.reservation_id} for this experience.")

        summary = (f"Reserve '{exp.title}' ({exp.location}) on {_fmt_when(exp.when)}. "
                   f"Uses 1 of the {sub.monthly_quota - used} experiences left this month.")
        if dry_run:
            return ok({"dry_run": True, "summary": summary})

        reservation = cultpass.Reservation(
            reservation_id=str(uuid.uuid4())[:6], user_id=user.user_id,
            experience_id=exp.experience_id, status="reserved",
        )
        exp.slots_available -= 1
        session.add(reservation)
        return ok({"reserved": True, "reservation_id": reservation.reservation_id, **_experience_dict(exp)})


def cancel_reservation(customer_id: str, reservation_id: str, dry_run: bool = True) -> dict:
    with external_session() as session:
        res = session.get(cultpass.Reservation, reservation_id)
        if res is None or res.user_id != customer_id:
            return fail("No reservation with this id on the customer's account. "
                        "Use list_my_reservations to find the right one.")
        if res.status != "reserved":
            return fail(f"This reservation cannot be cancelled (status: {res.status}).")
        exp = res.experience
        if exp.when < datetime.now():
            return fail("This experience has already taken place.")
        late = exp.when - datetime.now() < timedelta(hours=FREE_CANCELLATION_HOURS)
        credit_note = ("Less than 24 hours before the event: the experience credit is NOT returned."
                       if late else "The experience credit goes back to the monthly quota.")
        summary = f"Cancel reservation {res.reservation_id} for '{exp.title}' on {_fmt_when(exp.when)}. {credit_note}"
        if dry_run:
            return ok({"dry_run": True, "summary": summary})

        res.status = "cancelled_late" if late else "cancelled"
        exp.slots_available += 1
        return ok({"cancelled": True, "reservation_id": res.reservation_id,
                   "title": exp.title, "credit_returned": not late})
