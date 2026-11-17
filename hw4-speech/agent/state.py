"""Multi-turn session state for timers, reminders, room bookings, and dialogue history."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


def format_duration_words(seconds: float) -> str:
    """Format a duration in seconds into a concise spoken phrase."""
    total = max(0, round(seconds))
    minutes, rem_seconds = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)

    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if minutes:
        parts.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
    if rem_seconds or not parts:
        parts.append(f"{rem_seconds} second" + ("s" if rem_seconds != 1 else ""))
    return " and ".join(parts)


@dataclass
class TimerEntry:
    """A single countdown timer tracked on the monotonic clock."""

    label: str
    duration_seconds: float
    started_at_monotonic: float = field(default_factory=time.monotonic)

    def remaining_seconds(self, now: float | None = None) -> float:
        """Return remaining seconds (clamped at 0.0)."""
        current = time.monotonic() if now is None else now
        elapsed = current - self.started_at_monotonic
        return max(0.0, self.duration_seconds - elapsed)


@dataclass
class ReminderEntry:
    """A reminder with a task and a spoken time of day."""

    task: str
    time_of_day: str


@dataclass
class BookingEntry:
    """A confirmed room booking."""

    room_id: str
    room_name: str
    floor: int
    day: str
    hour: str
    guest_name: str


class SessionState:
    """Tracks timers, reminders, bookings, and recent dialogue turns."""

    def __init__(self, max_history_turns: int = 8) -> None:
        self.max_history_turns = max_history_turns
        self.timers: dict[str, TimerEntry] = {}
        self.reminders: list[ReminderEntry] = []
        self.bookings: list[BookingEntry] = []
        self.history: list[dict[str, str]] = []

    def reset(self) -> None:
        """Clear all dialogue state for a fresh conversation."""
        self.timers.clear()
        self.reminders.clear()
        self.bookings.clear()
        self.history.clear()

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        """Append a user/assistant exchange and trim to max_history_turns."""
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        max_messages = self.max_history_turns * 2
        if max_messages > 0 and len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    # ---- Timer operations ----------------------------------------------------------------

    def _find_timer_key(self, label: str | None) -> str | None:
        if not self.timers:
            return None
        if not label:
            # Default to the most recently added timer if none specified.
            return list(self.timers.keys())[-1]
        norm = label.strip().lower()
        if norm in self.timers:
            return norm
        for key in self.timers:
            if norm in key or key in norm:
                return key
        if len(self.timers) == 1:
            return next(iter(self.timers))
        return None

    def set_timer(self, label: str, duration_seconds: float) -> TimerEntry:
        """Create or replace a timer."""
        clean_label = (label or "timer").strip()
        key = clean_label.lower()
        entry = TimerEntry(label=clean_label, duration_seconds=float(duration_seconds))
        self.timers[key] = entry
        return entry

    def extend_timer(self, label: str | None, delta_seconds: float, absolute_seconds: float | None = None) -> TimerEntry | None:
        """Change a timer by delta_seconds or set it to absolute_seconds."""
        key = self._find_timer_key(label)
        if key is None:
            return None
        entry = self.timers[key]
        if absolute_seconds is not None:
            entry.duration_seconds = float(absolute_seconds)
            entry.started_at_monotonic = time.monotonic()
        else:
            entry.duration_seconds = max(0.0, entry.duration_seconds + float(delta_seconds))
        return entry

    def cancel_timer(self, label: str | None) -> TimerEntry | None:
        """Cancel and remove a matching timer."""
        key = self._find_timer_key(label)
        if key is None:
            return None
        return self.timers.pop(key)

    # ---- Reminder operations -------------------------------------------------------------

    def add_reminder(self, task: str, time_of_day: str) -> ReminderEntry:
        """Add a reminder."""
        entry = ReminderEntry(task=task.strip(), time_of_day=time_of_day.strip())
        self.reminders.append(entry)
        return entry

    def cancel_reminder(self, task: str | None = None) -> ReminderEntry | None:
        """Remove a matching reminder (or the latest if task is omitted)."""
        if not self.reminders:
            return None
        if not task:
            return self.reminders.pop()
        norm = task.strip().lower()
        for idx, item in enumerate(self.reminders):
            if norm in item.task.lower() or item.task.lower() in norm:
                return self.reminders.pop(idx)
        return None

    # ---- Booking operations --------------------------------------------------------------

    def is_slot_booked(self, room_id: str, day: str, hour: str) -> bool:
        """Return True if a room/day/hour slot is already booked in this session."""
        norm_room = room_id.strip().lower()
        norm_day = day.strip().lower()
        norm_hour = hour.strip()
        return any(
            b.room_id.lower() == norm_room
            and b.day.lower() == norm_day
            and b.hour == norm_hour
            for b in self.bookings
        )

    def book_room(
        self,
        room_id: str,
        room_name: str,
        floor: int,
        day: str,
        hour: str,
        guest_name: str,
    ) -> BookingEntry:
        """Record a confirmed room booking."""
        entry = BookingEntry(
            room_id=room_id.strip().lower(),
            room_name=room_name.strip(),
            floor=int(floor),
            day=day.strip().lower(),
            hour=hour.strip(),
            guest_name=guest_name.strip(),
        )
        self.bookings.append(entry)
        return entry

    # ---- Inline state update application -------------------------------------------------

    def apply_state_update(self, update: dict | None) -> None:
        """Apply a structured action dict emitted by the LLM in inline_state mode."""
        if not isinstance(update, dict):
            return

        action = str(update.get("action", "")).strip().lower()
        if not action or action == "none":
            return

        if action == "set_timer":
            duration = update.get("duration_seconds")
            if duration is None and update.get("duration_minutes") is not None:
                duration = float(update["duration_minutes"]) * 60.0
            if duration is not None:
                self.set_timer(str(update.get("label", "timer")), float(duration))

        elif action == "extend_timer":
            abs_sec = update.get("duration_seconds")
            if abs_sec is None and update.get("duration_minutes") is not None:
                abs_sec = float(update["duration_minutes"]) * 60.0
            delta = update.get("delta_seconds")
            if delta is None and update.get("delta_minutes") is not None:
                delta = float(update["delta_minutes"]) * 60.0
            self.extend_timer(
                update.get("label"),
                delta_seconds=float(delta or 0.0),
                absolute_seconds=float(abs_sec) if abs_sec is not None else None,
            )

        elif action == "cancel_timer":
            self.cancel_timer(update.get("label"))

        elif action == "add_reminder":
            task = str(update.get("task", "")).strip()
            time_of_day = str(update.get("time_of_day", "")).strip()
            if task and time_of_day:
                self.add_reminder(task, time_of_day)

        elif action == "cancel_reminder":
            self.cancel_reminder(update.get("task"))

        elif action == "book_room":
            room_id = str(update.get("room_id", "")).strip()
            room_name = str(update.get("room_name", room_id)).strip()
            day = str(update.get("day", "")).strip()
            hour = str(update.get("hour", "")).strip()
            guest_name = str(update.get("guest_name", "")).strip()
            floor = int(update.get("floor", 1) or 1)
            if room_id and day and hour and guest_name:
                self.book_room(room_id, room_name, floor, day, hour, guest_name)

        elif action == "reset":
            self.reset()

    def summary_text(self) -> str:
        """Return a concise, live snapshot of state for the system prompt."""
        now = time.monotonic()
        lines: list[str] = []

        if self.timers:
            timer_strs = [
                f"- {t.label}: {format_duration_words(t.remaining_seconds(now))} remaining "
                f"(originally {format_duration_words(t.duration_seconds)})"
                for t in self.timers.values()
            ]
            lines.append("Active timers:\n" + "\n".join(timer_strs))
        else:
            lines.append("Active timers: none")

        if self.reminders:
            rem_strs = [f"- {r.task} at {r.time_of_day}" for r in self.reminders]
            lines.append("Reminders:\n" + "\n".join(rem_strs))
        else:
            lines.append("Reminders: none")

        if self.bookings:
            book_strs = [
                f"- {b.room_name} (floor {b.floor}) on {b.day} at {b.hour} for {b.guest_name}"
                for b in self.bookings
            ]
            lines.append("Confirmed bookings:\n" + "\n".join(book_strs))
        else:
            lines.append("Confirmed bookings: none")

        return "\n".join(lines)
