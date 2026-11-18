"""Knowledge base loading and OpenAI-compatible tool definitions/executors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .state import SessionState, format_duration_words


def load_kb(kb_path: Path) -> dict[str, Any]:
    """Load toy_kb/knowledge_base.json."""
    return json.loads(kb_path.read_text(encoding="utf-8"))


def normalize_hour(hour_text: str | None) -> str | None:
    """Normalize common time strings like '2pm', '14:00', 'noon' to 'HH:MM'."""
    if not hour_text:
        return None
    text = hour_text.strip().lower()
    if text in ("noon", "12 noon", "12:00 pm"):
        return "12:00"
    if text in ("midnight", "12:00 am"):
        return "00:00"

    is_pm = "pm" in text or "p.m." in text or "afternoon" in text or "evening" in text
    is_am = "am" in text or "a.m." in text or "morning" in text
    cleaned = "".join(ch for ch in text if ch.isdigit() or ch == ":")
    if not cleaned:
        return None
    if ":" in cleaned:
        h_str, m_str = cleaned.split(":", 1)
        hour = int(h_str)
        minute = int(m_str or 0)
    else:
        hour = int(cleaned)
        minute = 0

    if is_pm and hour < 12:
        hour += 12
    elif is_am and hour == 12:
        hour = 0

    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return f"{hour:02d}:{minute:02d}"
    return None


def find_matching_rooms(
    kb: dict[str, Any],
    state: SessionState,
    min_capacity: int | str | None = None,
    feature: str | None = None,
    day: str | None = None,
    hour: str | None = None,
) -> dict[str, Any]:
    """Search rooms matching capacity, feature, day, and hour; return matches and close alternatives."""
    cap_required = int(min_capacity) if min_capacity is not None and str(min_capacity).strip() else None
    norm_day = day.strip().lower() if day else None
    norm_hour = normalize_hour(hour)
    norm_feature = feature.strip().lower() if feature else None

    exact: list[dict[str, Any]] = []
    near_misses: list[dict[str, Any]] = []

    for room in kb.get("rooms", []):
        room_id = room["id"]
        free_map = room.get("free_hour_starts", {})
        # Remove slots already booked in this session.
        available_days: dict[str, list[str]] = {}
        for d_name, hours in free_map.items():
            open_hours = [h for h in hours if not state.is_slot_booked(room_id, d_name, h)]
            if open_hours:
                available_days[d_name] = open_hours

        cap_ok = cap_required is None or room["capacity"] >= cap_required
        feat_ok = (
            norm_feature is None
            or any(norm_feature in f.lower() for f in room.get("features", []))
        )

        day_ok = norm_day is None or norm_day in available_days
        hour_ok = True
        if norm_hour is not None:
            if norm_day is not None:
                hour_ok = norm_hour in available_days.get(norm_day, [])
            else:
                hour_ok = any(norm_hour in hrs for hrs in available_days.values())

        summary = {
            "id": room_id,
            "name": room["name"],
            "floor": room["floor"],
            "capacity": room["capacity"],
            "features": room.get("features", []),
            "free_hour_starts": available_days,
        }

        if cap_ok and feat_ok and day_ok and hour_ok:
            exact.append(summary)
        elif (cap_ok and feat_ok) or (cap_ok and not feat_ok) or (feat_ok and not cap_ok):
            near_misses.append(summary)

    return {
        "exact_matches": exact,
        "alternatives": near_misses[:3],
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a countdown timer for a given label and duration in seconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Short label, e.g. tea, pasta"},
                    "duration_seconds": {"type": "number", "description": "Duration in seconds"},
                },
                "required": ["label", "duration_seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extend_timer",
            "description": "Change an existing timer by adding delta_seconds or setting a new duration_seconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Timer label, optional if only one timer"},
                    "delta_seconds": {"type": "number", "description": "Seconds to add (or negative to subtract)"},
                    "duration_seconds": {"type": "number", "description": "New total duration in seconds"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_timer",
            "description": "Cancel an active timer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Timer label to cancel"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_timers",
            "description": "List all active timers with exact remaining time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_reminder",
            "description": "Add a reminder for a task at a specific time of day.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "time_of_day": {"type": "string"},
                },
                "required": ["task", "time_of_day"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_reminder",
            "description": "Cancel and remove a saved reminder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Reminder task to cancel"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reminders",
            "description": "List all saved reminders.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_kb",
            "description": "Look up venue hours, areas, services, and policies from the Hartwell Community Center knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or topic to search for"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_rooms",
            "description": "Search meeting rooms matching capacity, required equipment/feature, day, and hour.",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_capacity": {"type": "integer"},
                    "feature": {"type": "string", "description": "e.g. projector, whiteboard, quiet, video call kit"},
                    "day": {"type": "string", "description": "Day of week, e.g. thursday"},
                    "hour": {"type": "string", "description": "Start hour, e.g. 14:00 or 2pm"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_room",
            "description": "Confirm and record a room booking after the user has said yes and given a name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_id": {
                        "type": "string",
                        "enum": ["birch", "cedar", "elm", "fir", "pine", "maple", "oak"],
                        "description": (
                            "Room ID: birch (Birch Room), cedar (Cedar Room), elm (Elm Room), "
                            "fir (Fir Studio), pine (Pine Room), maple (Maple Hall), oak (Oak Nook)."
                        ),
                    },
                    "day": {"type": "string"},
                    "hour": {"type": "string"},
                    "guest_name": {"type": "string"},
                },
                "required": ["room_id", "day", "hour", "guest_name"],
            },
        },
    },
]


class ToolExecutor:
    """Executes tool calls against SessionState and the loaded knowledge base."""

    def __init__(self, kb: dict[str, Any], state: SessionState) -> None:
        self.kb = kb
        self.state = state

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a named tool and return a JSON string result."""
        result = self._dispatch(name, arguments)
        return json.dumps(result)

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "set_timer":
            entry = self.state.set_timer(
                str(args.get("label", "timer")),
                float(args["duration_seconds"]),
            )
            return {
                "status": "ok",
                "label": entry.label,
                "duration": format_duration_words(entry.duration_seconds),
            }

        if name == "extend_timer":
            entry = self.state.extend_timer(
                args.get("label"),
                delta_seconds=float(args.get("delta_seconds") or 0.0),
                absolute_seconds=(
                    float(args["duration_seconds"])
                    if args.get("duration_seconds") is not None
                    else None
                ),
            )
            if entry is None:
                return {"status": "not_found", "error": "No matching timer found."}
            return {
                "status": "ok",
                "label": entry.label,
                "remaining": format_duration_words(entry.remaining_seconds()),
                "duration": format_duration_words(entry.duration_seconds),
            }

        if name == "cancel_timer":
            entry = self.state.cancel_timer(args.get("label"))
            if entry is None:
                return {"status": "not_found"}
            return {"status": "ok", "cancelled": entry.label}

        if name == "list_timers":
            return {
                "timers": [
                    {
                        "label": t.label,
                        "remaining": format_duration_words(t.remaining_seconds()),
                    }
                    for t in self.state.timers.values()
                ]
            }

        if name == "add_reminder":
            entry = self.state.add_reminder(
                str(args["task"]), str(args["time_of_day"])
            )
            return {"status": "ok", "task": entry.task, "time_of_day": entry.time_of_day}

        if name == "cancel_reminder":
            entry = self.state.cancel_reminder(args.get("task"))
            if entry is None:
                return {"status": "not_found"}
            return {"status": "ok", "cancelled": entry.task}

        if name == "list_reminders":
            return {
                "reminders": [
                    {"task": r.task, "time_of_day": r.time_of_day}
                    for r in self.state.reminders
                ]
            }

        if name == "lookup_kb":
            return {
                "venue": self.kb.get("venue"),
                "opening_hours": self.kb.get("opening_hours"),
                "areas": self.kb.get("areas"),
                "services": self.kb.get("services"),
                "policies": self.kb.get("policies"),
            }

        if name == "search_rooms":
            return find_matching_rooms(
                self.kb,
                self.state,
                min_capacity=args.get("min_capacity"),
                feature=args.get("feature"),
                day=args.get("day"),
                hour=args.get("hour"),
            )

        if name == "book_room":
            room_query = str(args["room_id"]).strip().lower()
            day = str(args["day"]).strip().lower()
            hour = normalize_hour(str(args["hour"])) or str(args["hour"]).strip()
            guest_name = str(args["guest_name"]).strip()
            room = next(
                (
                    r
                    for r in self.kb.get("rooms", [])
                    if r["id"].lower() == room_query or r["name"].lower() == room_query
                ),
                None,
            )
            if room is None:
                return {"status": "error", "error": f"Unknown room {room_query!r}"}
            room_id = room["id"].lower()
            free_hours = room.get("free_hour_starts", {}).get(day, [])
            if hour not in free_hours or self.state.is_slot_booked(room_id, day, hour):
                return {
                    "status": "unavailable",
                    "error": f"{room['name']} is not free on {day} at {hour}.",
                }
            entry = self.state.book_room(
                room_id, room["name"], room["floor"], day, hour, guest_name
            )
            return {
                "status": "booked",
                "room_name": entry.room_name,
                "floor": entry.floor,
                "day": entry.day,
                "hour": entry.hour,
                "guest_name": entry.guest_name,
            }

        return {"status": "error", "error": f"Unknown tool {name!r}"}
