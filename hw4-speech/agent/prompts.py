"""System prompt builders and inline state delimiter parsing."""

from __future__ import annotations

import json
from typing import Any

from .state import SessionState

STATE_DELIMITER = "||STATE||"


def format_compact_kb(kb: dict[str, Any], state: SessionState) -> str:
    """Format toy_kb/knowledge_base.json into a compact, token-efficient block."""
    venue = kb.get("venue", {})
    lines: list[str] = [
        f"Venue: {venue.get('name', 'Hartwell Community Center')} ({venue.get('floors', 3)} floors)"
    ]

    hours = kb.get("opening_hours", {})
    hours_parts = [
        f"{day.capitalize()} {info['open']}-{info['close']}"
        for day, info in hours.items()
    ]
    lines.append("Opening hours: " + "; ".join(hours_parts))

    lines.append("Areas:")
    for area in kb.get("areas", []):
        lines.append(f"- {area['name']} (floor {area['floor']}): {area['text']}")

    lines.append("Services:")
    for svc in kb.get("services", []):
        lines.append(f"- {svc['name']} (floor {svc['floor']}): {svc['text']}")

    lines.append("Policies:")
    for pol in kb.get("policies", []):
        lines.append(f"- {pol['topic']}: {pol['text']}")

    lines.append("Rooms (1-hour slots):")
    for room in kb.get("rooms", []):
        room_id = room["id"]
        free_parts = []
        for day, slots in room.get("free_hour_starts", {}).items():
            open_slots = [s for s in slots if not state.is_slot_booked(room_id, day, s)]
            if open_slots:
                free_parts.append(f"{day.capitalize()} {', '.join(open_slots)}")
        features = ", ".join(room.get("features", []))
        lines.append(
            f"- {room['name']} (id={room_id}, floor {room['floor']}, cap {room['capacity']}, "
            f"features: {features}): free {'; '.join(free_parts) or 'none'}"
        )

    return "\n".join(lines)


def build_system_prompt(
    kb: dict[str, Any],
    state: SessionState,
    agent_mode: str,
) -> str:
    """Build the system prompt for either inline_state or tool_calling mode."""
    base_rules = (
        "You are a helpful spoken voice assistant for Hartwell Community Center.\n"
        "Follow these rules strictly:\n"
        "1. Speak in 1 or 2 short, natural sentences on a single line suitable for text-to-speech. Never use newlines, bullet lists, markdown, or emojis in your spoken reply.\n"
        "2. Repeat back key values you acted on (duration, room, floor, day, time, name).\n"
        "3. Never invent facts. If the knowledge base does not contain the answer, say so honestly and offer what you do know.\n"
        "4. Never guess or assume a missing timer duration, reminder time, or booking constraint. If any required detail is missing, ask one short question for it without taking any action.\n"
        "5. For room bookings: collect day/time, people count, and equipment/feature. Only cite rooms, capacities, features, and free hours that appear verbatim in the Knowledge Base (if a day is not listed for a room, it is not free on that day). Ask for confirmation before booking; if no room satisfies all constraints, state the conflict and offer the closest valid alternative; if the user changes a constraint, re-search.\n"
    )

    if agent_mode == "tool_calling":
        return (
            base_rules
            + "\nUse the provided tools to manage timers, reminders, KB lookups, and room searches/bookings.\n"
            + f"\nCurrent session state:\n{state.summary_text()}"
        )

    kb_text = format_compact_kb(kb, state)
    state_instructions = (
        "\nAfter your spoken reply, ALWAYS append a single newline and `||STATE||` followed by a compact JSON action object.\n"
        "Valid actions:\n"
        '- {"action":"none"}\n'
        '- {"action":"set_timer","label":"tea","duration_seconds":600}\n'
        '- {"action":"extend_timer","label":"tea","duration_seconds":900}\n'
        '- {"action":"cancel_timer","label":"tea"}\n'
        '- {"action":"add_reminder","task":"<task>","time_of_day":"<time>"}\n'
        '- {"action":"cancel_reminder","task":"<task>"}\n'
        '- {"action":"book_room","room_id":"<id>","room_name":"<name>","floor":1,"day":"<day>","hour":"HH:MM","guest_name":"<name>"}\n'
        "Examples:\n"
        "User: Start a ten minute timer for the tea.\n"
        "Ten minutes for the tea, starting now.\n"
        '||STATE|| {"action":"set_timer","label":"tea","duration_seconds":600}\n'
        "User: Remind me to call the dentist.\n"
        "At what time?\n"
        '||STATE|| {"action":"none"}\n'
    )

    return (
        base_rules
        + state_instructions
        + f"\nKnowledge Base:\n{kb_text}\n\nCurrent session state:\n{state.summary_text()}"
    )


def split_spoken_and_state(full_text: str) -> tuple[str, dict[str, Any] | None]:
    """Split a raw LLM response into (spoken_reply, parsed_state_dict)."""
    if STATE_DELIMITER not in full_text:
        return full_text.strip(), None

    spoken, raw_state = full_text.split(STATE_DELIMITER, 1)
    spoken = spoken.strip()
    raw_state = raw_state.strip()
    if not raw_state:
        return spoken, None

    try:
        parsed = json.loads(raw_state)
        return spoken, parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return spoken, None
