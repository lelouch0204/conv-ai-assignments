# Demo Video Clips & Transcripts (`run_output/7159800`)

**System:** `faster-whisper-small.en` → `openai/gpt-oss-20b` (`tool_calling`, `reasoning_effort=low`) → `piper-tts` (`en_US-lessac-medium`)  
**40-turn PACE-ICE H100 latency:** `p50 TTFA = 317.9 ms` | `p95 TTFA = 464.2 ms`

---

## 1. Timers (`01_timers/`)
- **Turn 1** (`01_user.wav` → `01_agent.wav`, TTFA `292.8 ms`)
  - **User:** Start a 10 minute timer for the tea.
  - **Agent:** Timer set for tea: 10 minutes.
- **Turn 2** (`02_user.wav` → `02_agent.wav`, TTFA `283.1 ms`)
  - **User:** Actually, make it 15 minutes.
  - **Agent:** Timer for tea extended to 15 minutes.
- **Turn 3** (`03_user.wav` → `03_agent.wav`, TTFA `283.2 ms`)
  - **User:** How much time is left on the time?
  - **Agent:** Tea timer: 14 minutes and 53 seconds remaining.
- **Turn 4** (`04_user.wav` → `04_agent.wav`, TTFA `201.4 ms`)
  - **User:** Cancel the timer.
  - **Agent:** Tea timer cancelled.

---

## 2. Knowledge Base Lookup (`02_lookup/`)
- **Turn 1** (`01_user.wav` → `01_agent.wav`, TTFA `380.8 ms`)
  - **User:** What time does the Corner Cup Cafe close on Saturday?
  - **Agent:** The Corner Cup Cafe closes at 14:00 on Saturday.
- **Turn 2** (`02_user.wav` → `02_agent.wav`, TTFA `464.2 ms`)
  - **User:** When is the maker space open and what floor is it on?
  - **Agent:** The makerspace is open on weekdays from 12:00 to 20:00 and is on floor 3.
- **Turn 3** (`03_user.wav` → `03_agent.wav`, TTFA `343.1 ms`)
  - **User:** Is there a swimming pool at the community center?
  - **Agent:** There is no swimming pool at the Hartwell Community Center.

---

## 3. Two-Constraint Room Booking (`03_booking/`)
- **Turn 1** (`01_user.wav` → `01_agent.wav`, TTFA `220.3 ms`)
  - **User (ASR):** I need a loom for six people with a whitebird on one day at one in the afternoon.
  - **Agent:** Which day would you like to book the room?
- **Turn 2** (`02_user.wav` → `02_agent.wav`, TTFA `269.8 ms`)
  - **User:** Actually, we need space for 8 people instead.
  - **Agent:** Which day would you like to book the room for 8 people with a whiteboard?
- **Turn 3** (`03_user.wav` → `03_agent.wav`, TTFA `465.0 ms`)
  - **User:** Tuesday at 1 in the afternoon would work.
  - **Agent:** The Cedar Room on Tuesday at 1pm can hold 8 people and has a whiteboard. Shall I book it?
- **Turn 4** (`04_user.wav` → `04_agent.wav`, TTFA `309.0 ms`)
  - **User:** Yes, please book it under the name Li.
  - **Agent:** Booked Cedar Room on Tuesday at 1pm for Li.
