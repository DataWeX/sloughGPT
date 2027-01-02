# User Experience Flows

Plain-English guide for building user-facing features. No backend jargon, no
technical implementation details — only what the user sees, clicks, and feels.

---

## Persona

This app is for **everyday people** who want AI help in daily life. They are
not developers, not ML engineers, not power users. They want things to **just
work** — one click, one tap, no setup, no confusing words.

**Golden rule:** If the UI needs an acronym, a model name, a parameter slider,
or a technical term — it's wrong.

---

**Implementation note (Nov 2026):** The chat is a plain composer — the
general agent infers intent from whatever you type (b336a7955 removed the
old per-tool ModeBar and its deep-links). "Chat That Remembers Me" lives at
`/chat`, "Talk Out Loud" is the voice mode (`/chat?mode=talk`, reached from
the mic button), and "Train My AI" is `/training`. File questions are asked
in the same chat by attaching a file.

**Executable registry (Nov 2026):** Every flow below is also an executable
spec-linked journey in `packages/journeys/flows.toml` — each `Flow` carries its
exact heading from this document as its `spec`, and
`tests/test_ux_flows_library.py` fails the suite if a heading is renamed or
a flow loses its anchor. Run them with
`.venv/bin/python -m avion journeys --flows packages/journeys/flows.toml` (`--list` shows ids + spec links;
`--flow <id>` for one; the live sweep needs a running stack).
**Exception:** flow 14 is doc-only for now — the plugins journey has no
executable sweep yet. The gate checks registry→doc anchors, so an
unregistered heading is allowed; register it when the sweep exists.

---

## Features

### 1. Chat That Remembers Me

**What the user sees:**

- Open the app → immediately start typing or talking
- The AI knows their name, their preferences, past conversations
- No "New chat" button that resets everything — memory is persistent
- A sidebar shows recent conversations by topic ("Drafting an email to mom",
  "Planning weekend trip", "Learning about climate change")
- **Long conversations stay answerable** — the oldest turns quietly scroll
  out of the AI's working window once the chat grows past the context
  limit (whole exchanges, oldest first; the current question is never the
  thing that gets dropped). If it matters later, the user repeats it —
  the AI never pretends it remembers a turn it can no longer see. The
  mobile "+ Context" note (See What the AI Sees) is how a pinned fact
  survives the scroll.

**User flow:**

1. Open app → typing cursor already blinking in input
2. Type "What was that recipe we talked about yesterday?"
3. AI remembers and answers with the recipe from yesterday's chat
4. User can scroll up through past conversations like a timeline

**What they should NOT see:**

- Model names (GPT-2, Qwen, etc.)
- Sliders for temperature, top-p, etc.
- Session IDs or chat IDs
- "New chat" as a primary action
- Token counts, cap numbers, or "context limit" error codes — the scroll
  is invisible; a hard failure (a single message larger than the whole
  window) is a plain-language "That message is too long to send —
  try a shorter one", never `E_PROMPT_TOO_LONG`

---

### 7. Talk Out Loud

**What the user sees:**

- A microphone button that pulses when listening
- A speaker button to hear the AI's response read aloud
- When speaking: the AI transcribes in real-time (words appear as you speak)
- The AI responds with both text and voice

**User flow:**

1. Tap the microphone → start speaking
2. Words appear on screen as you speak
3. AI responds with text + reads it aloud
4. Continue the conversation naturally — speak again to respond
5. Tap the microphone again to stop listening
6. Transcript is saved in the conversation history

**What they should NOT see:**

- "Speech-to-text", "text-to-speech", "ASR", "TTS", "Web Speech API"
- Language selection (auto-detect)
- Volume or speed sliders (keep defaults good)

---

### 12. Train My AI

**What the user sees:**

- A simple page with one question: "What do you want to teach me?"
- A dataset selector showing their uploaded files and collections
- A big "Start Training" button
- While training: a friendly progress bar with plain-language status ("Learning from your data...")
- After training: a before/after comparison ("Here's how I talk now vs before")

**User flow:**

1. Open the training page
2. Pick a dataset from the list (or upload a new one — "Bring your files")
3. Tap "Start Training" → training begins
4. Watch the loss chart go down (visual proof it's learning)
5. Training completes → "Your AI has been updated!" with a "Try it now" button
6. Tap "Try it now" → jumps to chat with the new model loaded
7. Optionally: see a before/after comparison of how the AI responds

**What they should NOT see:**

- Learning rate, batch size, epochs, LoRA rank, gradient accumulation
- "Configure training parameters" — defaults should work
- "RLHF", "GRPO", "KL coefficient", "warmup steps"
- Multiple training modes (turbo, session, feedback) — just one button
- Checkpoint filenames or paths
- "Hyperparameter grid search" or "model card" or "training analytics"

**Power user extras (hidden behind "Advanced" toggle):**

- Training quality slider (low / medium / high — maps to embed size + layers)
- Save/load training configs
- View detailed loss chart with step numbers
- Compare checkpoints side by side

---

### 13. Manage My Work (Kanban Board)

**What the user sees:**

- One board with their cards in simple columns: Inbox → Ready → Doing → Review → Verify → Done
- Cards can be moved forward or back; the board tells them right away if a move makes sense
- Blocked cards sit in their own lane so nothing gets lost
- A warning when a column is getting too full (WIP limit), in plain words
- A refresh button if the board looks stale

**User flow:**

1. Open the kanban page → the board loads with their cards in each column
2. Pick a card → see which columns it may legally move to
3. Move it (e.g. Ready → Doing) → the move is accepted or rejected with a short reason
4. If blocked: move it to Blocked, add context, unblock it when ready
5. Keep moving cards until everything sits in Done

**What they should NOT see:**

- Transition rule tables or engine internals (why a move is legal is enough)
- Hash chains, state signatures, or validation hashes
- Raw API errors — a rejected move gets a plain-language reason
- WIP limit numbers without context ("column full" beats "limit: 3")

---

### 14. Add an Ability (Plugins)

**What the user sees:**

- A "Plugins" list showing each installed ability with a plain-language
  name, one sentence about what it adds, and one switch
- Switching one on makes its panel appear right there in the list;
  switching it off makes it disappear — nothing else changes
- A "Look for new plugins" button for when they've added a plugin file

**User flow:**

1. Open Plugins → see "Site checks" with the switch off
2. Read one line: "Read-only checks across the app — looks at how it is
   doing and reports anything wrong"
3. Flip the switch on → the panel appears below with a "Run a check" button
4. Tap "Run a check" → results appear in the same panel, plain language
5. Flip the switch off → panel gone; the app works exactly as before

**What they should NOT see:**

- File names, Python, "plugin class", module paths, or load-error stack traces
- Lifecycle jargon ("setup", "teardown", "hooks", "registration")
- Anything broken when a plugin is off — off means gone, not error
- A plugin taking over the home screen or sidebar — abilities live in their
  panel

---

## Navigation & Layout (Plain English)

**Home screen (what they see first):**

- A greeting that matches the time of day
- A plain chat input that accepts anything — questions, tasks, files
- Below it, a few suggestion chips ("Explain quantum computing simply",
  "Write a professional email", "Help me decide between two options",
  "Brainstorm weekend activities") — one tap starts a chat
- Below that, three capability tiles that route to their journey pages:
  "Teach it" → /training, "Bring your files" → /knowledge, "Plan & track"
  → /planner

**Sidebar (simple, no tabs):**

- Recent conversations (by topic, not date)
- My files (uploaded documents)
- My gallery (saved images)
- Settings

**Settings (what a normal person would want):**

- Appearance: Light / Dark / Auto
- Voice: Choose the voice you like (friendly, calm, upbeat)
- Language: Which language to use
- Privacy: Clear my memory / Download my data
- About: What is this app?

---

## Design Principles

1. **No jargon** — If a word needs explaining, replace it.
2. **One click** — Every action should be one tap. No confirmation dialogs,
   no multi-step wizards.
3. **Silent defaults** — Everything should work with default settings.
   Advanced options are hidden unless explicitly requested.
4. **Remembers you** — The app should feel like it knows you. Name,
   preferences, history — no "Who are you?" every time.
5. **Forgiving** — Mistakes are undoable. No permanent actions without
   a safety net.
6. **Fast** — Show something immediately (even if it's a placeholder),
   then improve. Never a blank loading screen.
7. **Conversational** — Every feature is accessible through chat. If it
   can't be done by typing or talking, it's too complex.

---

## User Journeys

### The spine: Train My AI → chat

Every flow below hangs off one spine: Alex teaches an AI something about his
own life (flow 12), then talks to it like a person (flow 1). Flow 12 already
ends by handing the trained AI over to chat.

**Build order:**

1. **The brain** — the engine that runs the AI on his machine, made to survive
   real use: it starts, it answers, it stops cleanly.
2. **"Teach me"** — the training page that turns his files into an AI (flow 12).
3. **"Load for chat"** — the handoff, so what he trained is what he talks to.
4. **Chat** — where that AI answers (flow 1) as a plain composer. The general
   agent infers intent from whatever Alex types — writing, brainstorming,
   translating, deciding, explaining and wellness prompts all work in this one
   box (b336a7955 removed the old per-tool modes; none of them need their own
   page or route).
5. **"Bring your files"** feeds "Teach me" and answers file questions in chat —
   it is where the data comes from. The datasets, models and souls pages are
   places to keep what he made — supporting surfaces, not journeys.

The operator journeys — the planner board (`ux/kanban`) and watching the
factory (`ux/agents`) — are for Jon and Maya. They keep the spine running; they
never justify changing it. Their `ux/<slug>` headings are their authority;
every Alex journey above is cited by its `packages/journeys/flows.toml` id.

### Training: 3-Click Flow

**What the user sees:**

- A page titled "Teach me" with a simple subtitle: "Teach your agent from your data"
- No jargon — no "LoRA", "GRPO", "KL coefficient", "gradient accumulation"
- A 3-step pipeline: Pick data → Train → See results

**User flow:**

1. **Pick data** (click 1)
   - User sees their datasets as simple chips with names and sample counts
   - Can click a chip to select it, or use "Import" to add new data
   - Quick import from HuggingFace (one-click, no setup required)
   - Can paste text directly if no dataset exists
   - A preview shows a few lines so user knows what the data looks like
   - "Next" button advances to configure

2. **Configure & Train** (click 2)
   - Top: Text or Vision toggle (simple choice, no jargon)
   - Below: A "Recommended" banner appears automatically based on dataset size
     - Shows: "Based on your data, we recommend: LR 0.001, Batch 32, 10 epochs"
     - One "Apply" button to accept recommendations
   - Expert settings are hidden behind a "Show advanced options" toggle:
     - Only shows when user explicitly asks for it
     - Contains: epochs, batch size, learning rate, LoRA rank, tokenizer
   - "Start training" button (disabled until ready)

3. **See results** (click 3)
   - Live loss chart while training runs (visual: line going down = good)
   - Progress bar with ETA
   - When complete: "Training complete! Your AI now knows [dataset name]"
   - Checkpoint cards showing saved versions with loss and quality scores
   - "Load for chat" button to immediately use the trained model
   - "Train more" to go back and train again

**What they should NOT see:**

- Model names (GPT-2, Qwen, etc.) — just "Train from scratch" or "Continue training"
- Parameter sliders for temperature, top-p, etc.
- Session IDs, job IDs, or technical identifiers
- Jargon like "LoRA rank", "KL coefficient", "gradient accumulation"
- 15-parameter configuration forms
- Grid search, checkpoint comparison, or model card pages (power-user features)
- Webhooks, recovery cards, or API logs (system features)

**Progressive disclosure:**

- Default view: 3-step pipeline with recommended settings
- "Show advanced options" toggle reveals expert settings
- Results tab shows checkpoints and jobs (simple list, not analytics dashboard)
- No separate sub-pages for trends, compare, model-card, or grid-search

**Plain language translations:**

| Technical term  | What user sees                                  |
| --------------- | ----------------------------------------------- |
| Fine-tuning     | "Continue training"                             |
| Distillation    | "Train from scratch"                            |
| LoRA            | "Parameter-efficient mode" (hidden by default)  |
| Learning rate   | "Learning speed" (hidden by default)            |
| Batch size      | "Training batch size" (hidden by default)       |
| Checkpoint      | "Saved version"                                 |
| Loss            | "Learning progress" (visual chart, not numbers) |
| Epoch           | "Training round"                                |
| Hyperparameters | "Advanced options" (hidden by default)          |

### Planner Board — ux/kanban

**Persona:** infra-workbench user (operator), not the mainstream training
journey. The board is a work-tracking surface for everything running in the
project: what's moving, what's blocked, what's next.

**What the user sees:**

- One board: columns by state, cards with a title, priority, and tags
- Drag a card (or use the action bar) to move it between columns
- Immediate feedback when a move is accepted — or a clear reason when the
  engine rejects it ("blocked", "work in progress limit reached")
- An optional 3D view toggle for spatial overview; same board, same moves
- Refresh always re-reads the live board — no local ghost state

**User flow:**

1. **Open the board** (click 1) — see every card in its current column
2. **Move a card** (click 2) — drag or action bar; the engine validates the
   transition, then the card lands in its new column
3. **Understand a rejection** (click 3) — a rejected move says why in plain
   language, the card stays where it was

**What they should NOT see:**

- Raw transition codes, engine internals, or JSON payloads
- Silent failures — every rejected move produces visible feedback
- A different board state after refresh than the one they just acted on

### Watch the Factory — ux/agents

**Persona:** operator (Maya/Jon-class) — "which agent is doing what, right
now?" The live floor for runs already in motion. Composed onto the existing
`/agents` workbench run history as a third view mode (list / timeline /
**floor**) — surface ladder: compose first, no new route, no page-baseline
growth.

**What the user sees:**

- One station per agent on the floor, each showing its live activity state:
  idle, planning, executing (level n of m), composing, done, or failed
- Live updates while an orchestration runs — a task completion lights its
  station the moment it lands; no refresh, no polling lag
- Completed and failed runs from history hydrate the same floor (same
  stations, final states) — one view of past and present
- During an orchestration, code execution pauses the run and shows
  **Approve** / **Deny** in the orchestration panel — decisions settle
  one at a time, and silence means no
- One agent at a time from the Agent Loop panel: type a task, run it, and
  watch its steps land live (planning, each tool call and result, then the
  final answer or a plain-language reason it could not run). When a tool
  needs permission the run pauses and shows **Approve** / **Deny** — nothing
  runs until you decide, and silence means no
- Goal text and task descriptions only — never model names, token counts,
  raw event names, or JSON payloads in the default view

**User flow:**

1. **Open Agents** (click 1) — land on the workbench, run history visible
2. **Switch to Floor** (click 2) — stations by agent, active run state laid
   out spatially (the clear-code factory view)
3. **Watch a run move** (click 3) — start an orchestration or watch one
   start: stations light up as tasks dispatch and complete, the run settles
   into done or failed with a visible outcome
4. **Run one agent** (click 4) — in the Agent Loop panel, type a task and
   run it: steps appear as the agent works, settling into the Result or a
   plain-language "no model is running" message. If a step needs permission
   the run pauses — choose **Approve** or **Deny** to continue. Each step can
   be expanded to its raw frame — deliberately, per step, never by default

**What they should NOT see:**

- Raw SSE frames or internal event vocabulary (`run_start`, `EXECUTE`, …)
  pushed at them — raw frame detail exists only behind an explicit expand
  on a step the operator chose to inspect
- A floor that only updates on refresh — live means live (loading is an
  explicit state, never inferred from an empty floor)
- Ghost activity — a station still showing "working" after its run ended,
  or two sources disagreeing about a run's state (one write authority)

### Workspace & Team — ux/workspace

**Persona:** Sam the workspace owner (`USER_PERSONA.md`) — the person
accountable for seats, spend, and audit in one team deployment. Not a model
builder: the training journeys belong to Alex/Maya/Jon.

**What the user sees:**

- A workspace overview: members, datasets, training jobs and usage for the
  workspace they are in, with a switcher when they belong to more than one
- A member list with role and status (invited / active / suspended), plus a
  per-member permissions view
- Usage by member and by period, next to the quota that will enforce
- An audit trail of invitations, permission changes and key changes
- Settings for the workspace itself: name, shared data, API keys, notifications

**User flow:**

1. **Open the workspace** (click 1) — the overview lands on the current
   workspace; nothing personal, nothing global
2. **Invite a member** (click 2) — enter an email or copy the invite link; the
   member appears as "invited" immediately
3. **Set what they can do** (click 3) — pick a role; the row updates without a
   reload and the audit trail records who changed it
4. **Check the spend** (click 4) — usage per member for the period, next to the
   limit that will enforce
5. **Read the trail** (click 5) — the audit page answers "who changed this and
   when" without a database console

**What they should NOT see:**

- A role change that silently fails; every change is visible and reversible
- Usage numbers that disagree between overview and usage page (one source:
  `TokenBillingService`)
- Tenant internals, raw permission bitmasks, or JSON payloads
- An admin action that exists only in the CLI — if it is in the journey, it is
  on the page

### Knowledge Embedder — ux/embeddings

**Persona:** Alex (everyday user) — brings their files to Knowledge so the AI can
answer questions about them. Not an ML engineer: training happens behind one
button and the result is invisible except for a status light.

**What the user sees:**

- A Knowledge page titled "Knowledge" with the subtitle "Manage facts the AI remembers"
- Inside the "More — settings & intelligence" section, a "Knowledge Intelligence" card
- An "Embedder" section inside that card, with a "Train" button
- A status light showing "Trained" or "Not trained"
- After clicking Train, the status flips to "Trained"

**User flow:**

1. Open Knowledge → "Manage facts the AI remembers"
2. Open "More — settings & intelligence" → Knowledge Intelligence card
3. Find the Embedder section → click "Train"
4. Watch the status flip to "Trained"

**What they should NOT see:**

- "embed_dim", "vocab_size", "loss", "vectors", "dimensions" — the embedder's
  internals are hidden; only a trained/not-trained light shows
- Epochs, learning rate, batch size, or any training parameters — one button,
  no configuration
- Model names or technical identifiers — the AI just gets better at your files

---

## Mobile Journeys

Same golden rule as the web: plain language, no jargon, no technical terms.
These journeys are the in-code test paths for the mobile app — each one is
mapped to its implementation files and its tests in
`packages/journeys/flows.toml`, and `scripts/journey_report.py` shows per-journey
results.

### Mobile: Organize My Conversations

**What the user sees:**

- Open the conversation drawer → recent chats, just like the web sidebar
- A "+ new folder" action creates a folder (e.g. "Work", "Trips") with a typed name
- Long-press a conversation → a familiar action sheet: Rename, Move to Folder, Clone, Delete
- Moving a chat into a folder shows a small colored badge next to the title
- Tapping a folder chip in the drawer filters the list to just that folder; tap again to see everything
- "Clone" makes an exact copy of a chat (same messages, new title "... (Copy)") so experimenting doesn't destroy the original
- Starred conversations are marked with a star and stay easy to find

**What they should NOT see:**

- Session IDs, storage keys, or cache messages
- "Duplicate session" or "deep copy" — it's just "Clone"
- Anything that loses their original chat when cloning

### Mobile: See What the AI Sees

**What the user sees:**

- A quiet "+ Context" nudge above the keyboard → tap, type a note (e.g. "I'm writing a wedding speech"), Send — from now on the AI knows it in this chat
- Details → "Context Window" shows what the AI is actually holding right now: system prompt, knowledge, the back-and-forth — grouped in plain-language sections
- Each section says roughly how big it is in plain words; a refresh button re-reads the live state
- If there's nothing yet, it says so plainly — never a blank screen or an error code

**What they should NOT see:**

- Token counts as raw jargon without context, model names, or prompt IDs
- API errors or stack traces when inspection fails — a friendly "Couldn't read it, try again"

### Mobile: Branch a Conversation

**What the user sees:**

- Long-press any message → a familiar action sheet with "Branch from here"
- Tapping it forks the chat: everything up to and including that message becomes a new conversation, opened right away
- The new chat is named "... (Branch)" and shows up in the drawer beside the original — the original is never changed
- Details → "Branch Lineage" shows where this chat came from: this session first, then its parents, in plain words
- Branching from a branch keeps the whole family tree reachable

**What they should NOT see:**

- Message IDs, parent pointers, or "fork" jargon — it's "Branch from here"
- A branch that arrives missing the earlier messages it should have copied
- Any change to the original conversation

### Mobile: Annotate a Message

**What the user sees:**

- Long-press a message → "Add note" → a small note box opens under it; type something only they care about ("the punchline goes here") → Save
- The note stays pinned under that message as a soft highlighted strip — visible while scrolling, quiet enough not to shout
- Long-press again → "Edit note" to change it, or clear the text and Save to remove it
- Notes survive closing and reopening the app, and even reloading the conversation — the note finds its message again
- Clone or branch a chat and each copy keeps its own notes namespace — annotating a copy never touches the original

**What they should NOT see:**

- Message IDs, storage keys, or anything that orphans a note when the chat reloads
- Notes leaking into clones/branches of the conversation
- A blank screen or error when the notes store is empty — no note means no strip

---

## Operator Journeys

### Find a Shared Artifact — ux/artifacts

**What the operator sees:**

- Every shared file (a mockup, a showcase, a report, a screenshot) lives in one
  artifacts folder, named plainly by what it is: the topic first, then what kind
  of thing it is — like `app-shell-lowfi.html` or `typography-after.html`
- One index page lists everything in that folder, newest first, each entry
  showing its plain title, when it was made, and how big it is
- Folders (like a built showcase site) open straight to their front page from
  the index — no digging inside

**User flow:**

1. Something new is published → it is saved to the artifacts folder with a
   `<topic>-<kind>` name (no dates or random words in the filename — the index
   carries the date)
2. The publisher runs the index refresh once (`node scripts/gen_artifacts_index.mjs`)
3. Anyone looking for it later opens the index (`INDEX.md` for reading,
   `index.html` for clicking) and finds it by its title or topic — newest first

**What they should NOT see:**

- Timestamped dumps or cryptic filenames that only make sense to whoever made them
- A separate list that someone has to remember to update by hand — the index is
  regenerated from what's actually in the folder, every time
- Anything here that needs searching: two fixed locations, always the same names
