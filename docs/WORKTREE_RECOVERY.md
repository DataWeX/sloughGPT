# Checkout Damage — Prevention & Recovery Runbook

Two failure classes have damaged checkouts in this repo. **Class 1 — the
2026-10-21 wipe** (below): a heuristic `rm -rf` deleted live worktrees.
**Class 2 — crash truncation** (recurring; see § Second failure class): an
unclean host reset leaves zero-byte git objects/refs and NUL-filled files. Both
are repairable without losing committed work, and both have a "never do this"
list.

> Incident 2026-10-21: a disk-pressure cleanup script deleted **75 directories
> under `~/.cache`**, including ~60 registered git-worktree checkouts created by
> sessions. Committed work survived; uncommitted work in those checkouts was
> lost. This runbook is the prevention policy + the recovery steps.
> Card: `28267883`. Incident context: AGENT_SYNC entry 2026-10-21 ~12:15.

## TL;DR

- **`~/.cache/wt-*` are often LIVE git worktrees, not caches.** Never sweep
  them by name pattern. The source of truth for liveness is
  `git worktree list` (plus `git worktree prune` for dangling admin entries).
- Recovery for a wiped worktree is mechanical:
  `git worktree prune` + `git worktree add <path> <branch>`.
- **There is no opencode "restart GC"** (see Diagnosis) — no tool setting to
  disable, nothing to hook an auto-stash into. The real hazard was one session's
  heuristic `rm -rf` glob over `~/.cache`.
- **Crash truncation is a different class** — zero-byte `.git` objects/refs and
  NUL-filled files after an unclean host reset. Delete only **empty** files,
  `git fetch --refetch origin`, verify with `git fsck --connectivity-only`.
  Full repair: § Second failure class.

## Diagnosis (evidence, verbatim)

**Root cause — neither opencode restart-GC nor systemd-tmpfiles.** A peer
session fighting ENOSPC ran an "orphaned cache dirs" recovery script with
`cwd` = the repo root (server log
`~/.local/share/opencode/log/opencode.log`, line 24635):

```
timestamp=2026-10-21T10:38:49.492Z level=INFO run=49607630
message="spawning process" command=/usr/bin/bash
args=["-c","cd \"/home/mana/Documents/Default Project/sloughGPT\"; before=$(df --output=avail -k / | tail -1); n=0;
for c in ~/.cache/wt-* ~/.cache/slog-*; do [ -e \"$c\" ] || continue; base=$(basename \"$c\"); wt=\".${base}\";
if [ ! -d \"$wt\" ]; then rm -rf \"$c\" && n=$((n+1)); fi; done; ..."]
```

Its recorded tool result (session `ses_ea74ee1d8ffdIUbl1zkwjjf4Mr`, titled
"SLO reminder CLI script update check"):

```
deleted 75 orphaned cache dirs
freed: 8829 MB

/dev/mapper/data-root  113G   98G  9.2G  92% /
```

and the peer's own reasoning: _"Freed **8.8G** — disk now at **92% with 9.2G
free** (was 612M / 100%) … I deleted only orphaned worktree caches (75 dirs) —
pure build/test cache for nonexistent worktrees. Not user data."_

**Why the guard failed.** The script's check `if [ ! -d ".${base}" ]` assumes
worktrees live _in-repo_ as `.wt-*` and that `~/.cache/wt-*` are disposable
copies. In reality many sessions register their worktrees **at**
`~/.cache/wt-*` (they appear in `git worktree list`). Exactly the two dirs with
in-repo twins — `.wt-g7` and `.wt-iso` exist — survived; everything else under
the `wt-*` / `slog-*` globs was deleted. Non-matching neighbours
(`~/.cache/gene-*`, `merge-verify/premerge`, `tui-port-src`) were untouched,
which is why the survivor set looks arbitrary.

**Timeline — the "restart GC" attribution was a misattribution**
(discovery-after-restart; all timestamps UTC, local ≈ UTC+1):

| Time (UTC)        | Event                                                                                                   |
| ----------------- | ------------------------------------------------------------------------------------------------------- |
| 10:38:49          | **The wipe** (script above, run=49607630)                                                               |
| 10:50:32–10:53:48 | opencode restart burst (`cli starting` runs eab02700, da8d3527, d959eef8, 46de8efa, 9e68f7f5, 7a071dd3) |
| ~12:15            | Incident reported ("opencode restart GC'd ~60 worktrees")                                               |

The restart came **12+ minutes after** the deletion was already recorded, and
the restart window contains no destructive processes (only git snapshot
bookkeeping: `update-index`, `diff-files`, `ls-files`, `write-tree`).

**Exonerations (checked, not assumed):**

- **systemd-tmpfiles** — no rule in `/etc/tmpfiles.d`, `/usr/lib/tmpfiles.d`,
  `~/.config/tmpfiles.d` touches `~/.cache` (only `/run`, `/var/cache`, `/home`
  perms); zero journal entries for tmpfiles/`.cache` in 10:00–13:00Z.
- **opencode** — the serving binary is the desktop app's bundled CLI
  (`~/.config/ai.opencode.desktop/cli/2.1.2-x64/opencode-cli`); strings show
  only _explicit_ worktree operations (`worktree_remove`, "Remove worktree",
  "Removed worktree"), no restart-time GC. opencode's own worktrees live under
  `~/.local/share/opencode/worktree/` (e.g. `brave-canyon`, `swift-lagoon`) and
  were not affected.
- **Side casualty:** every `~/.cache/slog-*` was deleted too (no `.slog-*`
  twins exist anywhere, so the guard could never spare one).

## Prevention (policy — card 28267883)

1. **NEVER bulk-delete `~/.cache` directories by name pattern.** Globs like
   `wt-*` / `slog-*` match live checkouts. `git worktree list` is the source of
   truth for what is alive.
2. **Staleness is defined by git, not by sibling-directory existence**: a
   checkout dir is only disposable when it is absent from
   `git worktree list --porcelain` _after_ `git worktree prune` — and even
   then, deleting files is a File-Safety action requiring user approval.
3. **ENOSPC recovery order:** reclaim package/tool caches first —
   `conda clean -a`, `npm cache clean --force`, `pip cache purge`, old
   `/tmp` logs — never sibling worktrees (they are shared-objects-cheap but
   working-tree-expensive to lose).
4. The card's original options ("disable restart-GC" / "auto-stash before GC")
   are moot: there is no restart-GC (evidence above) and therefore no GC hook
   to attach a stash to. The glob-sweep rule replaces both.
5. **The mechanism for point 2 is `scripts/prune-worktrees.sh`** (landed
   `9eda5288f`, 2026-11-13) — use it instead of hand-running
   `git worktree remove` across a set. It never takes a name pattern: targets
   come from `git worktree list` (or explicit `--path`), and a worktree is
   prunable only when three independent gates all pass —
   **git's own cleanliness gate** (removal runs _without_ `--force`, so git
   itself refuses modified/untracked trees), **liveness** (`/proc/*/cwd`, so a
   session parked at a prompt is not read as idle), and **recency**
   (`--max-age` minutes, default 60). It **dry-runs by default**; `--apply`
   performs removals. Removing a worktree never touches its branch or any
   commit — only uncommitted changes are at risk, which is what the gates
   protect. Measured the day it landed: 115 → 33 worktrees, 98% → 78% disk
   (~21 GB back), 0 failures, 1,019 branches intact.

## Recovery runbook

For each wiped worktree (old path `P`, branch `B`):

```bash
git worktree prune                                    # 1. drop the dangling admin entry
git worktree add P B                                  # 2a. recreate on its branch
git -C P status && git -C P log --oneline -1          # 3. verify
```

- Detached checkouts (no branch): `git worktree add --detach P <sha>` — the
  sha is visible in the incident's `git worktree list` output or in the
  opencode log for that session.
- Branch checked out elsewhere: `git worktree add -B B P <start-point>`.
- Sessions whose cwd lived in the wiped worktree: move them back with
  `opencode session move` once the dir exists again.

**What is and is not recoverable:**

- **Committed work: always safe** — worktrees share the main object store;
  branch refs were never touched.
- **Uncommitted/untracked changes in the wiped checkout: unrecoverable.**
  If a checkout dir still exists partially, do not write into it — copy it
  aside first.

Proven on 2026-10-21 for the CI-red lane:

```bash
git worktree prune
git worktree add /home/mana/.cache/wt-web-act fix/ci-negative-k-pin   # recovered, work intact
```

## Second failure class — crash truncation (zero-byte objects/refs, NUL-filled files)

**Recurs on unclean host shutdown, not on worktree deletion.** Three occurrences
recorded (2026-12-04, 2026-12-06, 2026-12-07), each costing 15–30 min of repair.
Card: `20261207_041201`.

### Symptoms

- `git fsck` / `git fetch` report **empty object files** —
  `error: object file .git/objects/fe/2b89… is empty` — followed by
  `invalid sha1 pointer` for whatever ref points at them (often
  `refs/remotes/origin/main` and `origin/HEAD`).
- `find .git/refs -type f -size 0` lists a branch or remote ref.
- `git cat-file -t <sha>` fails for a commit that is definitely on the remote.
- A file you were editing ends in thousands of NUL bytes (`SyntaxError: source
code cannot contain null bytes`), or a JSONL journal is NUL-truncated
  mid-record.
- A tracked `.kanban/board.jsonl` / `manifest.json` is 0 bytes in a worktree.

### Repair (verified on every occurrence)

```bash
# 1. Delete only EMPTY objects/refs — a size test, never a name test.
find .git/objects -mindepth 2 -maxdepth 2 -type f -size 0 -delete
find .git/refs -type f -size 0 -delete

# 2. Restore the objects. Plain fetch is enough when refs moved. When the ref
#    tips are already correct but their objects are empty, negotiation says
#    "up to date" — force a full re-download instead:
git fetch origin
git fetch --refetch origin

# 3. Verify. Both must be clean.
git rev-list --objects --missing=print origin/main | grep -c '^?'   # expect 0
git fsck --connectivity-only                                        # expect no errors
```

Tracked files:

- **NUL-filled tracked file:** `git checkout -- <file>`, then re-apply the
  uncommitted edits. Truncating at the first NUL only works when the content
  before it is complete — the 2026-12-07 script had NULs interleaved, so
  truncation silently lost code and restoring from HEAD was the correct call.
- **0-byte `.kanban/*` in a sync worktree:** that is an interrupted export, not
  canonical data. The next `scripts/kanban_sync.sh` run resets the worktree to
  `origin/main` and re-exports, so it self-heals — do not commit the empty copy.
  The canonical store (`~/.config/kanban/`) is the source of truth.

### What must not be done

- **Never delete non-empty objects.** The repair is a size test (`-size 0`),
  not a directory sweep.
- **Never `git reset` or rewrite a ref** to silence fsck — the ref is fine; the
  object behind it is missing.
- **Never `git gc --prune=now`** while objects are empty; it can bake the loss in.
- **Never bulk-remove worktrees** (class 1's rule still applies).

### Cause (named: lifecycle + writers)

**Lifecycle — the host resets; it does not shut down.** Evidence from the
2026-12-07 occurrence: the previous boot's journal ends mid-activity (a
`GET /health 200` line) with **zero** `Reached target Shutdown` /
`systemd-shutdown` markers; the next boot starts **2 s later**; `last -x`
records no `shutdown` entry at all; and the journal shows a burst of 0–11 s
boots (19:38–19:40) — a boot loop, not a reboot. This is a power-loss-class
reset (battery/thermal/forced). The opencode server restart that surfaces the
corruption is a **consequence** of the machine reset, not its cause.

**Writers — nothing fsyncs.** Measured on this box (git 2.43.0, `core.fsync`
unset): `git hash-object -w` makes **0** fsync calls and `git add` + `commit`
makes **0**; with `core.fsync=all` the loose object gets 1. The grib journal and
opencode's file writes do not fsync either. On ext4 with delayed allocation, an
unclean reset can journal a new file's inode (size 0) without its data — the
zero-byte loose object or ref — or extend a file's size while the new tail
reads back as NUL. Those are exactly the two signatures above.

**Why no utility:** the writes are lost in the kernel/disk gap before any
process can observe them; a CLI would only automate the commands above. The
card's product call is therefore **defer automation** — document the repair and
name the writer.

### Optional hardening (measured; not applied)

`git config core.fsync all` makes git fsync loose objects and refs (1 fsync per
object write): a 30-commit probe went **0.86 s → 2.63 s** (+59 ms/commit). It
shrinks the window for git's own files only — tracked files written by
grib/opencode still need their own fsync, and a storage stack that reports
unflushed data as flushed can still lose it. Left as a deliberate decision.

### Recurrence log

| Date       | Found                                                                                                                                                                               | Recovery                                                          |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| 2026-12-04 | zero-byte loose objects                                                                                                                                                             | delete empties + fetch                                            |
| 2026-12-06 | 5 empty objects + empty `refs/heads/pr451`                                                                                                                                          | same                                                              |
| 2026-12-07 | 12 empty loose objects (incl. pushed commits `de6372ff2`, `a197f8b29`), empty remote ref, 0-byte `.kanban/*` in a worktree, NUL-filled tracked script, NUL-truncated `claims.jsonl` | delete empties, `git fetch --refetch`, restore from HEAD / backup |

## Open — survey of affected sessions

Sessions that owned any of the ~60 wiped `~/.cache/wt-*` checkouts should run
the recovery above for their branch and report any **uncommitted** losses in
AGENT_SYNC (the wipe deleted whole dirs, so losses cannot be enumerated from
here). The deleted set is not fully reconstructible: admin entries were pruned;
survivors are exactly `wt-g7`, `wt-iso` plus all non-`wt-*`/`slog-*`
neighbours.
