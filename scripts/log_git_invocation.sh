#!/usr/bin/env sh
# Append one tab-separated line per git hook invocation, with the process chain.
#
# Why: a pathspec checkout (`git checkout -- path`) rewrites tracked files and
# fires NO reflog entry, which is exactly the rollback signature in card
# 20261127_113838. inotify sees the write but not the writer, and a git process
# lives for milliseconds — too short for a /proc sampler to catch reliably.
# `post-checkout` and `post-index-change` DO fire for those writes, and while
# the hook runs the invoking `git` is still alive in the parent chain, so its
# command line (and the shell/agent above it) can be recorded deterministically.
#
# The chain is walked, not assumed: husky inserts `sh .husky/_/<hook>` and
# `sh -e .husky/<hook>` between git and this script, so $PPID is a wrapper.
#
# Record fields, tab separated:
#   epoch  hook  cwd  git-pid  git-cmdline  parent-pid  parent-cmdline
#
# Never fails: a hook that breaks commits is worse than a missing log line.
# Disable with SLO_GIT_EVENT_LOG_DISABLE=1. Override the path with
# SLO_GIT_EVENT_LOG (the rollback watcher reads the same variable).

hook=${1:-unknown}
shift 2>/dev/null || true

[ -n "${SLO_GIT_EVENT_LOG_DISABLE:-}" ] && exit 0

log=${SLO_GIT_EVENT_LOG:-$HOME/.local/state/sloughgpt/git-events.jsonl}
mkdir -p "$(dirname "$log")" 2>/dev/null || exit 0
# Rotate at 5 MB; the watcher only ever reads the tail.
[ "$(stat -c%s "$log" 2>/dev/null || echo 0)" -gt 5242880 ] && mv -f "$log" "$log.1" 2>/dev/null

# Walk up from the hook until the process is git itself.
pid=$PPID
git_pid=""
gitcmd=""
hops=0
while [ "$hops" -lt 8 ]; do
  [ -r "/proc/$pid/cmdline" ] || break
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | sed 's/ *$//')
  first=${cmd%% *}
  if [ "${first##*/}" = "git" ]; then
    git_pid=$pid
    gitcmd=$cmd
    break
  fi
  parent=$(awk '{print $4}' "/proc/$pid/stat" 2>/dev/null)
  [ -n "${parent:-}" ] || break
  [ "$parent" -gt 1 ] || break
  pid=$parent
  hops=$((hops + 1))
done

# The parent of git is the shell / agent / editor that asked for the write.
gpcmd=""
gp=0
if [ -n "$git_pid" ]; then
  gp=$(awk '{print $4}' "/proc/$git_pid/stat" 2>/dev/null)
  if [ -n "${gp:-}" ] && [ -r "/proc/$gp/cmdline" ]; then
    gpcmd=$(tr '\0' ' ' < "/proc/$gp/cmdline" 2>/dev/null | sed 's/ *$//')
  fi
fi

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$(date +%s.%N)" "$hook" "$(pwd -P)" "${git_pid:-0}" "${gitcmd:-}" "${gp:-0}" "${gpcmd:-}" \
  >> "$log" 2>/dev/null

exit 0
