#!/usr/bin/env bash
# Install (or refresh) the rollback watcher as a systemd user service.
#
#   scripts/install_rollback_watch.sh
#
# Deploys from a detached worktree pinned to origin/main rather than from a
# session checkout: the watcher must survive the rollback it is watching for,
# and session checkouts come and go. Mirrors kanban-sync-wt's reasoning.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WT="${ROLLBACK_WATCH_WT:-$HOME/.cache/rollback-watch-wt}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

git -C "$REPO_ROOT" fetch origin main --quiet
if [ -e "$WT/.git" ]; then
  git -C "$WT" fetch origin main --quiet
  git -C "$WT" checkout --detach --quiet --force origin/main
else
  git -C "$REPO_ROOT" worktree add --detach "$WT" origin/main --quiet
fi

install -Dm644 "$REPO_ROOT/infra/systemd-user/rollback-watch.service" \
  "$UNIT_DIR/rollback-watch.service"
systemctl --user daemon-reload
systemctl --user enable rollback-watch.service
# `enable --now` would leave an already-running watcher on the previous
# revision; a refresh must actually deploy the new code.
systemctl --user restart rollback-watch.service
systemctl --user --no-pager --lines=5 status rollback-watch.service || true
