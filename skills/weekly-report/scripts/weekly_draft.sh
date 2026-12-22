#!/usr/bin/env bash
# Generate the scheduled weekly-report draft and manage its cron entry.
#
#   weekly_draft.sh install    add or refresh the cron entry (idempotent)
#   weekly_draft.sh status     show the entry, the last run, and the drafts
#   weekly_draft.sh uninstall  remove the entry
#   weekly_draft.sh run        write the draft now; cron calls this
#
# `run` tries Claude first and falls back to Codex when Claude fails, times out, or
# leaves an incomplete draft. An existing draft for the date is kept.
set -uo pipefail

# Defaults. Edit here, or set the variable for a single run.
CRON_SCHEDULE=${WEEKLY_CRON_SCHEDULE:-"0 12 * * 4"}   # Thursday 12:00
CRON_ZONE=${WEEKLY_CRON_ZONE:-Asia/Shanghai}
CLAUDE_MODEL=${WEEKLY_CLAUDE_MODEL:-claude-opus-5-6}
CODEX_MODEL=${WEEKLY_CODEX_MODEL:-gpt-6.3-astra}
RUN_TIMEOUT=${WEEKLY_RUN_TIMEOUT:-30m}                # per model; a run normally takes under 10m
REPORT_DIR=${WEEKLY_REPORT_DIR:-$HOME/projects/weekly_report}
STATE_DIR=${WEEKLY_STATE_DIR:-$HOME/.local/state/weekly-report}

# cron starts with a minimal environment.
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH:-}"
if [ -z "${CODEX_HOME:-}" ] && [ -d "$HOME/projects/.codex" ]; then
  export CODEX_HOME="$HOME/projects/.codex"
fi

SELF=$(readlink -f "${BASH_SOURCE[0]}")
SKILL_DIR=$(dirname "$(dirname "$SELF")")
SCAN="$SKILL_DIR/scripts/scan_sessions.py"
DRAFT_DIR="$REPORT_DIR/draft"
LOG="$STATE_DIR/run.log"
BEGIN_MARK="# >>> weekly-report draft >>>"
END_MARK="# <<< weekly-report draft <<<"

log() { echo "$(TZ=$CRON_ZONE date '+%F %T') $*" | tee -a "$LOG"; }

cron_without_entry() {
  crontab -l 2>/dev/null | sed "/^$BEGIN_MARK\$/,/^$END_MARK\$/d"
}

install_entry() {
  command -v crontab >/dev/null || { echo "crontab is not installed" >&2; return 1; }
  # CRON_TZ applies to every line after it, so this block stays at the end.
  { cron_without_entry
    echo "$BEGIN_MARK"
    echo "# Keep other entries above this block: CRON_TZ affects all lines below it."
    echo "CRON_TZ=$CRON_ZONE"
    echo "$CRON_SCHEDULE /usr/bin/env bash '$SELF' run >/dev/null 2>&1"
    echo "$END_MARK"
  } | crontab - || return 1
  status
}

uninstall_entry() {
  cron_without_entry | crontab - && echo "removed"
}

status() {
  echo "== cron entry"
  crontab -l 2>/dev/null | sed -n "/^$BEGIN_MARK\$/,/^$END_MARK\$/p" | grep . || echo "not installed"
  pgrep -x crond >/dev/null || pgrep -x cron >/dev/null || echo "WARNING: no cron daemon is running"
  echo "== models: $CLAUDE_MODEL, then $CODEX_MODEL"
  echo "== last log lines ($LOG)"
  tail -n 8 "$LOG" 2>/dev/null || echo "never ran"
  echo "== drafts"
  ls -1 "$DRAFT_DIR"/draft-*.md 2>/dev/null || echo "none"
}

# A usable draft has both languages with their summaries.
valid_draft() {
  [ -s "$1" ] && grep -q '^# Weekly Report' "$1" && grep -q '^## Summary' "$1" &&
    grep -q '^# 周报' "$1" && grep -q '^## 摘要' "$1"
}

# Reads are open. Writes are limited to the staging directory, and Bash to the scanner,
# Claude Code's built-in read-only commands, and Git history. Anything else is denied
# without a prompt. Repositories are named one by one because "git -C *" would also
# match options such as -c, which can run arbitrary commands.
run_claude() {
  local repo sub rules=()
  while IFS= read -r repo; do
    for sub in log show diff; do rules+=("Bash(git -C $repo $sub *)"); done
  done < <(find "$HOME/projects" -maxdepth 5 -name .git -prune -printf '%h\n' 2>/dev/null | grep -v '[ *()]')
  ( cd "$HOME/projects" && timeout -k 30 "$RUN_TIMEOUT" claude -p --model "$CLAUDE_MODEL" \
      --permission-mode dontAsk --no-session-persistence \
      --add-dir "$STAGE_DIR" "$SKILL_DIR" \
      --allowedTools Read Grep Glob "Edit(/$STAGE_DIR/**)" \
        "Bash(python3 $SCAN *)" "${rules[@]}" \
      <<<"$PROMPT" )
}

# The sandbox allows reads everywhere and writes only below the staging directory and /tmp.
run_codex() {
  timeout -k 30 "$RUN_TIMEOUT" codex exec -m "$CODEX_MODEL" -s workspace-write \
    -c 'approval_policy="never"' --skip-git-repo-check --ephemeral \
    -C "$STAGE_DIR" "$PROMPT" </dev/null
}

run() {
  mkdir -p "$DRAFT_DIR" "$STATE_DIR"
  exec 9>"$STATE_DIR/lock"
  flock -n 9 || { log "skip: another run is active"; return 0; }

  local day until draft stage name out rc
  day=$(TZ=$CRON_ZONE date +%Y%m%d)
  until=$(TZ=$CRON_ZONE date +%Y-%m-%dT%H:%M)
  draft="$DRAFT_DIR/draft-$day-$(whoami).md"
  if [ -s "$draft" ]; then log "skip: $draft exists"; return 0; fi

  STAGE_DIR=$(mktemp -d "$STATE_DIR/stage.XXXXXX")
  trap 'rm -rf "$STAGE_DIR"' EXIT
  stage="$STAGE_DIR/draft.md"
  PROMPT="Run the weekly-report skill in scheduled mode for this occurrence.
Read $SKILL_DIR/SKILL.md first and follow its Scheduled mode.
Occurrence: $until $CRON_ZONE. Report date: $day. Username: $(whoami).
Reports directory: $REPORT_DIR
Session scanner: python3 $SCAN
Write the complete bilingual draft to $stage and nowhere else. The launcher moves it to $draft.
Address repositories as git -C /absolute/path log|show|diff.
Nobody is available to answer questions. If a command is denied, use the permitted tools and continue."

  for name in claude codex; do
    rm -f "$stage"
    out="$STATE_DIR/$day-$name.log"
    log "start $name"
    "run_$name" >"$out" 2>&1
    rc=$?
    if valid_draft "$stage"; then
      [ $rc -eq 0 ] || log "$name exited $rc after writing a complete draft"
      mv "$stage" "$draft"
      log "ok $name -> $draft"
      return 0
    fi
    log "FAILED $name (exit $rc, no complete draft), output in $out"
  done
  log "FAILED no draft for $day"
  return 1
}

case "${1:-}" in
  run) run ;;
  install) install_entry ;;
  uninstall) uninstall_entry ;;
  status) status ;;
  *) sed -n '2,10p' "$SELF" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
