---
name: conductor-system
description: >
  Query and reserve machines in AMD Conductor using the `conductor` CLI. Use this
  skill whenever the user wants to check Conductor reservations, find free/available
  time on a machine, book or reserve a Conductor system, extend an existing
  reservation, or inspect current and future booking status — even if they don't say
  the word "Conductor" but clearly mean an AMD lab machine (e.g. "smc300x-...",
  "MI300X box", "GPU 机器还有空吗", "帮我约一下那台机器"). Also handles first-time setup
  (CLI install + auth) when the machine isn't ready yet.
---

# Conductor System

Query and reserve AMD lab machines through the `conductor` CLI. A typical run is:
verify setup → identify the machine → query reservations → compute free time →
create reservations in policy-safe chunks → verify. Communicate what you find and
what you plan to do at each step; reservations are shared state, so never create one
without checking for overlaps and confirming intent first.

In the command templates below, `<...>` marks a value you must substitute before
running — an entity ID, a timestamp, a title. Never send a command with a literal
placeholder still in it; Conductor will try to parse `<now-utc>` as a real date and
fail with a database error.

After Step 0, run every command as `DISABLE_CLI_VERSION_CHECK=1 conductor -o json ...`.
With `-o json`, read-only commands (`list`, `my`, `whoami`) print a single JSON
record on stdout (errors are `{"ok": false, "code": ..., "message": ...}`). Write
commands (`reservation create` / `edit` / `delete`) also print human progress text
(`Creating reservations...`, `Reservation ID: ...`) on **stdout** before the JSON, so
parse only the **last line** of their stdout (e.g. `| tail -n 1`), never the whole
stream. Success records: create → `{"ok": true, "created_ids": [...]}`, edit →
`{"ok": true, "reservation_id": ...}`, delete → `{"ok": true, "deleted_ids": [...]}`.
`DISABLE_CLI_VERSION_CHECK=1` skips the CLI's per-call version check (a network
round-trip plus a large "Version is stale" panel); the version is checked once, in
Step 0, instead. The commands below target amd-conductor-cli 5.x (verified on
5.1.1, 2026-12-18; 4.x used the same syntax). 3.x used a different `list` syntax
that no longer parses.

## Configuration

Reservation policy and defaults live in `conductor-machines.yml` in this skill's
directory, not in the instructions, because limits and defaults differ per machine
and pool and the user edits them over time. Read it before any query or create:

```text
<skill-dir>/conductor-machines.yml
```

Use it for: machine names → entity IDs, `max_reservation_hours`,
`fallback_chunk_hours`, `furthest_future_booking` notes, the reservation `--user`
email, and reservation defaults (title, project, milestone, team, description,
timezone).
Never hard-code duration or future-booking limits in this skill — they belong in the
YAML. If a requested machine isn't listed, query Conductor for it, ask the user
whether to add it, and use conservative chunks only after confirming policy.

## Step 0: Verify Setup

Confirm the CLI works and you're authenticated before doing anything else. This is
the one command that runs **without** `DISABLE_CLI_VERSION_CHECK=1` and **without**
`-o json`, so the CLI checks once whether it is up to date (`-o json` also skips the
check):

```bash
conductor whoami
```

If it prints `email`, `short_id`, and `teams`, you're good — go to Step 1. This is
the common case; setup is one-time per machine.

If a "Version is stale" panel appears (printed on stdout with the `whoami` output,
so don't truncate the output with `head` here), tell the user the installed and latest versions and offer the upgrade
command from `references/setup.md`. Don't upgrade without asking — a major version
can change the CLI syntax this skill relies on. Then carry on with the current
version unless the user wants to upgrade first.

If it fails (command not found, a keyring/D-Bus traceback, a `401`, or a DNS error),
read `references/setup.md` and apply the matching fix, then re-run `whoami`.

## Step 1: Identify the Machine

Prefer the `entity_id` already recorded in the YAML. Only query when the machine is
missing or you need to confirm it:

```bash
DISABLE_CLI_VERSION_CHECK=1 conductor -o json list system --system <system-name>
```

To list every machine in a pool (e.g. "这个 pool 里有哪些机器"):

```bash
DISABLE_CLI_VERSION_CHECK=1 conductor -o json list system --pool <pool-name> --all
```

Results are under `systems`; each item's top-level `id` is the reservation
`--entity`, and the machine name is `system_datas.name`. `--system` and `--pool`
accept a name or an ID and may be repeated.

## Step 2: Query Reservations

Fetch the entity's reservations that haven't ended yet. Compute the current UTC time
into a variable and let the shell substitute it — `--end-after` needs a real
ISO-8601 timestamp, not a placeholder:

```bash
NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DISABLE_CLI_VERSION_CHECK=1 conductor -o json list reservation --entity <entity-id> --end-after "$NOW" --all
```

Results are under `reservations`. Always pass `--all`: a single page holds at most
`page_size` (50) records, and a truncated list would make busy time look free.
There is no sort flag; the parser in Step 3 sorts by start itself.

Filtering notes:

- `--system <name>` works in place of `--entity` when you only have the name.
- `--submitter <email-or-short_id>` matches the reservation **creator** only. To ask
  "is this reservation mine?", look at its `users` array (the parser's `--me` does
  this), since a colleague may have created it with you on it.
- To list the user's own reservations across all machines, use
  `DISABLE_CLI_VERSION_CHECK=1 conductor -o json my reservations --include-future --all`.

## Step 3: Compute Free Time

Don't do the timezone conversion and interval math by hand — it's easy to get DST,
midnight-crossing, and gap-merging wrong, and every run would redo it. Pipe the
query straight through the bundled scripts, which are deterministic. Script paths
below are relative to this skill's directory, so `cd` there first or use absolute
paths:

```bash
NOW=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DISABLE_CLI_VERSION_CHECK=1 conductor -o json list reservation --entity <entity-id> --end-after "$NOW" --all \
| python3 scripts/parse_reservations.py --now "$NOW" \
    --tz '<timezone-from-yaml>' --skip-gap-minutes <skip-gaps-from-yaml> \
    --me "$AMD_EMAIL" \
| python3 scripts/render_report.py --machine '<system-name>'
```

- `parse_reservations.py` reads the CLI JSON on stdin and emits structured JSON:
  merged busy intervals, computed free gaps, and a `warnings` array. Always pass
  `--me "$AMD_EMAIL"` — that env var is already set in the user's shell rc, so the
  identity is read at run time and never stored in the repo. It checks each
  reservation's `users` array (distinct from the creator) and flags the ones the
  user is on, which the report shows as a "我" column. This answers "which of these
  are mine?" and matters because someone else may create a reservation that includes
  you. If the API schema drifts (missing `reservations`/`users`, unparseable
  dates, `has_more` still true), the parser warns on stderr and in the JSON rather than silently reporting wrong data —
  surface those warnings to the user.
- `render_report.py` turns that JSON into the report format below. Use it directly
  when the user just wants to see availability.
- When you need the intervals for planning (e.g. to split into chunks), read the
  parser's JSON yourself instead of piping to the renderer.

Then plan the reservation. **Always book the largest policy-legal window first —
never start from a fallback chunk size.** For each contiguous free interval you were
asked to book, compute the end as the *earliest* of these ceilings:

- `start + max_reservation_hours`
- the machine's `furthest_future_booking` horizon (measured from now, e.g. `~48h`)
- the reservation `milestone` from the YAML — `date_end` must be **≤** milestone, or
  the create is rejected before it ever reaches Conductor
- the end of the free interval itself (if the user asked for a bounded window)

Book that single largest chunk first. `fallback_chunk_hours` is **only** for retrying
*after* a real create fails (Step 4) — it is never the starting size. If one chunk
can't cover the whole requested window (e.g. `max_reservation_hours` is smaller than
the window), tile forward with additional max-size chunks. Show the user the busy/free
report plus the planned chunk(s) so they can confirm before anything is created.

## Step 4: Create Reservations

Reservations are shared and hard to undo, so guard each chunk:

1. Re-query overlaps for that exact window: `list reservation --entity <entity-id>
   --end-after <chunk-start> --start-before <chunk-end> --all`. If anything comes
   back, skip that chunk and report it.
2. Run `--dry-run`. Treat it as a syntax/eligibility check, not a guarantee. Its
   JSON echoes the resolved payload — check that `date_start` / `date_end`,
   `team_id`, and `user_ids` are what you intended before the real create (5.x also
   echoes `secure: false` and `group_restrictions: null`; leave them at defaults).
3. If dry-run passes, run the real create **at the largest-first size computed in
   Step 3**.
4. Only if the real create fails on a duration/future-booking limit, retry the same
   start with the machine's `fallback_chunk_hours` in order (largest first), stopping
   at the first that succeeds. Never begin with a fallback size.
5. Verify by querying reservations again — partial success is possible.

Both create commands share the same flags; add or remove `--dry-run`. Always prefix
`TZ=UTC` — without it the CLI rejects near-term starts on a non-UTC machine (see
Platform Limits and Gotchas). Keep `--start-date` / `--end-date` with an explicit
offset (e.g. `+08:00`) so `TZ=UTC` doesn't change their meaning:

```bash
TZ=UTC DISABLE_CLI_VERSION_CHECK=1 conductor -o json reservation --dry-run create \
  --title '<title>' --project '<project>' --milestone '<milestone>' \
  --allocation-team '<team>' --entity '<entity-id>' --user "$AMD_EMAIL" \
  --start-date '<start-local-iso8601>' --end-date '<end-local-iso8601>' \
  --description '<description>'
```

To put more than one person on the reservation, repeat `--user` — the flag's help
says singular, but it accepts multiple occurrences and adds each user. Accept an
email, ntid, or short_id. Always include the requester (`$AMD_EMAIL`) plus whoever
they name:

```bash
  ... --user "$AMD_EMAIL" --user '<colleague-email-or-short_id>' ...
```

Everyone listed shows up in the reservation's `users` array, so `--me "$AMD_EMAIL"`
in Step 3 will correctly flag it as yours even when a colleague created it.

If a batch creates multiple chunks, stop at the first failed create and report which
chunks succeeded (`stop_on_first_create_failure` behavior).

## Editing and Deleting Reservations

`reservation` has exactly three subcommands: `create`, `edit`, `delete` (there is no
`extend`; extend by editing `--end-date`). `edit` is a write, so prefix `TZ=UTC`, and
`--dry-run` goes before the subcommand just like create:

```bash
TZ=UTC DISABLE_CLI_VERSION_CHECK=1 conductor -o json reservation --dry-run edit \
  --res '<reservation-id>' --end-date '<new-end-local-iso8601>'
```

`edit` also takes `--title`, `--project`, `--milestone`, `--description`,
`--add-user` / `--remove-user`, `--add-team` / `--remove-team`, `--start-date`. When
extending, re-check overlaps for the added window first, same as Step 4.

```bash
DISABLE_CLI_VERSION_CHECK=1 conductor -o json reservation delete '<reservation-id>' [...]
```

Delete is permanent and frees the slot for anyone — only delete when the user asks,
name the exact reservation(s) first, and verify afterwards.

## Platform Limits and Gotchas

- **Real create is the source of truth.** `--dry-run` can pass while the create
  fails with `Reservation exceeds furthest future reservation limit.` or
  `Reservation exceeds reservation duration limit.` (sometimes both). This is why
  dry-run alone is never enough.
- On a duration/future-booking failure, retry the chunk with the machine's
  `fallback_chunk_hours` (in order), then stop and report if all fail. Don't invent
  smaller sizes beyond the configured list.
- **`date_end` must be ≤ the `milestone`.** This is validated client-side (a pydantic
  `milestone should be greater than or equal to date_end` error) *before* the request
  is sent, so it isn't a future-booking failure and `fallback_chunk_hours` won't help
  — it just makes the chunk end earlier. Always cap `date_end` at the milestone when
  computing the largest-first window (Step 3). If the user needs time past the
  milestone, ask them to bump the `milestone` in the YAML.
- **Run every reservation write (`create`, `edit` e.g. to extend) as `TZ=UTC conductor ...`.**
  The CLI's client-side validator (`ats_models` `CreateReservation` /
  `UpdateReservation`) computes `date_start - pytz.utc.localize(datetime.now())`: it
  takes the machine's *local* wall clock and labels it UTC. On a UTC+8 box "now" is
  therefore 8h in the future, so any start earlier than ~now+2h is rejected with
  `date_start (...) is more than 6 hours in the past.` — even though the start is in
  the future. Both `--dry-run` and the real create fail, before anything is sent.
  In `-o json` mode this is misreported as `"code": "connection_error"` — it is not
  a network problem. `TZ=UTC` makes `datetime.now()` real UTC; start/end are
  unaffected as long as they carry an explicit offset. Observed on
  amd-conductor-cli 3.2.0, 4.3.0 (amd_ats_models 8.3.6), and still present in
  5.1.1 (amd_ats_models 9.13.10, re-tested 2026-12-18 by running with
  `TZ=Asia/Shanghai`); re-check before dropping the prefix after an upgrade. Note the
  bug can't show up on a host whose own clock is UTC — to test it, run with an
  explicit `TZ=Asia/Shanghai` and a start ~40 min ahead. Read-only `list` queries are
  not affected.
- **Branch on the exit code, then read the JSON `code` / `message`.** Exit codes are
  a stable CLI contract; error text is not. In `-o json` mode a failure prints
  `{"ok": false, "code": ..., "message": ..., "exit_code": N}` on stdout:

  | Exit | Meaning | What to do |
  |---|---|---|
  | 0 | success | continue (but see the empty-result caveat below) |
  | 1 | user error: bad argument, unknown team/user, server-side validation (`validation_error`) | fix the command from `message`; don't retry blindly |
  | 2 | auth (`401`/`403`) | `references/setup.md` case C |
  | 3 | not found | re-check the entity / reservation ID |
  | 4 | conflict | the window is taken; re-query reservations and re-plan |
  | 5 | backend unavailable / network | usually VPN/DNS (`references/setup.md` case D) — **but** client-side pydantic validation errors are also reported as `connection_error` / exit 5: `more than 6 hours in the past` is the `TZ=UTC` bug above, `milestone should be greater than or equal to date_end` is the milestone cap. Neither is a network problem |
  | 6 | timeout | retry once; if it persists, report |
  | 7 | precondition failed | report `message` to the user |
  | 10 | unexpected | report `message` to the user |

  Duration / future-booking limit rejections on a real create are what trigger the
  `fallback_chunk_hours` retry; identify them by their `message` text.
- **An empty reservation list does not prove the machine exists.** `list reservation`
  with a well-formed but wrong entity ID, or a misspelled `--system` name, returns
  `{"reservations": [], ...}` with exit 0 — indistinguishable from "fully free". A
  malformed (non-UUID) `--entity` is worse: the filter is silently dropped and you get
  everyone's reservations. Only trust a reservation query whose entity was confirmed
  via the YAML or `list system` (Step 1); if results come back, their
  `target_info.id` should equal the entity you asked for.
- Always verify after create — never assume success.

## Response Format

Keep reports concise. Times in the config timezone (Beijing by default):

```markdown
当前北京时间：YYYY-MM-DD HH:MM

当前占用：
- HH:MM -> HH:MM | title | creator | 我：是/否

空闲时间：
- YYYY-MM-DD HH:MM -> YYYY-MM-DD HH:MM

已预约：
- YYYY-MM-DD HH:MM -> YYYY-MM-DD HH:MM | Reservation ID: ...

未能预约：
- YYYY-MM-DD HH:MM -> YYYY-MM-DD HH:MM | reason
```
