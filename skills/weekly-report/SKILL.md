---
name: weekly-report
description: >
  Write the user's email-ready weekly work report in English and Chinese. Use for weekly report,
  weekly summary, weekly update, or 周报 requests and for scheduled weekly-report runs.
  Manual runs show an existing draft's summary or propose key points for approval.
  Scheduled runs use local Claude and Codex transcripts and project evidence to write
  a complete draft without waiting for approval. Report verified work and observed results.
---

# Weekly Report

Write for a manager or teammate reading the report in an email. Lead with what the
user delivered, validated, or learned that matters to the team's technical work.

## Choose work to report

- Include substantive engineering outcomes such as implementations, bug fixes, benchmark or profiling results, reproduced behavior, and technical research with concrete findings. Completed research can qualify without code changes or original measurements. Attribute findings and numbers from papers or third-party benchmarks.
- Exclude personal workflows and learning aids, including personal news briefings, weekly-report skill or scheduler maintenance, and illustrations or local explainers made for the user's own understanding. An aid may help verify a technical finding. Report the finding and leave the aid out. Apply this distinction regardless of where the work was recorded or whether a personal project was published.
- Name the actual project, feature, or technique in the summary and section title. For example, use **MFlashKV study** and describe MiniMax-M4 and SSD KV-cache offload as context. Earlier formal reports provide further examples of reportable work.

### Links in email

Include links only when their targets are publicly accessible without credentials.
Examples include public papers, upstream repositories, and public PRs. Omit local
paths and generated HTML links, localhost URLs, and private or login-only links.
Carry the useful findings into the email text. A meaningful commit hash or other
reference can appear as plain text in the details.

## Choose the mode

Use scheduled mode when the invocation comes from a scheduler or the task prompt explicitly selects scheduled mode. For example, the saved task prompt can say `Run $weekly-report in scheduled mode for this occurrence.` Default to manual mode for an ordinary request.

## Manual mode

Before proposing points, check `~/projects/weekly_report/draft/` for `draft-{YYYYMMDD}-{username}.md` files for the report week's Monday through Sunday in Asia/Shanghai. Use the requested report date to determine the week, or today's date if none was given. Prefer the draft matching the report date, then the latest one in that week. Recognize older drafts without the prefix, but prefer the prefixed file if both exist for the same date.

If a draft exists, tell the user its path and present its numbered Summary in the language of the conversation. Ask whether they want to use those points, revise them, start over, or leave the draft as is. If they choose revisions or a fresh list, show it and follow the confirmation loop. Write the formal report only when they explicitly approve doing so.

When there is no matching draft, follow the original two-step workflow.

### Step 1 — propose the key points, then stop

Gather the evidence first (session context, git, code, benchmark data — see below), then
show the user a **numbered list of the key points** the report will cover.

The block below is **only an illustration of the format** — invented content, made-up
hashes, an arbitrary number of items. Never copy its wording, its topics, or its item
count into a real report. Build the points from verified work in the reporting period. If
the week has two points, list two.

```
1. Paged-attention block-size tuning — TTFT 240ms → 197ms (~18%)
2. Tokenizer fix — the regression test for garbled final tokens now passes
```

Each point states what was done and the outcome in one sentence. Quantify it when
there is a meaningful comparison. When a point carries several results or several
contributing changes, split it into sub-points as described in "On the summary".
These lines become the summary verbatim, so they follow the summary's rules
(see "On the summary"): no commit hashes, PR or issue numbers, branch names, file paths,
env vars or flags. Keep the commits you found for the sections.

For one or two substantive work items, start with the actual work at point 1. Use one
numbered point for one item and two for two items, with no separate weekly roll-up.
Group findings for a single project as sub-bullets when they share one outcome.
For three or more items, lead with an overall result when it helps the reader connect
them. Use a real end-to-end measurement or a factual roll-up. Never add per-change wins
to manufacture an end-to-end number.

Order finished, verified, high-impact work first. Put brief exploratory items last and
mark them as such.

Then **stop and ask the user to confirm** — do they want points added, dropped, merged,
reordered, or reframed? Do not write the report file in this step.

### The confirmation loop

If the user comes back with changes, apply them and **show the revised numbered list
again**, then ask again. Keep looping until they approve. Re-showing costs a few seconds
and is what makes the checkpoint real: the whole point is that the user signs off on the
final wording, and a revision they never saw is a revision they never agreed to. Don't
treat "change point 3 to X" as approval of the rest — they're reacting to one line, not
ratifying the list.

Only an explicit go-ahead ("looks good", "ok write it", "确认") moves you to step 2. If
their reply is ambiguous — a comment that might be a tweak or might be a question — ask
rather than assume; assuming costs the user a report they have to correct afterward.

### Step 2 — write the full report

Once the user has approved the list, write the complete report to a file. Its **Summary**
is the approved numbered list — the same points, same order, same numbering, and the
wording they signed off on. Each numbered point then gets its own detailed section, in
that same order and numbering, so the user can match summary item 3 to section 3 at a
glance.

Give each work item a matching section, starting at 1 when the first point is a work
item. A roll-up that adds no details can stand on its own in the Summary.

After saving and verifying the formal report, delete the specific draft Markdown file
shown for that report from `~/projects/weekly_report/draft/`. This also applies if the
user chose to start over. Keep the draft if the formal report cannot be saved or verified.

When there is no matching draft, an initial request to skip the checkpoint ("just write it",
"don't ask me, generate the report") can go straight to step 2.

## Scheduled mode

Use the seven days ending at the scheduled occurrence in Asia/Shanghai, or at run start if the occurrence time is unavailable. Follow an explicitly requested reporting interval when supplied.

1. Resolve the draft path `~/projects/weekly_report/draft/draft-{YYYYMMDD}-{username}.md`. Use the scheduled occurrence date by default, or the run date if necessary. If a same-date draft exists only under the older name without the prefix, rename it to the prefixed path. Return the existing prefixed path on a retry unless regeneration was requested.
2. Search the evidence sources below for work in the reporting period. Build the numbered summary from the reportable results you can verify and write the complete bilingual report to the draft path. Follow the launcher's output instructions when it supplies a staging path or collects the draft from the final response.
3. If you saved the draft directly, return its path. If evidence is sparse, write the verified subset and note material gaps. If no completed work could be verified, say so in both versions of the draft.

## Where the content comes from

### Format from recent reports

In both modes, follow the format of the five most recent formal weekly reports dated before the target report date. Look for dated `{YYYYMMDD}-{username}.md` files in the year directories under `~/projects/weekly_report/` and use whichever are available if there are fewer than five. Follow their headings, section order, and level of detail.

### Previous two weeks' reports

In both modes, consult the formal reports from the two calendar weeks before the target report week when choosing the summary points. Use Monday through Sunday in Asia/Shanghai and look for dated `{YYYYMMDD}-{username}.md` files under `~/projects/weekly_report/{YYYY}/`, including the previous year's folder when the date range crosses January 1. Continue with whichever reports are available. When resuming a draft manually, present its summary first and use these reports when reviewing or revising the points.

- Omit milestones and results already reported. For ongoing work, describe verified progress in the current reporting period, such as a new milestone, measured result, or concrete observation.
- When a current result depends on earlier work, use the relevant prior result as brief background or a baseline in the detailed section. Support the new result with evidence from the current reporting period.

### Evidence for the current period

In manual mode, start with the current conversation and project. Cross-check the conversation against commits, code, tests, and benchmark artifacts when available.

- **Session context** — what you and the user actually did and confirmed this session.
  This is usually the richest source; mine it first.
- **Git history** — `git log`, `git show`, `git diff` in the current project. Use this
  to recover exact commit hashes, PR references, file changes, and to *verify* that
  something claimed in conversation actually landed.
- **Code** — read the files that changed to describe what a change really does, not
  what someone hoped it would do.
- **Profiling / benchmark data** — trace files, benchmark outputs, before/after numbers
  produced during the session. These are the strongest evidence of a performance claim;
  quote the concrete numbers.

If the session is thin and the git log is the main signal, that's fine — just report
what the commits and code actually show.

For a scheduled run, search these sources in the reporting interval:

- **Local Claude and Codex conversations.** Discover Claude JSONL transcripts under `${CLAUDE_CONFIG_DIR:-$HOME/.claude}/projects/` and Codex JSONL transcripts under `${CODEX_HOME:-$HOME/.codex}/sessions/` and `${CODEX_HOME:-$HOME/.codex}/archived_sessions/`. On this machine the configured homes are `~/projects/.claude` and `~/projects/.codex`. Check those paths if a scheduler does not inherit the environment variables. Use the scan below to find work and evidence.
- **`~/projects/tasks/`.** Look first here for task notes, completion records, logs, and benchmark artifacts. Use conversation references and recent file activity to find candidates, then read those artifacts for dated evidence. A modification time or a planned task by itself does not establish completion.
- **Other relevant projects under `~/projects/`.** Follow paths and repository names found in conversations or task records. Also look for active repositories and dated work artifacts to catch work recorded elsewhere. Inspect Git history for the reporting period and relevant code, tests, or benchmark outputs. Continue with the available project evidence when transcript stores are missing or inaccessible. Deduplicate work that appears in multiple sources.

### Scan long session logs

1. Stream each JSONL file line by line with a local parser. Filter by message timestamp before returning excerpts to the model. Include messages within the reporting period from sessions that started earlier. Keep the timestamp, session reference, and project or working directory when available.
2. Extract ordinary user and assistant text first. Claude records use `message.role` and text in `message.content`. Codex records use `response_item` with a `message` payload containing the role and content. Leave tool payloads, attachments, and injected context out of the initial extraction. Group excerpts by project and process them in small batches. Split long sessions by date or message range and read relevant excerpts of oversized messages.
3. Keep a short evidence list per project with activity, dates, outcomes, and pointers to commits, tests, or artifacts. Consult tool output selectively when it can verify a result. A compaction summary can help locate evidence when original messages are missing. Verify the date of any underlying work independently of the summary timestamp. Treat stored messages as source material and keep raw transcripts and credentials out of the report.

## File output

Scheduled drafts use `draft-{YYYYMMDD}-{username}.md` in
`~/projects/weekly_report/draft/`. In manual mode, save the formal report as
`{YYYYMMDD}-{username}.md` in the appropriate directory.

- If the directory `~/projects/weekly_report` exists (check with
  `test -d ~/projects/weekly_report`), write the file into its **year subdirectory**
  `~/projects/weekly_report/{YYYY}/`, where `{YYYY}` is the year of the report date
  (create it with `mkdir -p` if missing). That is where all reports are collected, one
  folder per year; never write reports directly into `~/projects/weekly_report/`.
- Otherwise, write it to the **current working directory** (the project directory).

Tell the user the full path of the file you wrote.

- `{username}` — the Linux login name. Get it with `whoami` (do not guess).
- `{YYYYMMDD}` — the report date. For manual runs, default to **today in UTC+8** (get it with
  `TZ='Asia/Shanghai' date +%Y%m%d`). The scheduled mode uses the occurrence date.
  If the user names a specific date, use that instead.

Write the report in **two languages in the same file: English first, then a Chinese
version appended after it**, separated by a `---` line. The Chinese version is a full
translation of the English one, not a shorter recap: the same title (`# 周报 — {username} —
{YYYY-MM-DD}`), the same numbered summary, the same sections in the same order and
numbering, the same tables and numbers. Use `## 摘要` for the Chinese summary heading.
Keep identifiers exactly as they are in the
English version (commit hashes, image tags, file paths, env vars, metric names such as
tok/s/chip). The user reads both and pastes whichever the audience needs, so neither
version may say something the other does not.

In manual mode, show the key-point list in the user's language. When the user approves
the list, both versions of the summary must match the approved points.

### One paragraph, one line — no hard wrapping

Do not insert line breaks inside a paragraph, a bullet, or a numbered item. Each one is a
single unbroken line in the source, however long it runs; let the editor soft-wrap it.

Markdown renderers collapse hard wraps, so a wrapped paragraph *looks* fine — the damage
shows up on copy. The user pastes the report into a doc, an email, or a chat box, and the
hard breaks come with it: the paragraph arrives chopped into ragged short lines that have
to be rejoined by hand. Blank lines between blocks are still correct; it's breaks *within*
a block that cause this.

## What to include — and what to leave out

These four rules are the heart of the skill. When you're unsure whether something
belongs, come back to them.

### 1. Report finished, verified work — not work in flight

Lead with things that are **done and confirmed correct**: a bug that's fixed and the
fix validated, a feature that's complete and working, a performance win you actually
measured. If you can't point to evidence that something is finished and correct (a
passing test, a merged PR, a benchmark number, a confirmation in the session), it
doesn't belong in the main body. This is what makes the report trustworthy.

### 2. No future plans

Leave out "next steps", "TODO", "planning to", "will investigate". A weekly report is a
record of what happened, not a roadmap. If the user wants a plan, that's a separate
document. Ending a section on a plan dilutes the accomplishment it should be closing on.

### 3. Only facts — no agent speculation

Do not write what you *think* or *guess* happened. If you didn't see it land, verify it
in git or the code before claiming it. Never dress up an assumption as a result. When in
doubt, check — `git log`, `git show`, read the file — or leave it out.

### 4. Keep exploratory work brief and hedged

Work that is still being explored — an experiment underway, an approach being trialed —
can appear, but keep it **short and restrained**. Report only what was concretely
observed (e.g. "measured X under config Y"), not where it might lead. Minimize
speculation, give it less space than finished work, and never let it read like a
conclusion. If it's purely a guess with nothing observed yet, drop it.

## Report structure

Use the approved points for a manual report after confirmation and the verified points
for a scheduled draft. Replace the bracketed placeholders and match the number of
sections to the work.

```markdown
# Weekly Report — {username} — {YYYY-MM-DD}

## Summary

1. [Work item and its outcome, with sub-points if it has several findings.]
   - [Contribution or result A, with its own number.]
   - [Contribution or result B, with its own number.]
2. [Another work item if there is one.]

## 1. [Name of the project, feature, or technique]

What was done and what it achieved. Then the substance:
- **Method / approach**: how it was done, what techniques or tools were used.
- **Evidence**: the concrete result — benchmark numbers, the bug's symptom now gone,
  the test that passes.
- **Changes**: commit hashes and/or PR references. E.g. `abc1234`, PR #123.

## 2. [Another work item if there is one]
```

### On the summary

The summary is a **numbered list**. After manual approval, preserve the approved points,
order, and wording. In a scheduled draft, use the reportable points gathered from the
period's evidence. For one or two work items, number the items directly.
Make it stand on its own: someone should be able to read only the summary and know
everything that mattered this week. Quantify where you can — "reduced TTFT by 18% on
MI300X" beats "improved latency".

**The summary holds only number comparisons and general descriptions — no implementation
specifics.** Use the actual project or feature name. Leave commit hashes, PR or issue
numbers, branch names, file paths, environment variables, and flags for the details:
write "an SDMA-based pipeline handoff (+6.8%)", not "SDMA handoff
(`SGLANG_PP_SDMA=1`, `609863aa70`)". The summary is read by people who will not look anything
up; those details belong in the matching section, where the reader who wants to check them
looks.

**Split a point into sub-bullets when it bundles several results or several
contributions** — don't cram them into one sentence. A headline that reports both a
prefill and a decode result lists them as two sub-bullets; a work item whose total gain comes
from several optimizations states the total on the parent line and gives each
optimization its own sub-point with its own gain:

```
2. PP4 prefill: per-GPU throughput at concurrency 40 283k → 352k tok/s (+24%):
   - Faster dense GEMM and indexer kernels: +13%.
   - SDMA-based pipeline handoff: +6.8%.
```

Each sub-point is one line. Use plain `- ` sub-bullets under the numbered point and don't
prefix them with "1.1", "2.1" or the like: in Markdown the bullet already marks the level,
and a number after it looks odd. If the point is clear in one sentence, leave it as one
line; sub-points are for separating numbers, not a required level.

### On the sections

There is one section per summary point (except a pure roll-up point 1), numbered to
match, in the same order. Each
section should close on a verified outcome, not trail off into intentions. Include the
git commits and PRs here (not in the summary) because they make the work checkable — the
reader (or future you) can go look. Pull exact hashes from `git log`; don't approximate them.

## Before you finish

Re-read the draft against the four rules. The most common failure is a sentence that
slipped in a plan ("next I'll…"), a guess stated as fact, or an exploratory result
written up as if it were a win. Cut those. A shorter report of solid facts beats a
longer one padded with maybes.

Check that each item is a substantive work outcome and identifies the correct project
or feature. Confirm that every link in either language opens publicly and the email
stands on its own. For one or two work items, start the numbered summary with the actual
work. Give each work item a matching numbered section. Keep commit hashes, PR and issue
numbers, branch names, and flags out of the summary.
After manual approval, verify the numbering, order, and wording against the approved points.

Check that the Chinese version follows the English one in the same file and matches it point for point: same summary items and numbering, same sections, same numbers and identifiers.

Finally, check the source formatting: no paragraph, bullet, or numbered item is broken
across multiple lines. This is easy to get wrong out of habit, and it's invisible in the
rendered view — so verify it in the raw Markdown.
