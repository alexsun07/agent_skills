#!/usr/bin/env python3
"""Read local Claude Code and Codex transcripts compactly, including live sessions.

  scan_sessions.py list   [--since T] [--until T]
  scan_sessions.py digest SESSION [--since T] [--until T] [--budget CHARS]
  scan_sessions.py show   SESSION LINE [LINE ...] [--max-chars N]

`list` prints one line per session with activity in the window. `digest` prints, for
each user request in the window, the request, the last answer given before the next
request, and the longest result-bearing message when a long run ended on a short note.
`show` prints complete messages by the line numbers that `digest` reports.

Times are Asia/Shanghai unless they carry an offset. The default window is the seven
days ending now. Files are opened read-only.
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

CST = timezone(timedelta(hours=8))
HOME = Path.home()
RESULT = re.compile(
    r"\d\s*(%|x\b|×|ms|us|tok|GB|GiB|k\b)|\bpass(ed|es)?\b|\bfixed\b|\bmerged\b|PR\s*#\d|"
    r"通过|合入|修复|完成|提升|降低|实测", re.I)
INJECTED = re.compile(
    r"^\s*(<|\[Request interrupted|Another Claude session sent|Caveat: The messages below|"
    r"# AGENTS\.md|This session is being continued)")
UI_COMMANDS = {"/exit", "/quit", "/clear", "/compact", "/model", "/resume", "/config", "/effort", "/status"}
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
COMMAND = re.compile(r"<command-name>(.*?)</command-name>", re.S)
COMMAND_ARGS = re.compile(r"<command-args>(.*?)</command-args>", re.S)


def unique_dirs(paths):
    seen = []
    for p in paths:
        if p and Path(p).is_dir():
            r = Path(p).resolve()
            if r not in seen:
                seen.append(r)
    return seen


# The user's usual locations. They differ between machines, so every existing one is read.
def claude_homes():
    return unique_dirs([os.environ.get("CLAUDE_CONFIG_DIR"), HOME / ".claude", HOME / "projects/.claude"])


def codex_homes():
    return unique_dirs([os.environ.get("CODEX_HOME"), HOME / ".codex", HOME / "projects/.codex"])


def transcripts():
    """Yield (tool, path). Subagent files are skipped: their results return to the parent."""
    for home in claude_homes():
        for p in sorted((home / "projects").glob("*/*.jsonl")):
            yield "claude", p
    for home in codex_homes():
        for sub in ("sessions", "archived_sessions"):
            for p in sorted((home / sub).rglob("*.jsonl")):
                yield "codex", p


def session_id(tool, path):
    return path.stem if tool == "claude" else path.stem[-36:]


def live_claude():
    """Map session id -> status for Claude processes that are running now."""
    live = {}
    for home in claude_homes():
        for p in (home / "sessions").glob("*.json"):
            try:
                d = json.loads(p.read_text())
                os.kill(int(d["pid"]), 0)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            live[d.get("sessionId")] = d.get("status") or "running"
    return live


def parse_time(s):
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=CST)


def text_of(content):
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or []
                     if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text"))


def user_request(text, origin=None):
    """Return what the user typed, or None for injected text."""
    kind = (origin or {}).get("kind")
    if kind and kind != "human":
        return None
    text = REMINDER.sub("", text).strip()
    cmd = COMMAND.search(text)
    if cmd:
        if cmd.group(1).strip() in UI_COMMANDS:
            return None
        args = COMMAND_ARGS.search(text)
        return f"{cmd.group(1).strip()} {args.group(1).strip() if args else ''}".strip()
    return None if not text or INJECTED.match(text) else text


def records(path):
    """Yield (line number, record). A live session can end in a half-written line."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                yield n, d


def events(tool, path):
    """Yield (line, time, kind, text, key); kind is user, assistant, final, recap, pr or cwd."""
    for n, d in records(path):
        if not d.get("timestamp"):
            continue
        ts, t = parse_time(d["timestamp"]), d.get("type")
        if tool == "claude":
            key = d.get("uuid")
            if d.get("isSidechain") or d.get("isCompactSummary") or d.get("isMeta"):
                continue
            if d.get("cwd"):
                yield n, ts, "cwd", d["cwd"], None
            if t == "user":
                text = user_request(text_of(d["message"].get("content")), d.get("origin"))
                if text:
                    yield n, ts, "user", text, key
            elif t == "assistant" and not d.get("isApiErrorMessage"):
                text = text_of(d["message"].get("content")).strip()
                if text and text != "No response requested.":
                    yield n, ts, "assistant", text, key
            elif t == "attachment" and (d.get("attachment") or {}).get("type") == "queued_command":
                a = d["attachment"]
                text = user_request(text_of(a.get("prompt")), a.get("origin"))
                if text:
                    yield n, ts, "user", text, key
            elif t == "system" and d.get("subtype") == "away_summary":
                yield n, ts, "recap", d.get("content") or "", key
            elif t == "pr-link":
                yield n, ts, "pr", d.get("prUrl") or "", None
        else:
            p = d.get("payload") or {}
            if t in ("session_meta", "turn_context") and p.get("cwd"):
                yield n, ts, "cwd", p["cwd"], None
            elif t == "response_item" and p.get("type") == "message":
                text = text_of(p.get("content")).strip()
                if p.get("role") == "user":
                    text = user_request(text)
                    if text:
                        yield n, ts, "user", text, p.get("id")
                elif p.get("role") == "assistant" and text:
                    yield n, ts, "final" if p.get("phase") == "final_answer" else "assistant", text, p.get("id")


def collect(tool, path, since, until, seen=None):
    """Group the window's messages into requests and their last answer."""
    s = dict(tool=tool, path=path, id=session_id(tool, path), cwd="", turns=[], recaps={}, prs=[],
             first=None, last=None, raw=0, earlier=False)
    cur = None
    for n, ts, kind, text, key in events(tool, path):
        if kind == "cwd":
            s["cwd"] = s["cwd"] or text
            continue
        if ts < since:
            s["earlier"] = True
            if kind == "user":  # an answer in the window may belong to an older request
                cur = dict(ts=ts, line=n, ask=text, answer=None, old=True)
            continue
        if ts >= until:
            break
        if seen is not None and key:  # resumed and forked sessions copy old messages
            if key in seen:
                continue
            seen.add(key)
        if kind == "pr":
            if text and text not in s["prs"]:
                s["prs"].append(text)
            continue
        if kind == "recap":
            s["recaps"][ts.astimezone(CST).date()] = (n, text)
            continue
        s["first"], s["last"] = s["first"] or ts, ts
        s["raw"] += len(text)
        if kind == "user":
            cur = dict(ts=ts, line=n, ask=text, answer=None)
            s["turns"].append(cur)
        else:
            if cur is None:
                cur = dict(ts=ts, line=n, ask="(request not in this file)", answer=None)
            if cur not in s["turns"]:
                s["turns"].append(cur)
            cur["answer"] = (n, ts, text)
            if RESULT.search(text) and len(text) > len((cur.get("key") or (0, 0, ""))[2]):
                cur["key"] = (n, ts, text)
    # A request sent twice, or replaced before any answer, adds nothing.
    s["turns"] = [t for t, nxt in zip(s["turns"], s["turns"][1:] + [None])
                  if t["answer"] or nxt is None or not nxt["ask"].startswith(t["ask"][:40])]
    for t in s["turns"]:
        if t.get("key") and len(t["key"][2]) < max(500, 2 * len(t["answer"][2])):
            t["key"] = None
    return s


def clip(text, limit):
    text = re.sub(r"\s*\n\s*", " / ", text.strip())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def stamp(ts):
    return ts.astimezone(CST).strftime("%m-%d %H:%M")


def find(prefix):
    hits = [(t, p) for t, p in transcripts() if session_id(t, p).startswith(prefix)]
    if not hits:
        sys.exit(f"no session matches {prefix}")
    if len({session_id(t, p) for t, p in hits}) > 1:
        sys.exit("ambiguous session prefix:\n" + "\n".join(str(p) for _, p in hits))
    return max(hits, key=lambda h: h[1].stat().st_size)


def cmd_list(a):
    live, seen, rows = live_claude(), set(), []
    now = datetime.now(timezone.utc).timestamp()
    for tool, path in transcripts():
        mtime = path.stat().st_mtime
        if mtime < a.since.timestamp():
            continue
        s = collect(tool, path, a.since, a.until, seen)
        if not s["turns"] or s["id"] in a.exclude:
            continue
        # Codex has no process registry here, so a recent write is only a hint.
        s["state"] = live.get(s["id"]) or ("recent" if now - mtime < 600 else "-")
        rows.append(s)
    print(f"window {stamp(a.since)} -> {stamp(a.until)} Asia/Shanghai, {len(rows)} sessions")
    print("claude homes:", *claude_homes(), "| codex homes:", *codex_homes())
    for s in sorted(rows, key=lambda s: s["last"], reverse=True):
        print(f"\n{s['tool']} {s['id']} [{s['state']}] {stamp(s['first'])} -> {stamp(s['last'])}"
              f"{' (started before window)' if s['earlier'] else ''}")
        print(f"  cwd {s['cwd']} | {len(s['turns'])} requests | {s['raw']} chars of text")
        print(f"  first: {clip(s['turns'][0]['ask'], 110)}")
        if len(s["turns"]) > 1:
            print(f"  last:  {clip(s['turns'][-1]['ask'], 110)}")


def cmd_digest(a):
    tool, path = find(a.session)
    s = collect(tool, path, a.since, a.until)
    print(f"{tool} {s['id']} cwd={s['cwd']}\nfile {path}")
    print(f"state: {live_claude().get(s['id'], 'not registered as running')}; "
          f"{len(s['turns'])} requests, {s['raw']} chars of text in the window")
    for url in s["prs"]:
        print("PR", url)
    if s["recaps"]:
        print("\n## Last recap of each day")
        for day, (n, text) in sorted(s["recaps"].items()):
            print(f"{day:%m-%d} L{n} {clip(text, 260)}")
    def render(unit):
        out, day = [], None
        for t in s["turns"]:
            d = t["ts"].astimezone(CST).date()
            if d != day:
                out.append(f"\n## {d:%m-%d}")
                day = d
            ask = f"- {stamp(t['ts'])[6:]} L{t['line']} {'(before window) ' if t.get('old') else ''}{clip(t['ask'], 140)}"
            for mark, m in (("*>", t.get("key")), ("=>", t["answer"])):
                if m:
                    n, ts, text = m
                    ask += f"\n  {mark} {stamp(ts)} L{n} {clip(text, unit * (2 if RESULT.search(text) else 1))}"
            if not t["answer"]:
                ask += "\n  => (no answer yet)"
            out.append(ask)
        return "\n".join(out)

    budget = a.budget or min(40000, max(6000, int(s["raw"] * 0.3)))
    lo, hi = 60, 4000  # longest per-answer limit that fits the budget
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if len(render(mid)) <= budget else (lo, mid - 1)
    body = render(lo)
    print("\n=> last answer to a request   *> longest message with results from the same run")
    print(f"Answers are cut at {lo} chars ({lo * 2} when they contain results). "
          f"Read a full message with: show {s['id'][:13]} LINE")
    print(body)
    if len(body) > budget:
        print(f"\nOver budget ({len(body)} > {budget}). Narrow --since/--until to read it in parts.")


def cmd_show(a):
    tool, path = find(a.session)
    want = set(a.lines)
    for n, ts, kind, text, _ in events(tool, path):
        if n in want and kind != "cwd":
            want.discard(n)
            more = f"\n[cut, {len(text)} chars in total]" if len(text) > a.max_chars else ""
            print(f"--- L{n} {stamp(ts)} {kind}\n{text[:a.max_chars]}{more}")
    if want:
        print("no message text at line", *sorted(want))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    window = argparse.ArgumentParser(add_help=False)
    window.add_argument("--since", type=parse_time)
    window.add_argument("--until", type=parse_time)
    q = sub.add_parser("list", parents=[window])
    q.add_argument("--exclude", action="append", default=[], help="session id to leave out")
    q.set_defaults(func=cmd_list)
    q = sub.add_parser("digest", parents=[window])
    q.add_argument("session")
    q.add_argument("--budget", type=int, help="target characters (default: 30%% of the text, 6000 to 40000)")
    q.set_defaults(func=cmd_digest)
    q = sub.add_parser("show")
    q.add_argument("session")
    q.add_argument("lines", type=int, nargs="+")
    q.add_argument("--max-chars", type=int, default=4000)
    q.set_defaults(func=cmd_show)
    a = p.parse_args()
    if a.cmd != "show":
        a.until = a.until or datetime.now(CST)
        a.since = a.since or a.until - timedelta(days=7)
    a.func(a)


if __name__ == "__main__":
    main()
