---
name: status
description: PSI26 check-in. Summarize in plain language what changed in research/ since the last check, the top 3 experiments to run next, decisions waiting on the user, a rough rubric score with the biggest point gains per hour left, and organizer questions still unanswered. Use when the user types /status, asks "where are we", "what's new", "what should I do next", or "how would judges score us".
---

# /status: the user's check-in

Short, plain-language, decision-oriented. The user is not an expert. Lead with what to *do*, not with what was read.

## Gather
1. Read `research/.last_status` (an ISO timestamp; if it's missing, treat everything as new).
2. Read `AGENTS.md` §2 (phase), §3 (rubric) and §8 (open questions). Read `research/BACKLOG.md`, `research/QUEUE.md` and `research/RESULTS.md`, plus any `research/notes/*` newer than the timestamp (compare file modification times with `ls -lt`).
3. Look at the actual workspace too: what code or results exist outside `research/`? Don't score work that doesn't exist.

## Output (in this order, under ~25 lines)
1. **Since last check:** 2–4 bullets, plain words.
2. **Do next:** the top 3 BACKLOG cards that are runnable *now*, each as one line with its hours. Flag anything blocked and say on what.
3. **Needs your decision:** choices only the user can make (approach forks, what to ask organizers, team split). Give a recommendation for each.
4. **Rubric check:** a rough score per category (Engineering /20, Rigor /20, Presentation /10) based on what *exists*, then the **two biggest point gains per hour left before Sun 1 pm**. Be blunt: if there's no end-to-end run yet, Engineering is low no matter how good the research is.
5. **Ask the organizers:** the unanswered questions from AGENTS.md §8 (skip this section once all are answered).
6. **Time left:** hours until the Sun 11 am freeze and the 1 pm presentation.

## Finish
Write the current ISO timestamp to `research/.last_status`.

For a deeper rubric review (on Sunday morning, or when asked "judge us"), hand that to the `skeptic` agent instead of doing it inline.
