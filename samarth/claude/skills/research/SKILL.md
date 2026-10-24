---
name: research
description: Run one PSI26 research cycle. Take the top open question from research/QUEUE.md (or the topic passed as an argument), hand it to the right background agent (realism-expert, scout or skeptic), and merge the answer into research/BACKLOG.md as ranked experiment cards. Use when the user types /research, says "research X", "look into X in the background", or runs it under /loop.
argument-hint: "[optional topic or question; empty = top of the queue]"
---

# /research: one cycle, safe to loop

One cycle answers **one** question and ends. It's meant to run under `/loop /research` in a second terminal while the user builds in the foreground. Keep each cycle cheap and focused.

## 0. Orient (quick)
- Read `AGENTS.md` §2 (current phase) and §5–6 (traps, default plan) if they aren't already in context.
- Read `research/QUEUE.md` and `research/BACKLOG.md`. Skim the newest few files in `research/notes/` and `research/RESULTS.md` so you don't repeat work.

## 1. Pick the question
- If `$ARGUMENTS` is non-empty, that's the question. Add it to the top of QUEUE as `[ ]`, with the agent you choose below.
- Otherwise take the **first `[ ]` item** in QUEUE that fits the current phase. Skip items tagged with a later phase unless nothing else is open.
- Mark it `[~]` (in progress) with a timestamp.

## 2. Route to one agent (two only if the question really spans both)
| Question is about… | Agent |
|---|---|
| What real DAPI/PolyT images look like and why; biology; optics/noise; critiquing synthetic samples | `realism-expert` |
| What methods or papers exist; sim-to-real; generative models; tools (microsim, CytoPacq, Cellpose versions); compute recipes | `scout` |
| Metrics, evaluation, leakage, ablation design, is a result real, rubric/judging, gap-finding | `skeptic` |

Spawn it with the Agent tool. The brief must state: the question, the current phase, the relevant facts from AGENTS.md (don't make it rediscover them), what's already on the BACKLOG for this topic, and the deadline (Sun Oct 25, 1 pm). Ask for: a note file plus experiment cards plus at most 2 follow-up questions.

## 3. Merge (this is the step that matters)
- **Experiment cards → `research/BACKLOG.md`.** Use the card format below. Merge duplicates into the existing card instead of adding new ones. Re-rank the whole list by **(expected score gain) × (chance it works before Sun 1 pm) ÷ (hours)**. Keep at most ~15 active cards; move the rest to "Parked".
- **Verified, reusable how-to facts →** append 1–3 bullets to the `## Learned` section of the right playbook (`.claude/skills/synth-generator`, `cellpose-finetune` or `eval-protocol` `SKILL.md`), each with its source. Only add facts that change *how we build*. No trivia.
- **Organizer questions answered by the research →** note them in the summary; don't edit AGENTS.md §8 (the user or foreground session does that).
- **Follow-ups →** append at most 2 new `[ ]` items to QUEUE, each with an agent tag and a phase tag. Drop any that duplicate existing items.
- Mark the question `[x]` with a link to the note.

## 4. Empty queue
If there's no open item, run **one** `skeptic` gap pass: "Given BACKLOG, RESULTS and the rubric, what are the 3 most valuable unanswered questions right now?" Queue its answers. If that comes back empty too, report "queue empty, nothing high-value left" and **do not invent busywork**. Under `/loop`, that's the signal to stop.

## 5. Report (5 lines max, plain language)
```
Researched: <question> (agent)
Found: <one-sentence takeaway, plain words first>
Backlog: <cards added/changed, new #1 if it changed>
Needs you: <decision or "nothing">
Next in queue: <item>
```

## Experiment card format (BACKLOG.md)
```
### <rank>. <short name>  [status: idea | ready | running | done | dropped]
- **What:** one plain sentence, then the technical name
- **Knob:** the exact generator layer / training setting / eval change it adds
- **Why it should help:** mechanism + source (URL/DOI or "our data: …")
- **Predicted effect:** which metric, which cell-size bin, rough size
- **Cost:** hours · needs GPU? · dependencies
- **Confidence:** low / med / high, with the reason
- **Rubric:** which rubric line it earns points on
```

## Rules
- Background agents write only `research/notes/*`. You (the cycle) do the merging. Never edit code, `starter/`, organizer files or AGENTS.md.
- Plain language first, technical term second (70/30).
- Cite sources. If an agent's claim has no source and isn't from our data, mark its confidence low.
