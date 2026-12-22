# Triage Labels

The skills speak in terms of six triage roles: the five canonical ones from mattpocock/skills plus one local addition (`ready-for-pair-debug`). This file maps those roles to the actual label strings used in this repo's issue tracker.

| Label in mattpocock/skills | Label in our tracker   | Meaning                                                        |
| -------------------------- | ---------------------- | -------------------------------------------------------------- |
| `needs-triage`             | `needs-triage`         | Maintainer needs to evaluate this issue                        |
| `needs-info`               | `needs-info`           | Waiting on reporter for more information                       |
| `ready-for-agent`          | `ready-for-agent`      | Fully specified, ready for an AFK agent                        |
| `ready-for-pair-debug`     | `ready-for-pair-debug` | Pair-programming session (human + agent), mainly for debugging |
| `ready-for-human`          | `ready-for-human`      | Requires human implementation                                  |
| `wontfix`                  | `wontfix`              | Will not be actioned                                           |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

Edit the "Label in our tracker" column to match whatever vocabulary you actually use.

## Local role: `ready-for-pair-debug`

The upstream skills do not know this role. Treat it as a sixth **state** role, alongside the other five; an issue still carries exactly one state role.

- **When to apply:** the work needs a human and an agent together in one interactive session, typically a bug whose cause is unknown and needs listening to audio, inspecting work-folder artifacts, or judging output by ear/eye while the agent runs stages and instruments code. Use `ready-for-agent` instead when an AFK agent could finish it alone, and `ready-for-human` when the agent adds nothing.
- **Transitions:** reached from `needs-triage` like the other ready states. After the session it moves to `ready-for-agent` (cause found, fix is specified), is closed (fixed in the session), or goes back to `needs-triage`/`needs-info`.
- **Comment to post** (`/triage`, step "Apply the outcome"): the same structure as an agent brief, plus a short **Session plan**: the symptom and how to reproduce it (song id / work folder, stage, command), what is already ruled out, the hypotheses to test first, and what the human must provide or judge during the session.
- **AFK agents never pick it up.** Queries for agent-grabbable work filter on `ready-for-agent` only.
- **Starting a session:** when the maintainer says "let's pair on #N", read the issue and its session plan, then work through it with the diagnosis loop (`diagnosing-bugs` skill), checking in with the maintainer at each hypothesis.
