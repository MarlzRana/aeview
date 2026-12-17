---
name: aeview-loop-with-confirmation-post-comments
description: Shortcut for aeview-loop-with-confirmation with --post-comments — loop with the aeview reviewer panel until it converges, posting each cycle's review onto the PR and confirming every finding with the user through the PR threads before acting.
argument-hint: '[--reviewers a,b] [--max-cycles n] [what to build or fix]'
disable-model-invocation: true
---

# aeview-loop-with-confirmation-post-comments

A shortcut for the `aeview-loop-with-confirmation` skill with `--post-comments` always on. It adds
nothing else: the loop, its rules, and its summary all come from `aeview-loop-with-confirmation`.

Raw arguments: `$ARGUMENTS`

Read [`../aeview-loop-with-confirmation/SKILL.md`](../aeview-loop-with-confirmation/SKILL.md) from
disk (the sibling skill directory — read the file directly rather than invoking a skill tool, which
can't load it: it sets `disable-model-invocation`) and follow it to the end, treating its raw
arguments as the ones above plus `--post-comments` (don't add it twice if it's already there).
Resolve its relative links, such as `references/loop-post-comments.md`, against
`../aeview-loop-with-confirmation/`. Everything it says about `--post-comments` applies — the user
confirms findings by replying in the PR threads (not via AskUserQuestion), it forces `--scope pr`,
needs an open PR (creates one if missing), and rejects `--no-commit`.

If `../aeview-loop-with-confirmation/SKILL.md` doesn't exist, stop and tell the user to install the
`aeview-loop-with-confirmation` skill alongside this one (the `aeview-install` skill installs both).
