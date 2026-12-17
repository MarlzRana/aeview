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

Invoke the `aeview-loop-with-confirmation` skill with these arguments plus `--post-comments` (don't
add it twice if it's already there), and follow that skill to the end. Everything it says about
`--post-comments` applies — the user confirms findings by replying in the PR threads (not via
AskUserQuestion), it forces `--scope pr`, needs an open PR (creates one if missing), and rejects
`--no-commit`.
