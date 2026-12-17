---
name: aeview-loop-post-comments
description: Shortcut for aeview-loop with --post-comments — loop with the aeview reviewer panel until it converges, posting each cycle's review onto the PR and replying on every finding's thread as an audit trail.
argument-hint: '[--reviewers a,b] [--max-cycles n] [what to build or fix]'
disable-model-invocation: true
---

# aeview-loop-post-comments

A shortcut for the `aeview-loop` skill with `--post-comments` always on. It adds nothing else: the
loop, its rules, and its summary all come from `aeview-loop`.

Raw arguments: `$ARGUMENTS`

Invoke the `aeview-loop` skill with these arguments plus `--post-comments` (don't add it twice if
it's already there), and follow that skill to the end. Everything it says about `--post-comments`
applies — it forces `--scope pr`, needs an open PR (creates one if missing), and rejects
`--no-commit`.
