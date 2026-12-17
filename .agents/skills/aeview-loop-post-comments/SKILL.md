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

Read [`../aeview-loop/SKILL.md`](../aeview-loop/SKILL.md) from disk (the sibling skill directory —
read the file directly rather than invoking a skill tool, so this works on every harness) and follow
it to the end, treating its raw arguments as the ones above plus `--post-comments` (don't add it
twice if it's already there). Resolve its relative links, such as `references/loop-post-comments.md`,
against `../aeview-loop/`. Everything it says about `--post-comments` applies — it forces
`--scope pr`, needs an open PR (creates one if missing), and rejects `--no-commit`.

If `../aeview-loop/SKILL.md` doesn't exist, stop and tell the user to install the `aeview-loop`
skill alongside this one (the `aeview-install` skill installs both).
