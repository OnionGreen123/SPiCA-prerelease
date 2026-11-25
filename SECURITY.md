# Security and integrity

Report suspected exposed credentials privately via GitHub vulnerability reporting
if enabled. Do not include tokens, keys, private dataset content or untrusted
checkpoints in public issues. If private reporting is unavailable, request a
private contact channel without including sensitive contents.

Treat model/checkpoint formats and local Python source as executable inputs where
applicable. Only load assets and run source from trusted, reviewed origins. SHA
manifests detect byte changes; they do not establish trust. Checkpoint/resume
interfaces are research tooling, not a sandbox for hostile files.

Publication checks reject common credential signatures, model/state/video payloads
and unexpected arrays. They supplement review of all Git refs, and cannot prove
the absence of every secret. If a credential was ever committed, rotate it and
review history before publication. Deleting it in a new commit is insufficient.

Never use Python `-O`. Scientific assertions, hash checks, no-restart gates and
GPU ownership checks are part of the admitted execution path. Preserve failed-run
receipts and checkpoints; do not reset budgets or silently retry partial runs.
