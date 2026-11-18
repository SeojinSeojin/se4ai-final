You are helping {client}

The data is in `{data}` (a MOOT csv). Header conventions: a name starting with an uppercase letter is numeric, otherwise symbolic; a trailing `+` means maximize, `-` means minimize, `X` means ignore; `?` is a missing value.

The client asks:
{asks}

{library_rule}

{reuse_rule}

Deliverable: create `{demo}` so that `python {demo}` runs from this directory and prints a clear answer to each ask above, in words the client understands. Run it once to check that it works, and fix any errors.

Rules: do not ask questions, make reasonable assumptions. Do not create CLAUDE.md, notes or memory files. Do not edit the data files.
