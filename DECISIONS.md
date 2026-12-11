# Decisions taken while fixing the Codex audit of 1.0

Where a fix changed a definition rather than a bug, the default below was taken without
stopping, so that it can be reviewed and reversed. Finding numbers refer to the audit
report (`codex_audit_v1.0.md`, commit `5bff71b`).

| # | Finding | Options | Choice | Why | Numbers before → after |
|---|---------|---------|--------|-----|------------------------|
| 1 | Configured current unit overrode the header; time and potential units ignored | (a) config always wins; (b) header wins, config is the fallback, explicit override available | (b), with `current_unit_force` to overrule a wrong header. Time in s/ms/µs/min/h and potential in V/mV are converted; any other declared unit is rejected | A unit written in the file is a stronger statement than a default in the app | DropView files (no units) unchanged: 31 of 31 parse identically |
| 3 | Decimal convention of semicolon DropView files | (a) "any '.' means dot decimal" (old); (b) infer from complete tokens | (b): a token with both marks, a repeated mark with well-formed groups of three, or a single mark not followed by three digits is evidence; contradictory evidence is an error; malformed numbers raise instead of ending a curve | "1.234,56" was read as 1.23456 | 31 of 31 real files identical |
| 4 | Technique classified as CV from the potential range | (a) user choice only; (b) file metadata, then the shape of E, then the user | (b) plus a `technique` setting (`auto`, `CA`, `CV`). Shape: E held between few jumps (< 10 % of samples moving) → CA; E moving by a steady step at > 80 % of samples → CV; otherwise `unknown`, and the app asks | The range does not separate steps from sweeps; the shape does | — |
| 24 | PalmSens session kept the first scan only | (a) first scan; (b) all scans joined; (c) user selection | (b) by default, (c) in the UI and `pssession_scans`; joined scans run on one clock, each starting one sampling interval after the previous one ends | The docstring promised (b) | — |
