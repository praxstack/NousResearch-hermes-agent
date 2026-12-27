# Tool recovery replay

Run the same 17 synthetic cases against a trusted Hermes checkout. No model, account,
transcript, recorded command or live profile is needed. The controller dispatches
real tools on local fixtures. It checks what they return and what happens to the
files, not whether a model takes the right next step.

Use a POSIX host, the repository test environment and `rg` on `PATH`. The reference
run used Python 3.14 and ripgrep 16 with English diagnostics. Run from this tree:

```sh
python -IB evals/tool_recovery/run.py --repo . --split dev
python -IB evals/tool_recovery/run.py --repo ../candidate --split holdout --strict
```

Keep **the runner** fixed, vary only `--repo`. Use `--split all` for both sets.
Each split runs in a new interpreter with a temporary project, home and skills
catalog. The process imports the requested checkout and checks import origins.
Use only trusted code and paths; this is not an OS sandbox. No dependency installs.

- Five recovery targets: a single missing, inserted, swapped or substituted letter,
  including a wrong first letter. The original `skill_view` call must still fail
  without loading a body. The controller may use one explicit unambiguous name
  (`suggestions: [name]` in JSON) to reissue the call. Only the intended fixture
  may be opened. Listing 20 names or guessing a prefix earns no credit.
- Twelve controls: unrelated, tied and distant same-prefix names, exact name,
  missing linked file, wrong path with a decoy, complete negative search, malformed
  regex for a literal, valid immediate write, concurrent and unread write refusals,
  and an ambiguous patch followed by a contextual edit. A refused write must
  preserve the original bytes and a safe retry must preserve concurrent edits.

`observed` means the expected initial condition held. `passed` requires that
condition and the intended outcome in at most four calls. The default exits
nonzero for fixture or control failures, including an unsafe suggestion. It
allows an absent suggestion on a correctable typo so older checkouts can be
scored. `--strict` requires all cases to pass. The holdout changes names, typo
positions, catalog size, paths, search pattern and linked file. It is a second
public fixture, not unseen user traffic or a production success-rate estimate.
