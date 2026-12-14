# Screen explicit resident-wide policy

Increment for #186 S2. Previously dock adopted resident-wide while screen
accepted only legacy@1 and passed a DOF-scaled default. The screen preset is
explicit and requires --backend cuda. It activates resident MC, defaults to
256 chains and opt00, and passes the existing DockArgs auto-budget policy
through task preparation (30 steps for <=12 torsions, 60 otherwise, 128
local evaluations). Explicit global or task budgets take precedence. With
no preset, including a plain --resident-mc, existing screen defaults stay
unchanged. Unsupported profile/backend/search combinations reject before
device allocation. Journal identity includes the preset, not just numeric
auto placeholders.

Owner decision: the screen preset pins opt00 when `--optimizer` is omitted.
It accepts 256 ligand DOF and rejects 257 with advice naming `--optimizer
opt01`, which works when passed explicitly. Ordinary dock keeps its automatic
L-BFGS fallback, and screen without this preset is unchanged. The journal
also binds each task's auto-exhaustiveness flag, so an omitted value and an
explicit 256 (global or per task) do not replay each other. No default is
promoted.

Tests exercise parser compatibility and task overrides without a GPU.
Required live smoke: run one fixed ligand with the same explicit seed/box
and preset in dock and screen, replay the manifest and verify budgets,
candidate IDs/score tolerances and actual work. Repeat a two-width mixed
ligand screen before promotion. No full benchmark, default change, or
claim of ensemble preset support.
