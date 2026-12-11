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

Tests exercise parser compatibility and task overrides without a GPU.
Required live smoke: run one fixed ligand with the same explicit seed/box
and preset in dock and screen, replay the manifest and verify budgets,
candidate IDs/score tolerances and actual work. Repeat a two-width mixed
ligand screen before promotion. No full benchmark, default change, or
claim of ensemble preset support.
