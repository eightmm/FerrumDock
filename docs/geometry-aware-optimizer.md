# Geometry-aware optimizer experiment

Add CPU reference diag(J^T W J / sum W) + lambda I with positive damping
and arbitrary fixed-chart rotation. Translation columns are unit vectors,
rotation columns use J_left(phi) and the pivot-relative lever arm, torsions
use axis cross subtree lever arms. Weights select active coordinate sites.
Validate against finite differences for nested torsions/nonzero chart.
This is geometry scaling, not the molecular energy Hessian.

Freeze S = diag(G)^(-1/2) per local solve; evaluate E(Sy) and use S*g_z.
The included ScaledObjective is a numerical reference. Changing the metric
during a solve needs compatible history transport/reset; never reuse
quasi-Newton history in a silently changed coordinate basis. The existing
local chart and termination/budget rules still apply. Compare FD-009 baseline
OPT-00 and OPT-01 with/without scaling, both matched work and matched time,
and report objective evaluations, failures and pose RMSD. Add CPU molecular
adapter integration and GPU variant only after those tests. No default change.

CLS (including energy-only trial evaluation), parallel trial step selection,
and hybrid coarse/fine budgets remain separate experiments: preserve descent
conditions, count every speculative evaluation, and compare against scalar
line search at saturated throughput as well as latency. Do not conflate
a cheaper optimizer iteration with faster equal-quality docking.
