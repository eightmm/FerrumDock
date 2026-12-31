"""Accounting for scale_wave's unbudgeted, random-start resident MC only.

Not for explicit starts, energy-only screening, cooperative runs or a shared
search evaluation cap. This reconstructs counts, not termination reasons.
"""


def decompose_effort(e, steps):
    """Check the fixed four-attempt, 128-evaluation policy for one task."""
    if type(steps) is not int or steps <= 0:
        raise ValueError('expected positive integer MC steps')

    def counter(key):
        value = e.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f'invalid scale effort counter: {key}')
        return value

    requested = counter('chains_requested')
    completed = counter('chains_completed')
    proposals = counter('mc_proposals_completed')
    solves = counter('total_local_solves')
    failures = counter('failed_local_solves')
    if (not 0 < completed <= requested or counter('mc_proposals_requested') != steps * requested
            or proposals != steps * completed or counter('energy_only_evaluations') != 0):
        raise ValueError('inconsistent resident MC chain or proposal counts')
    if (solves != failures + counter('converged_local_solves') + counter('truncated_local_solves')
            or not 0 < counter('total_evaluations') <= 128 * solves):
        raise ValueError('inconsistent resident MC local solve counts or evaluation cap')

    # Every proposal consumes one solve. Exactly one initialization succeeds
    # per completed chain. Terminal initialization failures exhaust all tries.
    missing = requested - completed
    attempts = solves - proposals
    init_failures = attempts - completed
    proposal_failures = failures - init_failures
    if not (4 * missing <= init_failures and attempts <= 4 * requested
            and 0 <= proposal_failures <= proposals):
        raise ValueError('inconsistent resident MC initialization or proposal failures')
    return dict(missing_chains=missing, missing_proposals=missing * steps, init_attempts=attempts,
                init_failures=init_failures, proposal_failures=proposal_failures)
