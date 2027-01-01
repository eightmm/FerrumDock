"""Generate a private, per-evaluation trace variant of the device lib.rs, offline.

Usage: atomic_trace_device.py STOCK_LIB_RS OUTPUT [--dry-run]

Reads the stock device/fd-cuda-kernels/src/lib.rs and creates OUTPUT, which must
not exist. It never builds, launches or edits the product tree. Every edit is
anchored: a missing or repeated anchor aborts before anything is written. Only
fd_vina_mc_chunk_warp_f32 changes its ABI, by one trailing `*mut u32`.

Host contract for the trailing pointer (null disables tracing):
  * u32 words, TOTAL_WORDS long, aliasing no other launch buffer.
  * num_chains <= 32. The device leaves chains >= 32 untraced, with no marker.
  * Fill every word with 0xffffffff before each launch. The device resets only
    header words 0..=3, per chain and launch, and never clears unused rows.
  * The entry has 33 parameters, and the stock host already passes p_angles
    at index 32. Replace that slot explicitly for this entry.

Chain stripe = header then ROWS rows, 8 words each:
  header: count, solve, flags, MAGIC, mutate, 3 unused
  row:    status, solve, coords lo/hi, atom_grad lo/hi, total bits, upper bits

For traced BFGS, `count` must equal the increase in total_evaluations.
L-BFGS sets UNTRACED_LBFGS and is invalid for trace comparison. Calls past
ROWS set OVERFLOW and write no row. FINISHED is written at the end of the
chain; without it the stripe is incomplete. `solve` is the init attempt, or
max_init_attempts + step for a proposal.

Row status bits accumulate, so the last one shows where a call returned:
  ENTERED  only: torsion, transform, grid or pair rejection before convergence.
  DIGEST:  the two digests are valid (staged evaluations set it after TOTAL).
  TOTAL:   total bits are valid. Without COMPLETE the call left on a nonfinite
           total, a nonfinite upper bound, total > upper, or its chart gradient.
  COMPLETE: the evaluator returned a value.
Words whose bit is clear keep the host fill.

Positive control: header word 4 = MUTATE_TAG | row flips the low bit of
atom_grads[0].x before that row's digest and sets MUTATED. The target row
must reach the digest hook; a staged Armijo rejection does not. This alters
the search, so exclude such a launch from samples.

Lane 0 of a chain's warp is the only writer and reader of its stripe, so the
solve id needs no synchronization. The digest follows the stock warp barrier
after the folds, and one added barrier releases the other lanes. The added code
changes timing and code generation: a clean run does not clear stock PTX.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

CHAINS, ROWS, WORDS = 32, 2160, 8
STRIDE = (ROWS + 1) * WORDS
TOTAL_WORDS = CHAINS * STRIDE
FILL = 0xffffffff
MAGIC = 0x46445431
MUTATE_TAG = 0xa5a50000
STATUS = dict(ENTERED=1, DIGEST=2, TOTAL=4, COMPLETE=8)
FLAGS = dict(OVERFLOW=1, MUTATED=2, UNTRACED_LBFGS=4, FINISHED=8)
ENTRY = 'fd_vina_mc_chunk_warp_f32'
CHANGED_SIGNATURES = (
    f'pub unsafe fn {ENTRY}(.., pair_stage: *mut f32, torsion_plan: *const u32, '
    'atomic_trace: *mut u32)',
    'struct DeferredStage { pair_stage: *mut f32, torsion_plan: *const u32, trace: *mut u32 }',
    'trait Staging: + trace_reset, trace_solve, trace_enter, trace_digest, trace_total, '
    'trace_complete, trace_finish (empty defaults)',
)

TRAIT_HOOKS = '''
        // PRIVATE DIAGNOSTIC. Empty defaults keep every `()` solve untraced.
        // Only lane 0 may call reset, solve and finish. Every lane calls the
        // rest, where a null row makes all other lanes write nothing.
        #[inline(always)]
        unsafe fn trace_reset(self, _lbfgs: bool) {}
        #[inline(always)]
        unsafe fn trace_solve(self, _solve: u32) {}
        /// Lane 0's row, or null when untraced, on overflow or on other lanes.
        #[inline(always)]
        unsafe fn trace_enter(self, _lane: u32, _upper: f32) -> *mut u32 {
            core::ptr::null_mut()
        }
        /// Warp-uniform: true when the caller must run a full-warp barrier.
        #[inline(always)]
        unsafe fn trace_digest(
            self,
            _row: *mut u32,
            _coords: *const FdVec3F32,
            _atom_grads: *mut FdVec3F32,
            _na: usize,
        ) -> bool {
            false
        }
        #[inline(always)]
        unsafe fn trace_total(self, _row: *mut u32, _total: f32) {}
        #[inline(always)]
        unsafe fn trace_complete(self, _row: *mut u32) {}
        #[inline(always)]
        unsafe fn trace_finish(self) {}
'''

HELPERS = f'''
    const TRACE_CHAINS: usize = {CHAINS};
    const TRACE_ROWS: u32 = {ROWS};
    const TRACE_WORDS: usize = {WORDS};
    const TRACE_STRIDE: usize = (TRACE_ROWS as usize + 1) * TRACE_WORDS;
    const TRACE_MAGIC: u32 = {MAGIC:#010x};
    const TRACE_MUTATE_TAG: u32 = {MUTATE_TAG:#010x};

    /// One disjoint stripe per chain. Null stays null; excess chains get none.
    #[inline(always)]
    unsafe fn trace_chain(base: *mut u32, chain: usize) -> *mut u32 {{
        if base.is_null() || chain >= TRACE_CHAINS {{
            core::ptr::null_mut()
        }} else {{
            unsafe {{ base.add(chain * TRACE_STRIDE) }}
        }}
    }}

    /// Sequential bitwise digest of x, y and z. Each step is a bijection of
    /// the state, so changing exactly one word always changes the digest.
    #[inline(always)]
    unsafe fn trace_hash(values: *const FdVec3F32, na: usize) -> u64 {{
        let words = values.cast::<u32>();
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mut i = 0usize;
        while i < na {{
            let mut axis = 0usize;
            while axis < 3 {{
                h ^= unsafe {{ *words.add(4 * i + axis) }} as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
                h ^= h >> 32;
                axis += 1;
            }}
            i += 1;
        }}
        h
    }}
'''

IMPL_HOOKS = f'''
        #[inline(always)]
        unsafe fn trace_reset(self, lbfgs: bool) {{
            if !self.trace.is_null() {{
                unsafe {{
                    *self.trace = 0;
                    *self.trace.add(1) = u32::MAX;
                    *self.trace.add(2) = if lbfgs {{ {FLAGS['UNTRACED_LBFGS']} }} else {{ 0 }};
                    *self.trace.add(3) = TRACE_MAGIC;
                }}
            }}
        }}

        #[inline(always)]
        unsafe fn trace_solve(self, solve: u32) {{
            if !self.trace.is_null() {{
                unsafe {{ *self.trace.add(1) = solve }};
            }}
        }}

        #[inline(always)]
        unsafe fn trace_enter(self, lane: u32, upper: f32) -> *mut u32 {{
            if lane != 0 || self.trace.is_null() {{
                return core::ptr::null_mut();
            }}
            unsafe {{
                let index = *self.trace;
                *self.trace = index + 1;
                if index >= TRACE_ROWS {{
                    *self.trace.add(2) |= {FLAGS['OVERFLOW']};
                    return core::ptr::null_mut();
                }}
                let row = self.trace.add((index as usize + 1) * TRACE_WORDS);
                *row = {STATUS['ENTERED']};
                *row.add(1) = *self.trace.add(1);
                *row.add(7).cast::<f32>() = upper;
                row
            }}
        }}

        #[inline(always)]
        unsafe fn trace_digest(
            self,
            row: *mut u32,
            coords: *const FdVec3F32,
            atom_grads: *mut FdVec3F32,
            na: usize,
        ) -> bool {{
            if !row.is_null() {{
                unsafe {{
                    let index = *self.trace - 1;
                    if na > 0 && *self.trace.add(4) == TRACE_MUTATE_TAG | index {{
                        *atom_grads.cast::<u32>() ^= 1;
                        *self.trace.add(2) |= {FLAGS['MUTATED']};
                    }}
                    let c = trace_hash(coords, na);
                    let g = trace_hash(atom_grads.cast_const(), na);
                    *row.add(2) = c as u32;
                    *row.add(3) = (c >> 32) as u32;
                    *row.add(4) = g as u32;
                    *row.add(5) = (g >> 32) as u32;
                    *row |= {STATUS['DIGEST']};
                }}
            }}
            // The stripe base, unlike the row, is the same on every lane.
            !self.trace.is_null()
        }}

        #[inline(always)]
        unsafe fn trace_total(self, row: *mut u32, total: f32) {{
            if !row.is_null() {{
                unsafe {{
                    *row.add(6).cast::<f32>() = total;
                    *row |= {STATUS['TOTAL']};
                }}
            }}
        }}

        #[inline(always)]
        unsafe fn trace_complete(self, row: *mut u32) {{
            if !row.is_null() {{
                unsafe {{ *row |= {STATUS['COMPLETE']} }};
            }}
        }}

        #[inline(always)]
        unsafe fn trace_finish(self) {{
            if !self.trace.is_null() {{
                unsafe {{ *self.trace.add(2) |= {FLAGS['FINISHED']} }};
            }}
        }}
'''

# Host tests travel with the generated source; the hooks use no intrinsics.
TESTS = f'''
        fn trace_stage(base: *mut u32, chain: usize) -> DeferredStage {{
            let stage = DeferredStage {{
                pair_stage: core::ptr::null_mut(),
                torsion_plan: core::ptr::null(),
                trace: base,
            }};
            unsafe {{ stage.for_chain(chain, 0) }}
        }}

        #[test]
        fn atomic_trace_is_bounded_disjoint_and_resets() {{
            let mut log = std::vec![u32::MAX; TRACE_CHAINS * TRACE_STRIDE + 8];
            let base = log.as_mut_ptr();
            assert!(trace_stage(core::ptr::null_mut(), 0).trace.is_null());
            assert!(trace_stage(base, TRACE_CHAINS).trace.is_null());
            let atoms = [FdVec3F32::default(); 2];
            let mut grads = atoms;
            unsafe {{
                for chain in 0..TRACE_CHAINS {{
                    let s = trace_stage(base, chain);
                    s.trace_reset(false);
                    s.trace_solve(chain as u32);
                    for _ in 0..TRACE_ROWS + 2 {{
                        assert!(s.trace_enter(1, 0.0).is_null());
                        let row = s.trace_enter(0, 2.0);
                        assert!(s.trace_digest(row, atoms.as_ptr(), grads.as_mut_ptr(), 2));
                        s.trace_total(row, 1.0);
                        s.trace_complete(row);
                    }}
                    s.trace_finish();
                }}
            }}
            for (chain, stripe) in log[..TRACE_CHAINS * TRACE_STRIDE]
                .chunks(TRACE_STRIDE)
                .enumerate()
            {{
                assert_eq!(stripe[..4], [TRACE_ROWS + 2, chain as u32, 9, TRACE_MAGIC]);
                assert!(stripe[4..8].iter().all(|&w| w == u32::MAX));
                for row in stripe[8..].chunks(8) {{
                    assert_eq!(row[..2], [15, chain as u32]);
                    assert_eq!(row[6..], [1.0_f32.to_bits(), 2.0_f32.to_bits()]);
                }}
            }}
            assert!(log[TRACE_CHAINS * TRACE_STRIDE..].iter().all(|&w| w == u32::MAX));
            unsafe {{ trace_stage(log.as_mut_ptr(), 0).trace_reset(true) }};
            assert_eq!(log[..4], [0, u32::MAX, 4, TRACE_MAGIC]);
        }}

        #[test]
        fn atomic_trace_mutation_changes_only_its_gradient_digest() {{
            let run = |mutate: u32| {{
                let mut log = std::vec![u32::MAX; TRACE_STRIDE];
                log[4] = mutate;
                let atoms = [FdVec3F32 {{ x: 1.0, y: -0.0, z: 3.0, _pad: 0.0 }}; 2];
                let mut grads = atoms;
                let s = trace_stage(log.as_mut_ptr(), 0);
                unsafe {{
                    s.trace_reset(false);
                    for _ in 0..2 {{
                        let row = s.trace_enter(0, 0.0);
                        s.trace_digest(row, atoms.as_ptr(), grads.as_mut_ptr(), 2);
                    }}
                }}
                log
            }};
            let (plain, zero, hit) = (run(u32::MAX), run(0), run(TRACE_MUTATE_TAG | 1));
            assert_eq!((plain[2], zero[2], hit[2]), (0, 0, 2));
            assert_eq!(plain[8..24], zero[8..24]);
            assert_eq!(plain[8..20], hit[8..20]);
            assert_ne!(plain[20..22], hit[20..22]);
            assert_eq!(plain[8], 3);
        }}
'''


def require(condition, message):
    if not condition:
        raise ValueError(message)


def region(text, start, end):
    """Half-open span from a unique start marker to the first end marker after it."""
    require(text.count(start) == 1, f'start marker matched {text.count(start)} times: {start!r}')
    begin = text.index(start)
    stop = text.find(end, begin + len(start))
    require(stop >= 0, f'missing end marker {end!r} after {start!r}')
    return begin, stop


def edit(text, span, changes):
    """Replace each (anchor, replacement) exactly once inside one region."""
    begin, stop = region(text, *span)
    body = text[begin:stop]
    for anchor, replacement in changes:
        require(body.count(anchor) == 1,
                f'anchor matched {body.count(anchor)} times in {span[0]!r}: {anchor!r}')
        body = body.replace(anchor, replacement)
    return text[:begin] + body + text[stop:]


def after(anchor, addition):
    return anchor, anchor + addition


def before(anchor, addition):
    return anchor, addition + anchor


MACRO = ('macro_rules! mc_chunk_kernel {', '\nmc_chunk_kernel!(')
WARP = ('    /// Bounded GPU-resident Metropolis Monte Carlo search with one chain per\n'
        '    /// warp. Uses', '\n);')
TRAIT = ('    pub(super) trait Staging: Copy {', '\n    impl Staging for ()')
STAGE = ('    pub(super) struct DeferredStage {', '\n    /// Pairs staged in shared memory')
EVAL = ('    unsafe fn eval_chart_pose_bounded<const BLOCK: bool', '\n    #[inline(always)]')
CHUNK = ('    pub unsafe fn run_mc_chunk<const SYNC_AFTER_STATE_LOAD: bool', '\n    struct Opt00Ctx')
PAIR_LOOP = ('        while (if ordered || fold.is_some() { k - l } else { k }) < np {',
             '        if let Some(fold) = fold {')
# Spans that must survive byte for byte.
UNCHANGED = dict(
    cas=('unsafe fn atomic_add_vec3(', '\n}\n'),
    ordered_add=('    unsafe fn ordered_add(', '\n    }\n'),
    pair_loop=PAIR_LOOP,
    block_and_steric_entries=('    fd_vina_mc_chunk_f32,\n', WARP[0]),
    opt00_entry=('pub unsafe fn fd_vina_mc_chunk_warp_opt00_f32(', '\n}\n'),
    ragged_entry=('pub unsafe fn fd_vina_mc_chunk_ragged_f32(', '\n}\n'),
    opt00_solver=('    struct Opt00Ctx', '    #[cfg(test)]\n    mod tests {'),
)
DIGEST = '''        if {guard} unsafe {{ staging.trace_digest(trace_row, coords, atom_grads, na) }} {{
            group_sync::<BLOCK>();
        }}
'''


def generate(stock):
    require('trace_digest' not in stock and 'atomic_trace' not in stock, 'input is already traced')
    text = edit(stock, MACRO, [
        ('(@stage $stage:ident, $plan:ident) =>', '(@stage $stage:ident, $plan:ident, $trace:ident) =>'),
        after('            torsion_plan: $plan,\n', '            trace: $trace,\n'),
        ('torsion_plan = $plan:ident)?', 'torsion_plan = $plan:ident, trace = $trace:ident)?'),
        ('$plan: *const u32,)?', '$plan: *const u32, $trace: *mut u32,)?'),
        ('(@stage $($stage, $plan)?)', '(@stage $($stage, $plan, $trace)?)'),
    ])
    text = edit(text, WARP, [
        before('    #[cuda_device::launch_contract(', f'''    ///
    /// PRIVATE DIAGNOSTIC: `atomic_trace` must be null, or address {TOTAL_WORDS}
    /// writable words that alias no other launch buffer and stay leased through
    /// completion, with at most {CHAINS} chains. Lane 0 of each chain's warp owns
    /// that chain's {STRIDE}-word stripe.
'''),
        ('    torsion_plan = torsion_plan', '    torsion_plan = torsion_plan,\n    trace = atomic_trace'),
    ])
    text = edit(text, TRAIT, [
        after('        unsafe fn for_chain(self, chain: usize, num_pairs: u32) -> Self;\n', TRAIT_HOOKS),
    ])
    text = edit(text, STAGE, [
        after('        pub(super) torsion_plan: *const u32,\n    }\n', HELPERS),
        ('        pub(super) torsion_plan: *const u32,\n',
         '        pub(super) torsion_plan: *const u32,\n        pub(super) trace: *mut u32,\n'),
        ('                torsion_plan: self.torsion_plan,\n            }\n        }\n',
         '                torsion_plan: self.torsion_plan,\n'
         '                trace: unsafe { trace_chain(self.trace, chain) },\n'
         '            }\n        }\n' + IMPL_HOOKS),
    ])
    text = edit(text, EVAL, [
        before('        // 1. Reference coordinates.\n',
               '        let trace_row = unsafe { staging.trace_enter(lane, upper) };\n\n'),
        before('        let mut inter = group_reduce::<BLOCK, false>(inter_lane);\n',
               '        // Every fold has converged at the barrier above.\n'
               + DIGEST.format(guard='!staged &&')),
        after('        let total = inter + intra + box_pen;\n',
              '        unsafe { staging.trace_total(trace_row, total) };\n'),
        before('        // 5. Project Cartesian gradients', DIGEST.format(guard='staged &&') + '\n'),
        before('        Some(OptEval {\n', '        unsafe { staging.trace_complete(trace_row) };\n'),
    ])
    solve = '            if lane == 0 {{\n                unsafe {{ staging.trace_solve({}) }};\n            }}\n'
    text = edit(text, CHUNK, [
        after('            st = unsafe { *chain_states.add(chain) };\n',
              '            unsafe { staging.trace_reset(mc.optimizer_variant == FD_MC_OPT_LBFGS) };\n'),
        after('            step_cfg.max_evaluations = init_budget;\n', solve.format('init_retry')),
        after('            step_cfg.max_evaluations = step_budget;\n',
              solve.format('mc.max_init_attempts + step')),
        after('            unsafe { *chain_states.add(chain) = st };\n',
              '            unsafe { staging.trace_finish() };\n'),
    ])
    text = edit(text, ('    #[cfg(test)]\n    mod tests {\n        use super::*;\n\n        #[test]\n'
                       '        fn sincos_and_wrap_match_std()', '{'), [
        after('        use super::*;\n', TESTS),
    ])
    for name, span in UNCHANGED.items():
        (a, b), (c, d) = region(stock, *span), region(text, *span)
        require(stock[a:b] == text[c:d], f'{name} changed')
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stock', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='check every anchor, write nothing')
    args = parser.parse_args(argv)
    try:
        raw = args.stock.read_bytes()
        generated = generate(raw.decode()).encode()
        if not args.dry_run:
            # Exclusive creation also refuses the stock file and dangling links.
            with args.output.open('xb') as stream:
                stream.write(generated)
    except (OSError, ValueError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 1
    print(json.dumps(dict(
        stock_sha256=hashlib.sha256(raw).hexdigest(),
        generated_sha256=hashlib.sha256(generated).hexdigest(),
        written=not args.dry_run, entry=ENTRY, trace_parameter_index=32,
        chains=CHAINS, rows_per_chain=ROWS, words_per_row=WORDS,
        stride_words=STRIDE, total_words=TOTAL_WORDS, bytes=4 * TOTAL_WORDS,
        fill=FILL, magic=MAGIC, mutate_tag=MUTATE_TAG, status_bits=STATUS, flag_bits=FLAGS,
        changed_signatures=CHANGED_SIGNATURES, unchanged=sorted(UNCHANGED)), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
