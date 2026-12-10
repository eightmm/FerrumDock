use super::topology::excluded_residue;
use super::{
    angular_distance_sq, Digest, ExcludedResidue, Exclusion, MobileResidue, Pocket, Receptor,
    RotamerError, RotamerTable, StatisticalPenalty, GENERATOR_VERSION,
};
use crate::gateway::AtomId;
use crate::Element;
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

pub const STERIC_MODEL: &str = "fd-vdw-overlap-squared-v1";
const MAX_CHAINS: usize = 16;
const MAX_PROPOSALS: usize = 4_096;
const MAX_MEMBERS: usize = 32;
const MAX_PAIRS: usize = 250_000;
const MAX_PAIR_EVALUATIONS: usize = 128_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct PackingConfig {
    pub seed: u64,
    pub chains: usize,
    pub proposals_per_chain: usize,
    pub requested_members: usize,
    /// Metropolis temperature in squared-angstrom objective units.
    pub temperature: f64,
    /// Scale in squared angstroms per unit negative log probability.
    pub prior_scale: Option<f64>,
    /// Alternatives with a deeper nonbonded penetration are filtered.
    pub max_overlap_angstrom: f64,
    pub min_chi_rms_radians: f64,
    pub min_heavy_rmsd_angstrom: f64,
}

impl Default for PackingConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            chains: 4,
            proposals_per_chain: 64,
            requested_members: 8,
            temperature: 0.25,
            prior_scale: None,
            max_overlap_angstrom: 1.5,
            min_chi_rms_radians: 0.25,
            min_heavy_rmsd_angstrom: 0.25,
        }
    }
}

impl PackingConfig {
    fn budget(&self) -> Result<usize, RotamerError> {
        let proposals = self
            .chains
            .checked_mul(self.proposals_per_chain)
            .filter(|proposals| (1..=MAX_PROPOSALS).contains(proposals));
        let valid = (1..=MAX_CHAINS).contains(&self.chains)
            && (1..=MAX_MEMBERS).contains(&self.requested_members)
            && self.temperature > 0.0
            && self.temperature <= 1e6
            && self.prior_scale.is_none_or(|x| (0.0..=1e6).contains(&x))
            && (0.0..=5.0).contains(&self.max_overlap_angstrom)
            && (0.0..=PI).contains(&self.min_chi_rms_radians)
            && (0.0..=100.0).contains(&self.min_heavy_rmsd_angstrom);
        proposals
            .filter(|_| valid)
            .ok_or(RotamerError::InvalidPolicy(
                "invalid bounds, budget, or score settings",
            ))
    }

    fn fingerprint(&self, digest: &mut Digest) {
        for value in [
            self.seed,
            self.chains as u64,
            self.proposals_per_chain as u64,
            self.requested_members as u64,
        ] {
            digest.u64(value);
        }
        for value in [
            self.temperature,
            self.max_overlap_angstrom,
            self.min_chi_rms_radians,
            self.min_heavy_rmsd_angstrom,
        ] {
            digest.float(value);
        }
        digest.u64(u64::from(self.prior_scale.is_some()));
        if let Some(scale) = self.prior_scale {
            digest.float(scale);
        }
    }
}

/// Sum of squared overlap depths (Å²) using declared van der Waals radii.
/// Includes topology-dependent internal repulsion and inter-residue contacts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StericScore {
    pub mobile_fixed: f64,
    pub mobile_mobile: f64,
    pub max_overlap_angstrom: f64,
}

impl StericScore {
    pub fn total(self) -> f64 {
        self.mobile_fixed + self.mobile_mobile
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackingCounts {
    pub proposal_budget: usize,
    pub proposals_attempted: usize,
    pub accepted_moves: usize,
    pub invalid_rotamer_geometries: usize,
    pub clash_filtered_proposals: usize,
    pub duplicate_proposals: usize,
    pub diversity_pruned: usize,
    pub capacity_pruned: usize,
    pub shortfall: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    pub id: String,
    /// Coordinates in the order of `PackedEnsemble::atom_ids`.
    pub coordinates: Vec<Vec3>,
    /// Angles in the order of `PackedEnsemble::mobile_residues`.
    pub chi: Vec<Vec<f64>>,
    pub steric: StericScore,
    pub statistical_penalty: Option<StatisticalPenalty>,
    /// Zero-based logical chain and proposal index. The reference has no origin.
    pub origin: Option<(usize, usize)>,
    pub structure_sha256: String,
    pub policy_sha256: String,
    pub provenance_sha256: String,
}

#[derive(Debug, PartialEq)]
pub struct PackedEnsemble {
    pub atom_ids: Vec<AtomId>,
    pub mobile_residues: Vec<MobileResidue>,
    pub excluded_residues: Vec<ExcludedResidue>,
    pub members: Vec<Member>,
    pub counts: PackingCounts,
    pub selection: super::PocketSelection,
    pub config: PackingConfig,
    pub rotamer_version: String,
    pub rotamer_sha256: String,
}

pub fn pack(
    pocket: &Pocket<'_>,
    table: &RotamerTable,
    config: &PackingConfig,
) -> Result<PackedEnsemble, RotamerError> {
    config.budget()?;
    let order: Vec<_> = (0..config.chains).collect();
    pack_with_chain_order(pocket, table, config, &order)
}

/// Run the given permutation of logical chain IDs. Each chain starts at the
/// input conformation and owns its RNG stream. Order affects neither reduction
/// nor member identities.
pub fn pack_with_chain_order(
    pocket: &Pocket<'_>,
    table: &RotamerTable,
    config: &PackingConfig,
    order: &[usize],
) -> Result<PackedEnsemble, RotamerError> {
    let budget = config.budget()?;
    if order.len() != config.chains
        || order
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .ne(0..config.chains)
    {
        return Err(RotamerError::InvalidPolicy(
            "chain order must be a permutation of logical chain IDs",
        ));
    }
    let mut counts = PackingCounts {
        proposal_budget: budget,
        ..PackingCounts::default()
    };
    let (charts, excluded) = make_choices(pocket, table, &mut counts)?;
    let problem = Problem::new(pocket.receptor, charts, budget)?;
    let policy_sha256 = policy_digest(pocket, table, config, &problem);
    let reference = vec![0; problem.charts.len()];
    let reference_score = problem.score(&reference, config);
    let mut members = vec![problem.member(&reference, reference_score, None, &policy_sha256)];

    let available: Vec<_> = problem
        .charts
        .iter()
        .enumerate()
        .filter_map(|(index, chart)| (chart.choices.len() > 1).then_some(index))
        .collect();
    let mut candidates = BTreeMap::new();
    if !available.is_empty() {
        for &chain in order {
            problem.run_chain(
                config,
                &available,
                chain,
                reference_score,
                &mut counts,
                &mut candidates,
            );
        }
    }
    let mut candidates: Vec<_> = candidates.into_iter().collect();
    candidates.sort_unstable_by(|(left, a), (right, b)| {
        a.score
            .rank
            .total_cmp(&b.score.rank)
            .then_with(|| a.score.steric.total().total_cmp(&b.score.steric.total()))
            .then(left.cmp(right))
    });
    let mut retained = vec![reference];
    for (assignment, candidate) in candidates {
        if members.len() == config.requested_members {
            counts.capacity_pruned += 1;
        } else if retained
            .iter()
            .any(|other| problem.redundant(&assignment, other, config))
        {
            counts.diversity_pruned += 1;
        } else {
            members.push(problem.member(
                &assignment,
                candidate.score,
                Some(candidate.origin),
                &policy_sha256,
            ));
            retained.push(assignment);
        }
    }
    counts.shortfall = config.requested_members - members.len();
    let chart_rows = problem
        .charts
        .into_iter()
        .map(|chart| chart.mobile.clone())
        .collect();
    Ok(PackedEnsemble {
        atom_ids: pocket.receptor.atom_ids().collect(),
        mobile_residues: chart_rows,
        excluded_residues: excluded,
        members,
        counts,
        selection: pocket.selection.clone(),
        config: config.clone(),
        rotamer_version: table.version().to_owned(),
        rotamer_sha256: table.sha256().to_owned(),
    })
}

struct Choice {
    chi: Vec<f64>,
    points: Vec<Vec3>,
    penalty: f64,
}

struct Chart<'a> {
    mobile: &'a MobileResidue,
    choices: Vec<Choice>,
}

fn make_choices<'a>(
    pocket: &'a Pocket<'_>,
    table: &RotamerTable,
    counts: &mut PackingCounts,
) -> Result<(Vec<Chart<'a>>, Vec<ExcludedResidue>), RotamerError> {
    let mut charts = Vec::new();
    let mut excluded = pocket.excluded.clone();
    let receptor = pocket.receptor;
    let mut scratch = receptor.coordinates.clone();
    for mobile in &pocket.mobile {
        let Some(priors) = table.query(&mobile.residue_name, mobile.backbone)? else {
            excluded.push(excluded_residue(
                receptor,
                mobile.residue,
                Exclusion::MissingRotamerPrior,
            ));
            continue;
        };
        let distance = |angles: &[f64]| angular_distance_sq(angles, &mobile.reference_chi);
        let nearest = priors
            .iter()
            .min_by(|a, b| distance(&a.chi).total_cmp(&distance(&b.chi)))
            .expect("validated nonempty prior bin");
        let mut choices = vec![Choice {
            chi: mobile.reference_chi.clone(),
            points: mobile
                .moving
                .iter()
                .map(|&i| receptor.coordinates[i])
                .collect(),
            penalty: -nearest.probability.ln(),
        }];
        for prior in priors {
            if distance(&prior.chi) <= 1e-24 {
                continue;
            }
            if mobile.apply(receptor, &prior.chi, &mut scratch).is_ok() {
                choices.push(Choice {
                    chi: prior.chi.clone(),
                    points: mobile.moving.iter().map(|&i| scratch[i]).collect(),
                    penalty: -prior.probability.ln(),
                });
            } else {
                counts.invalid_rotamer_geometries += 1;
            }
            for &i in &mobile.moving {
                scratch[i] = receptor.coordinates[i];
            }
        }
        charts.push(Chart { mobile, choices });
    }
    excluded.sort_unstable_by_key(|row| row.residue);
    Ok((charts, excluded))
}

#[derive(Clone, Copy)]
enum Site {
    Fixed(Vec3),
    Mobile { chart: usize, atom: usize },
}

struct Pair {
    first: Site,
    second: Site,
    radius_sum: f64,
}

struct Problem<'a> {
    receptor: &'a Receptor,
    charts: Vec<Chart<'a>>,
    pairs: Vec<Pair>,
    heavy_moving: Vec<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct Scored {
    steric: StericScore,
    prior: Option<StatisticalPenalty>,
    rank: f64,
}

impl<'a> Problem<'a> {
    fn new(
        receptor: &'a Receptor,
        charts: Vec<Chart<'a>>,
        budget: usize,
    ) -> Result<Self, RotamerError> {
        let mut sites: Vec<_> = receptor
            .coordinates
            .iter()
            .copied()
            .map(Site::Fixed)
            .collect();
        let mut sweep = vec![0.0; sites.len()];
        let mut heavy_moving = Vec::new();
        let radii: Vec<_> = receptor
            .atoms
            .iter()
            .map(|atom| vdw_radius(atom.element))
            .collect();
        for (chart, entry) in charts.iter().enumerate() {
            for (atom, &i) in entry.mobile.moving.iter().enumerate() {
                sweep[i] = entry
                    .choices
                    .iter()
                    .map(|choice| (choice.points[atom] - receptor.coordinates[i]).norm())
                    .fold(0.0, f64::max);
                if sweep[i] > 0.0 {
                    sites[i] = Site::Mobile { chart, atom };
                }
                if sweep[i] > 0.0 && receptor.atoms[i].element != Element::H {
                    heavy_moving.push((chart, atom));
                }
            }
        }
        let mut pairs = Vec::new();
        let pair_limit = MAX_PAIRS.min(MAX_PAIR_EVALUATIONS / (budget + 1));
        for (i, &first) in sites.iter().enumerate() {
            let Site::Mobile { chart, .. } = first else {
                continue;
            };
            let excluded = bonded_exclusions(receptor, i);
            for (j, &second) in sites.iter().enumerate() {
                if j < i && matches!(second, Site::Mobile { .. }) {
                    continue;
                }
                let radius_sum = radii[i] + radii[j];
                let reach = radius_sum + sweep[i] + sweep[j] + 1e-8;
                // Triangle inequality gives a safe broad-phase bound for all
                // discrete coordinate options, including the original member.
                if (receptor.coordinates[i] - receptor.coordinates[j]).norm_sq() <= reach * reach {
                    if excluded.contains(&j)
                        || (receptor.atoms[i].residue == receptor.atoms[j].residue
                            && !charts[chart].mobile.varies_distance(i, j))
                    {
                        continue;
                    }
                    if pairs.len() == pair_limit {
                        return Err(RotamerError::InputLimit(
                            "steric pairs or pair-evaluation budget",
                        ));
                    }
                    pairs.push(Pair {
                        first,
                        second,
                        radius_sum,
                    });
                }
            }
        }
        Ok(Self {
            receptor,
            charts,
            pairs,
            heavy_moving,
        })
    }

    fn choice(&self, assignment: &[u8], chart: usize) -> &Choice {
        &self.charts[chart].choices[usize::from(assignment[chart])]
    }

    fn score(&self, assignment: &[u8], config: &PackingConfig) -> Scored {
        let position = |site| match site {
            Site::Fixed(position) => position,
            Site::Mobile { chart, atom } => self.choice(assignment, chart).points[atom],
        };
        let mut steric = StericScore::default();
        for pair in &self.pairs {
            let distance = (position(pair.first) - position(pair.second)).norm();
            let overlap = (pair.radius_sum - distance).max(0.0);
            let contribution = overlap * overlap;
            match pair.second {
                Site::Fixed(_) => steric.mobile_fixed += contribution,
                Site::Mobile { .. } => steric.mobile_mobile += contribution,
            }
            steric.max_overlap_angstrom = steric.max_overlap_angstrom.max(overlap);
        }
        let prior = config.prior_scale.map(|_| {
            StatisticalPenalty(
                (0..assignment.len())
                    .map(|chart| self.choice(assignment, chart).penalty)
                    .sum(),
            )
        });
        let rank = steric.total()
            + config
                .prior_scale
                .zip(prior)
                .map_or(0.0, |(scale, prior)| scale * prior.0);
        Scored {
            steric,
            prior,
            rank,
        }
    }

    fn redundant(&self, a: &[u8], b: &[u8], config: &PackingConfig) -> bool {
        let mut angle_sq = 0.0;
        let mut angles = 0;
        for chart in 0..a.len() {
            let a = &self.choice(a, chart).chi;
            let b = &self.choice(b, chart).chi;
            angle_sq += angular_distance_sq(a, b);
            angles += a.len();
        }
        let chi_sq = angle_sq / angles as f64;
        let distance_sq: f64 = self
            .heavy_moving
            .iter()
            .map(|&(chart, atom)| {
                (self.choice(a, chart).points[atom] - self.choice(b, chart).points[atom]).norm_sq()
            })
            .sum();
        let rmsd_sq = distance_sq / self.heavy_moving.len() as f64;
        chi_sq <= config.min_chi_rms_radians.powi(2).max(1e-24)
            || rmsd_sq <= config.min_heavy_rmsd_angstrom.powi(2).max(1e-20)
    }

    fn member(
        &self,
        assignment: &[u8],
        score: Scored,
        origin: Option<(usize, usize)>,
        policy: &str,
    ) -> Member {
        let mut coordinates = self.receptor.coordinates.clone();
        let mut chi = Vec::new();
        for (index, entry) in self.charts.iter().enumerate() {
            let choice = self.choice(assignment, index);
            chi.push(choice.chi.clone());
            for (&i, &point) in entry.mobile.moving.iter().zip(&choice.points) {
                coordinates[i] = point;
            }
        }
        let structure_sha256 = self.receptor.structure_digest(&coordinates);
        let mut digest = Digest::new("fd-pocket-member-v1");
        digest.text(&structure_sha256);
        digest.text(policy);
        if let Some((chain, proposal)) = origin {
            digest.u64(chain as u64);
            digest.u64(proposal as u64);
        }
        let provenance_sha256 = digest.finish();
        Member {
            id: if origin.is_some() {
                format!("rotamer-{structure_sha256}")
            } else {
                "reference".to_owned()
            },
            coordinates: self.receptor.in_input_order(&coordinates),
            chi,
            steric: score.steric,
            statistical_penalty: score.prior,
            origin,
            structure_sha256,
            policy_sha256: policy.to_owned(),
            provenance_sha256,
        }
    }
}

fn bonded_exclusions(receptor: &Receptor, i: usize) -> BTreeSet<usize> {
    let mut found = BTreeSet::from([i]);
    let mut frontier = vec![i];
    for _ in 0..3 {
        frontier = frontier
            .into_iter()
            .flat_map(|j| &receptor.neighbors[j])
            .filter_map(|neighbor| found.insert(neighbor.index).then_some(neighbor.index))
            .collect();
    }
    found
}

fn vdw_radius(element: Element) -> f64 {
    use Element::*;
    match element {
        H => 1.10,
        C => 1.70,
        N => 1.55,
        O => 1.52,
        P => 1.80,
        S => 1.80,
        F => 1.47,
        Cl => 1.75,
        Br => 1.85,
        I | At => 1.98,
        Si => 2.10,
        Mg => 1.73,
        Mn => 1.97,
        Zn => 1.39,
        Ca => 2.31,
        Fe => 1.94,
    }
}

struct Candidate {
    origin: (usize, usize),
    score: Scored,
}

impl Problem<'_> {
    fn run_chain(
        &self,
        config: &PackingConfig,
        available: &[usize],
        chain: usize,
        reference_score: Scored,
        counts: &mut PackingCounts,
        candidates: &mut BTreeMap<Vec<u8>, Candidate>,
    ) {
        let mut rng = SplitMix64(config.seed ^ 0x96fd_ee8b_849a_80a9);
        rng.0 = rng
            .next()
            .wrapping_add((chain as u64).wrapping_mul(0xd2b7_4407_b1ce_6e93));
        let mut state = vec![0; self.charts.len()];
        let mut current = reference_score;
        let mut proposal = state.clone();
        for step in 0..config.proposals_per_chain {
            proposal.copy_from_slice(&state);
            let first = rng.index(available.len());
            self.change(&mut proposal, available[first], &mut rng);
            if available.len() > 1 && rng.index(4) == 0 {
                let offset = 1 + rng.index(available.len() - 1);
                self.change(
                    &mut proposal,
                    available[(first + offset) % available.len()],
                    &mut rng,
                );
            }
            let score = self.score(&proposal, config);
            counts.proposals_attempted += 1;
            if score.rank <= current.rank
                || rng.unit() < (-(score.rank - current.rank) / config.temperature).exp()
            {
                state.copy_from_slice(&proposal);
                current = score;
                counts.accepted_moves += 1;
            }
            if score.steric.max_overlap_angstrom > config.max_overlap_angstrom {
                counts.clash_filtered_proposals += 1;
            } else if proposal.iter().all(|&choice| choice == 0) {
                counts.duplicate_proposals += 1;
            } else {
                match candidates.entry(proposal.clone()) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(Candidate {
                            score,
                            origin: (chain, step),
                        });
                    }
                    std::collections::btree_map::Entry::Occupied(mut entry) => {
                        counts.duplicate_proposals += 1;
                        let candidate = entry.get_mut();
                        candidate.origin = candidate.origin.min((chain, step));
                    }
                }
            }
        }
    }

    fn change(&self, assignment: &mut [u8], chart: usize, rng: &mut SplitMix64) {
        let count = self.charts[chart].choices.len();
        let current = usize::from(assignment[chart]);
        assignment[chart] = ((current + 1 + rng.index(count - 1)) % count) as u8;
    }
}

fn policy_digest(
    pocket: &Pocket<'_>,
    table: &RotamerTable,
    config: &PackingConfig,
    problem: &Problem<'_>,
) -> String {
    let mut digest = Digest::new(GENERATOR_VERSION);
    digest.text(STERIC_MODEL);
    digest.text(table.sha256());
    digest.text(
        &pocket
            .receptor
            .structure_digest(&pocket.receptor.coordinates),
    );
    pocket.selection.fingerprint(&mut digest);
    config.fingerprint(&mut digest);
    digest.u64(problem.charts.len() as u64);
    for chart in &problem.charts {
        digest.residue(chart.mobile.residue);
        digest.float(chart.mobile.backbone.phi);
        digest.float(chart.mobile.backbone.psi);
    }
    digest.finish()
}

// A local SplitMix64 stream keeps fd-chem independent of the docking optimizer.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn index(&mut self, limit: usize) -> usize {
        ((u128::from(self.next()) * limit as u128) >> 64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}
