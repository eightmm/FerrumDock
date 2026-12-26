//! Opt-in experimental empirical scoring framework (clean-room Apache-2.0).
//!
//! Independently implements standard published biophysical interaction terms
//! (directional hydrogen bonding, aromatic pi-stacking and cation-pi,
//! delocalized ionic salt bridges, saturated hydrophobic contacts, periodic
//! ligand torsion strain, optional soft-core vdW/electrostatics, unsatisfied
//! buried polar penalty, and halogen bonding). The prepared evaluator supports
//! analytic Cartesian gradients for profiles with zero buried-polar weight.
//!
//! Existing Vina, Vinardo, and AD4 scoring paths are completely untouched and
//! incur zero overhead when this module is not invoked.

pub mod coverage26;
pub mod descriptors;
pub mod evaluator;
pub mod metal26;
pub mod polar26;
pub mod profile;
pub mod terms;

#[cfg(test)]
mod tests;

pub use descriptors::{
    AcceptorSite, AromaticRing, ChargeGroup, ChargeSource, ChemAtomDescriptor, ChemElement,
    DescriptorProvenance, DonorSite, DynamicChemFrame, Hybridization, HybridizationSource,
    HydrogenGeometryMode, MetalKind, MetalLigatorSite, MetalSite, ReceptorChemCache, ResidueRole,
    StaticChemTopology, TorsionClass, TorsionTermSpec, UnsupportedChemFlag, CHEM_DESC_SCHEMA,
};
pub use evaluator::{
    EmpiricalEvalScratch, EmpiricalPoseEvalScratch, EmpiricalPoseEvaluation,
    EmpiricalTermBreakdown, PbClashPolishEvaluation, PreparedEmpiricalEvaluator,
    PreparedEmpiricalPoseEvaluator, PreparedPbClashPolishEvaluator, EMPIRICAL_FEATURE_COUNT,
    EMPIRICAL_FEATURE_NAMES,
};
pub use profile::{
    EmpiricalScoreUnit, EmpiricalScoringProfile, EmpiricalTermParams, EmpiricalTermWeights,
    EMPIRICAL_PROFILE_SCHEMA,
};
