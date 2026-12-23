#[cfg(feature = "all-models")]
mod pi3;
#[cfg(feature = "all-models")]
mod pi3x;
#[cfg(feature = "all-models")]
mod trellis2;
#[cfg(feature = "all-models")]
mod triposg;
mod triposr;
#[cfg(feature = "all-models")]
mod vggt;

#[cfg(feature = "all-models")]
pub use pi3::{Pi3NeuralStage, Pi3TensorOutput};
#[cfg(feature = "all-models")]
pub use pi3x::{Pi3xNeuralStage, Pi3xTensorOutput};
#[cfg(feature = "all-models")]
pub use trellis2::{
    TRELLIS2_COND_CHANNELS, TRELLIS2_COND_PREFIX_TOKENS, TRELLIS2_DINO_HEADS, TRELLIS2_DINO_LAYERS,
    TRELLIS2_DINO_PATCH, TRELLIS2_DINO_REGISTERS, TRELLIS2_NEURAL_FACTS, Trellis2ConditioningCode,
    Trellis2NeuralFacts, Trellis2NeuralStage, trellis2_cond_token_count, trellis2_dino_config,
};
#[cfg(feature = "all-models")]
pub use triposg::TripoSgNeuralStage;
pub(crate) use triposr::TripoDensitySlabCpu;
pub use triposr::{TripoDensityGridCpu, TripoNeuralStage, TripoSceneCodes};
#[cfg(feature = "all-models")]
pub use vggt::{VggtNeuralStage, VggtTensorOutput};
