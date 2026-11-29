//! RenderMan Interface (`libri`) state management and complete REYES rendering pipeline.

mod abuffer;
pub mod basis;
pub mod context;
pub mod filter;
pub mod render;
mod shaders;
pub mod state;

pub use basis::{
    BEZIER_BASIS, BSPLINE_BASIS, Basis, CATMULL_ROM_BASIS, HERMITE_BASIS, POWER_BASIS,
    basis_from_name,
};
pub use context::RiContext;
pub use filter::{PixelFilter, box_filter, gaussian_filter, triangle_filter};
pub use state::{
    DisplayMode, ImplAttrValue, ImplAttribute, MemoryStats, RenderStats, ShadingMode, StatsOptions,
    TimingStats,
};
