#[cfg(feature = "all-models")]
mod dual_grid;
mod marching_cubes_tables;
#[cfg(feature = "all-models")]
mod mesh_bvh;
#[cfg(feature = "all-models")]
mod mesh_ops;
#[cfg(feature = "all-models")]
pub mod normal_cones;
#[cfg(feature = "all-models")]
mod pbr_bake;
#[cfg(feature = "all-models")]
mod pi3;
#[cfg(feature = "all-models")]
mod qem;
#[cfg(feature = "all-models")]
mod remesh_dc;
#[cfg(feature = "all-models")]
mod trellis2;
#[cfg(feature = "all-models")]
mod triposg;
mod triposr;
#[cfg(feature = "all-models")]
mod uv_atlas;
#[cfg(feature = "all-models")]
mod vggt;

#[cfg(feature = "all-models")]
pub use dual_grid::{
    mesh_to_flexible_dual_grid, DualGridVoxelization, MeshToDualGridOptions, MAX_GRID_SIZE_PER_AXIS,
};
#[cfg(feature = "all-models")]
pub use mesh_bvh::{ClosestPoint, MeshBvh};
#[cfg(feature = "all-models")]
pub use mesh_ops::{
    compact_mesh, fill_holes, fill_holes_with_centroids, merge_close_vertices, postprocess_mesh,
    remove_duplicate_faces, remove_small_connected_components, repair_non_manifold_edges,
    simplify_mesh, unify_face_orientations, MeshEditResult,
};
#[cfg(feature = "all-models")]
pub use pbr_bake::{
    bake_pbr_texture, bake_pbr_texture_in_grid, bake_pbr_texture_with_snap,
    bake_pbr_texture_with_snap_in_grid, BakeStats, BakedPbrTexture, PbrSampleGrid,
    COVERAGE_PAD_TEXELS,
};
#[cfg(feature = "all-models")]
pub use pi3::{Pi3GeometryStage, Pi3PointCloudCpu};
#[cfg(feature = "all-models")]
pub use remesh_dc::{narrow_band_grid_scale, remesh_narrow_band_dc, RemeshDcMesh, RemeshDcOptions};
#[cfg(feature = "all-models")]
pub use trellis2::{Trellis2GeometryStage, Trellis2MeshBuffers};
#[cfg(feature = "all-models")]
pub use triposg::{TripoSgGeometryStage, TripoSgMeshCpu};
pub(crate) use triposr::TripoDensityMesher;
pub use triposr::{TripoGeometryStage, TripoMeshCpu};
#[cfg(feature = "all-models")]
pub use uv_atlas::{
    area_weighted_vertex_normals, uv_unwrap, welded_vertex_normals, UvAtlas,
};
#[cfg(feature = "all-models")]
pub use vggt::{
    rescale_intrinsics_to_original, shift_point2d_to_original, unproject_depth_to_world,
    VggtGeometryStage, VggtPointCloudCpu,
};
