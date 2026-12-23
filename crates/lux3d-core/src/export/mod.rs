#[cfg(feature = "all-models")]
pub mod colmap;
#[cfg(feature = "all-models")]
pub mod glb_textured;
#[cfg(feature = "all-models")]
pub mod import;
pub mod mesh;
#[cfg(feature = "all-models")]
pub mod ovox;
#[cfg(feature = "all-models")]
mod pi3;
#[cfg(feature = "all-models")]
pub mod point_cloud;
#[cfg(feature = "all-models")]
mod trellis2;
#[cfg(feature = "all-models")]
mod triposg;
mod triposr;
#[cfg(feature = "all-models")]
mod vggt;
#[cfg(feature = "all-models")]
pub mod vggt_glb;

#[cfg(feature = "all-models")]
pub use colmap::{
    sample_track_seeds, write_feedforward_colmap, write_track_colmap, write_track_colmap_from_auto,
    ColmapExportStats, VggtColmapMode, VggtColmapOptions, VggtTrackColmapOptions,
    VggtTrackColmapStats, VggtTrackPack, VggtTrackSeeds, DEFAULT_CONF_THRESHOLD,
    DEFAULT_MAX_POINTS, DEFAULT_MAX_POINTS3D_VAL, DEFAULT_MAX_REPROJ_ERROR,
    DEFAULT_MIN_INLIER_PER_FRAME, DEFAULT_VIS_THRESHOLD,
};
#[cfg(feature = "all-models")]
pub use glb_textured::{write_textured_glb, TexturedAlphaMode, TexturedGlbMesh};
#[cfg(feature = "all-models")]
pub use import::{load_mesh, read_glb, read_obj, read_ply, read_stl, ImportedMesh};
pub use mesh::{write_mesh, write_obj, MeshFormat, MeshView, ObjStyle};
#[cfg(feature = "all-models")]
pub use ovox::commands::{
    decode_ovox, mesh2ovox, ovox2glb, ovox2mesh, DecodedOvox, MeshToOvoxOptions, MeshToOvoxStats,
    OvoxDecodeOptions, OvoxToGlbOptions, OvoxToGlbStats, OvoxToMeshStats, OVOX_DEFAULT_AABB,
    OVOX_DEFAULT_DECIMATION_TARGET, OVOX_DEFAULT_FILL_HOLE_PERIMETER,
    OVOX_DEFAULT_MIN_COMPONENT_AREA, OVOX_DEFAULT_MIP_LEVEL_OFFSET, OVOX_DEFAULT_RESOLUTION,
    OVOX_DEFAULT_TEXTURE_SIZE,
};
#[cfg(feature = "all-models")]
pub use ovox::textured_mesh::{load_textured_mesh, OvoxTexturedMesh};
#[cfg(feature = "all-models")]
pub use ovox::voxelize::{
    resolve_voxelization_settings, textured_mesh_to_volumetric_attr, MaterialVoxelization,
    OvoxAlphaMode, OvoxMaterial, OvoxTexture, VoxelizationSettings,
};
#[cfg(feature = "all-models")]
pub use pi3::Pi3ExportStage;
#[cfg(feature = "all-models")]
pub use point_cloud::{write_point_cloud, PointCloudFormat, PointCloudView};
#[cfg(feature = "all-models")]
pub use trellis2::{pbrvox, to_glb_axes, Trellis2ExportStage};
#[cfg(feature = "all-models")]
pub use triposg::TripoSgExportStage;
pub use triposr::TripoExportStage;
#[cfg(feature = "all-models")]
pub use vggt::VggtExportStage;
#[cfg(feature = "all-models")]
pub use vggt_glb::{
    build_vggt_glb_scene, write_vggt_glb, VggtGlbCameraMesh, VggtGlbOptions, VggtGlbPredictions,
    VggtGlbScene, DEFAULT_GLB_CONF_PERCENTILE,
};
