// SPDX-License-Identifier: Apache-2.0
//! TripoSR on wgpu against golden outputs from a float32 PyTorch run.
//!
//! Each test needs two folders, named by environment variables, and is
//! skipped (passing, with the reason on stderr) when either is unset:
//! - `LUX3D_TRIPOSR_GOLDEN_DIR`: the folder holding `examples-v0/<photo>/`
//!   (layout in `examples/triposr_golden/golden.rs`);
//! - `LUX3D_TRIPOSR_F32_PACKAGE_DIR` or `LUX3D_TRIPOSR_F16_PACKAGE_DIR`: a
//!   canonical TripoSR package in that dtype.
//!
//! The comparison starts from each photo's `input.safetensors`, so Lux3D's
//! own preprocessing isn't in it. `LUX3D_TRIPOSR_GOLDEN_PHOTOS=a,b` limits
//! the photos. Run with `--release`: each photo marches 192³ and 256³ grids.
//!
//! The tolerances sit at about 2-4x the worst of 13 photos measured on an
//! Apple M3 Max (F32: triplane max 0.013, ln-density 6e-4, Hausdorff 0.03
//! cells; F16: triplane max 13.5 of values up to 3500, IoU 0.996, Hausdorff
//! 2.2 cells). Closedness isn't compared: this mesher leaves open edges where
//! the reference's marching cubes closes the surface.

#![cfg(feature = "wgpu")]

#[path = "../examples/triposr_golden/golden.rs"]
mod golden;

use std::path::PathBuf;

use candle_core::{DType, Device};
use lux3d_core::ModelAssetOptions;
use lux3d_core::runtime::{TripoSrOptions, TripoSrPipeline, TripoSrPrecision, TripoSrResidency};
use lux3d_core::test_support::GpuTestLock;

use golden::{
    ISO_LEVEL, Mesh, compare_grids, compare_meshes, diff, load_grid, load_input, load_triplane,
    photos, read_ply,
};

const GOLDEN_ENV: &str = "LUX3D_TRIPOSR_GOLDEN_DIR";
const PHOTOS_ENV: &str = "LUX3D_TRIPOSR_GOLDEN_PHOTOS";
const RESOLUTIONS: [u32; 2] = [192, 256];
const QUERY_CHUNK: usize = 32768;

/// The bounds a run must stay within, on every photo and resolution.
struct Tolerances {
    triplane_max: f32,
    triplane_mean: f32,
    log_density_max: f32,
    inside_mismatch: f64,
    inside_iou: f64,
    chamfer_cells: f64,
    hausdorff_cells: f32,
    bounds_cells: f32,
    /// Vertex count, as a share of the golden mesh's.
    vertex_share: f64,
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
}

fn run(package_env: &str, precision: TripoSrPrecision, tol: &Tolerances) {
    let (Some(golden_root), Some(package)) = (env_dir(GOLDEN_ENV), env_dir(package_env)) else {
        eprintln!("skipped: set {GOLDEN_ENV} and {package_env} to run this comparison");
        return;
    };
    let _guard = GpuTestLock::acquire().expect("gpu test lock");
    let device = Device::new_wgpu(0).expect("a wgpu adapter");
    let pipeline = TripoSrPipeline::load_with_options(
        ModelAssetOptions {
            canonical_dir: Some(package),
            cache_dir: None,
        },
        TripoSrOptions {
            precision,
            residency: TripoSrResidency::PerStage,
            max_attention_scores_bytes: Some(128 << 20),
        },
    )
    .expect("TripoSR package");
    if let Err(reason) = pipeline.compute_dtype(&device) {
        eprintln!("skipped: {reason}");
        return;
    }
    let mut selected = photos(&golden_root).expect("golden photos");
    if let Ok(names) = std::env::var(PHOTOS_ENV) {
        let names: Vec<&str> = names.split(',').map(str::trim).collect();
        selected.retain(|photo| names.contains(&photo.name.as_str()));
        assert!(!selected.is_empty(), "{PHOTOS_ENV} matched no photo");
    }

    let mut failures = Vec::new();
    for photo in &selected {
        let input = load_input(photo, &device).expect("input");
        let (_, _, _, _, scene_codes) = pipeline.scene_codes(&input).expect("scene codes");
        let triplane: Vec<f32> = scene_codes
            .to_dtype(DType::F32)
            .and_then(|t| t.to_device(&Device::Cpu))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1())
            .expect("triplane");
        let triplane = diff(&triplane, &load_triplane(photo).expect("golden triplane"))
            .expect("triplane diff");
        eprintln!("{} triplane {triplane:?}", photo.name);
        if triplane.max_abs > tol.triplane_max || triplane.mean_abs > tol.triplane_mean {
            failures.push(format!("{}: triplane {triplane:?}", photo.name));
        }

        for resolution in RESOLUTIONS {
            let grid = pipeline
                .neural
                .build_density_grid_cpu(&pipeline, &scene_codes, resolution, ISO_LEVEL, QUERY_CHUNK)
                .expect("density grid");
            let golden_grid = load_grid(photo, resolution).expect("golden grid");
            let grid_cmp = compare_grids(&grid.density_values, &golden_grid).expect("grid diff");
            let mesh = pipeline.geometry.assemble_cpu(&grid).expect("mesh");
            let ours = Mesh::from_flat(&mesh.vertices, &mesh.faces).expect("mesh buffers");
            let golden_mesh = read_ply(&photo.mesh_path(resolution)).expect("golden mesh");
            let mesh_cmp = compare_meshes(&ours, &golden_mesh, resolution);
            let cell = mesh_cmp.cell;
            eprintln!(
                "{} {resolution}: grid {grid_cmp:?}; mesh chamfer {:.3} cells, hausdorff {:.2} cells, \
                 bounds {:.2} cells, {} vs {} vertices, closed {} (golden {})",
                photo.name,
                mesh_cmp.chamfer_mean / f64::from(cell),
                mesh_cmp.hausdorff / cell,
                mesh_cmp.bounds_max_delta / cell,
                mesh_cmp.ours.vertices,
                mesh_cmp.golden.vertices,
                mesh_cmp.ours.closed,
                mesh_cmp.golden.closed,
            );
            let within = grid_cmp.log_density.max_abs <= tol.log_density_max
                && grid_cmp.inside_mismatch <= tol.inside_mismatch
                && grid_cmp.inside_iou >= tol.inside_iou
                && mesh_cmp.chamfer_mean <= tol.chamfer_cells * f64::from(cell)
                && mesh_cmp.hausdorff <= tol.hausdorff_cells * cell
                && mesh_cmp.bounds_max_delta <= tol.bounds_cells * cell
                && (mesh_cmp.ours.vertices as f64 / mesh_cmp.golden.vertices as f64 - 1.0).abs()
                    <= tol.vertex_share;
            if !within {
                failures.push(format!(
                    "{} {resolution}: grid {grid_cmp:?}, mesh {mesh_cmp:?}",
                    photo.name
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "outside tolerance:\n{}",
        failures.join("\n")
    );
}

#[test]
fn triposr_f32_matches_golden_on_wgpu() {
    run(
        "LUX3D_TRIPOSR_F32_PACKAGE_DIR",
        TripoSrPrecision::F32,
        &Tolerances {
            triplane_max: 0.05,
            triplane_mean: 0.002,
            log_density_max: 0.005,
            inside_mismatch: 1e-6,
            inside_iou: 0.9999,
            chamfer_cells: 0.005,
            hausdorff_cells: 0.25,
            bounds_cells: 0.01,
            vertex_share: 0.01,
        },
    );
}

#[test]
fn triposr_f16_matches_golden_on_wgpu() {
    run(
        "LUX3D_TRIPOSR_F16_PACKAGE_DIR",
        TripoSrPrecision::F16,
        &Tolerances {
            triplane_max: 30.0,
            triplane_mean: 1.0,
            log_density_max: 1.0,
            inside_mismatch: 1e-4,
            inside_iou: 0.99,
            chamfer_cells: 0.05,
            hausdorff_cells: 4.0,
            bounds_cells: 0.15,
            vertex_share: 0.01,
        },
    );
}
