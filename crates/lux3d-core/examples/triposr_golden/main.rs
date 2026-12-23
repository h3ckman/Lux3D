// SPDX-License-Identifier: Apache-2.0
//! Run TripoSR from golden inputs and compare it with the golden outputs.
//!
//! ```text
//! triposr_golden --package <dir> --golden <dir> [--photo <name>]... \
//!     [--mode parity|run] [--resolutions 192,256] [--device wgpu|cpu] \
//!     [--precision f32|f16|auto] [--residency resident|per-stage] \
//!     [--attention-mib <n>] [--chunk 32768] [--probe-frame] [--json <file>]
//! ```
//!
//! `--golden` is the folder holding `examples-v0/` (see `golden.rs`).
//! `parity` builds each density grid in full and compares the triplane, the
//! grids and the meshes marched from them. `run` takes the production path
//! (`extract_mesh`, slab by slab, with vertex colors) at the first resolution
//! and compares only its mesh: use it, one photo per process, for time and
//! peak memory. Nothing is downloaded: `--package` is required.

mod golden;

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, bail};
use candle_core::{DType, Device};
use lux3d_core::ModelAssetOptions;
use lux3d_core::runtime::{TripoSrOptions, TripoSrPipeline, TripoSrPrecision, TripoSrResidency};
use serde_json::{Value, json};

use golden::{
    ISO_LEVEL, Mesh, Photo, compare_grids, compare_meshes, diff, load_grid, load_input,
    load_triplane, photos, read_ply,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Parity,
    Run,
}

struct Args {
    package: PathBuf,
    golden: PathBuf,
    photos: Vec<String>,
    mode: Mode,
    resolutions: Vec<u32>,
    device: String,
    options: TripoSrOptions,
    chunk: usize,
    probe_frame: bool,
    json: Option<PathBuf>,
}

fn parse_args() -> anyhow::Result<Args> {
    let mut args = std::env::args().skip(1);
    let (mut package, mut golden_root, mut json_path) = (None, None, None);
    let mut out = Args {
        package: PathBuf::new(),
        golden: PathBuf::new(),
        photos: Vec::new(),
        mode: Mode::Parity,
        resolutions: vec![192, 256],
        device: "wgpu".to_owned(),
        options: TripoSrOptions::default(),
        chunk: 32768,
        probe_frame: false,
        json: None,
    };
    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--package" => package = Some(PathBuf::from(value()?)),
            "--golden" => golden_root = Some(PathBuf::from(value()?)),
            "--photo" => out.photos.push(value()?),
            "--mode" => {
                out.mode = match value()?.as_str() {
                    "parity" => Mode::Parity,
                    "run" => Mode::Run,
                    other => bail!("--mode must be parity or run, not {other}"),
                }
            }
            "--resolutions" => {
                out.resolutions = value()?
                    .split(',')
                    .map(|r| r.trim().parse::<u32>().context("--resolutions"))
                    .collect::<anyhow::Result<_>>()?
            }
            "--device" => out.device = value()?,
            "--precision" => {
                out.options.precision = match value()?.as_str() {
                    "f32" => TripoSrPrecision::F32,
                    "f16" => TripoSrPrecision::F16,
                    "auto" => TripoSrPrecision::Auto,
                    other => bail!("--precision must be f32, f16 or auto, not {other}"),
                }
            }
            "--residency" => {
                out.options.residency = match value()?.as_str() {
                    "resident" => TripoSrResidency::Resident,
                    "per-stage" => TripoSrResidency::PerStage,
                    other => bail!("--residency must be resident or per-stage, not {other}"),
                }
            }
            "--attention-mib" => {
                let mib: usize = value()?.parse().context("--attention-mib")?;
                out.options.max_attention_scores_bytes = Some(mib << 20);
            }
            "--chunk" => out.chunk = value()?.parse().context("--chunk")?,
            "--probe-frame" => out.probe_frame = true,
            "--json" => json_path = Some(PathBuf::from(value()?)),
            other => bail!("unknown flag {other}"),
        }
    }
    out.package = package.context("--package <dir> is required; nothing is downloaded")?;
    out.golden = golden_root.context("--golden <dir> is required")?;
    out.json = json_path;
    anyhow::ensure!(!out.resolutions.is_empty(), "--resolutions is empty");
    Ok(out)
}

fn device(name: &str) -> anyhow::Result<Device> {
    Ok(match name {
        "cpu" => Device::Cpu,
        "wgpu" => Device::new_wgpu(0)?,
        other => bail!("--device must be wgpu or cpu, not {other}"),
    })
}

/// The process's current physical memory footprint in bytes (what iOS
/// counts against an app's limit), on Apple platforms.
#[cfg(target_vendor = "apple")]
fn footprint_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u8) -> i32;
    }
    const RUSAGE_INFO_V4: i32 = 4;
    // `rusage_info_v4`: 16 bytes of UUID, then u64 fields; `ri_phys_footprint`
    // is the eighth, at byte 72. The struct is well under 512 bytes.
    let mut buffer = [0u8; 512];
    let ok = unsafe {
        proc_pid_rusage(
            std::process::id() as i32,
            RUSAGE_INFO_V4,
            buffer.as_mut_ptr(),
        )
    };
    (ok == 0).then(|| u64::from_ne_bytes(buffer[72..80].try_into().unwrap()))
}

#[cfg(not(target_vendor = "apple"))]
fn footprint_bytes() -> Option<u64> {
    None
}

fn note_footprint(label: &str) {
    if let Some(bytes) = footprint_bytes() {
        eprintln!("[footprint] {label}: {:.2} GB", bytes as f64 / 1e9);
    }
}

fn secs(start: Instant, device: &Device) -> anyhow::Result<f64> {
    device.synchronize()?;
    Ok(start.elapsed().as_secs_f64())
}

/// The six axis orders, to show which frame the golden meshes use.
fn probe_frame(ours: &Mesh, golden: &Mesh, resolution: u32) -> Value {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let rows: Vec<Value> = orders
        .iter()
        .map(|order| {
            let mapped = ours.mapped(|v| [v[order[0]], v[order[1]], v[order[2]]]);
            let cmp = compare_meshes(&mapped, golden, resolution);
            json!({ "order": order, "chamfer_mean": cmp.chamfer_mean, "hausdorff": cmp.hausdorff })
        })
        .collect();
    Value::Array(rows)
}

fn run_photo(
    args: &Args,
    pipeline: &TripoSrPipeline,
    device: &Device,
    photo: &Photo,
) -> anyhow::Result<Value> {
    let input = load_input(photo, device)?;
    note_footprint("input loaded");
    let start = Instant::now();
    let (_, _, _, _, scene_codes) = pipeline.scene_codes(&input)?;
    let scene_codes_s = secs(start, device)?;
    note_footprint("scene codes");
    let triplane: Vec<f32> = scene_codes
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1()?;
    let triplane_diff = diff(&triplane, &load_triplane(photo)?)?;
    let mut report = json!({
        "photo": photo.name,
        "scene_codes_s": scene_codes_s,
        "triplane": triplane_diff,
        "resolutions": {},
    });

    for &resolution in &args.resolutions {
        let golden_mesh = read_ply(&photo.mesh_path(resolution))?;
        let entry = match args.mode {
            Mode::Parity => {
                let start = Instant::now();
                let grid = pipeline.neural.build_density_grid_cpu(
                    pipeline,
                    &scene_codes,
                    resolution,
                    ISO_LEVEL,
                    args.chunk,
                )?;
                let grid_s = secs(start, device)?;
                note_footprint("grid");
                let grid_cmp = compare_grids(&grid.density_values, &load_grid(photo, resolution)?)?;
                let start = Instant::now();
                let mesh = pipeline.geometry.assemble_cpu(&grid)?;
                let march_s = start.elapsed().as_secs_f64();
                let ours = Mesh::from_flat(&mesh.vertices, &mesh.faces)?;
                let mut entry = json!({
                    "grid_s": grid_s,
                    "march_s": march_s,
                    "grid": grid_cmp,
                    "mesh": compare_meshes(&ours, &golden_mesh, resolution),
                });
                if args.probe_frame {
                    entry["frame_probe"] = probe_frame(&ours, &golden_mesh, resolution);
                }
                entry
            }
            Mode::Run => {
                let start = Instant::now();
                let mesh =
                    pipeline.extract_mesh(&scene_codes, resolution, ISO_LEVEL, args.chunk)?;
                let mesh_s = secs(start, device)?;
                note_footprint("mesh");
                let cpu = pipeline.geometry.cpu_from_buffers(&mesh)?;
                let ours = Mesh::from_flat(&cpu.vertices, &cpu.faces)?;
                json!({
                    "mesh_s": mesh_s,
                    "mesh": compare_meshes(&ours, &golden_mesh, resolution),
                })
            }
        };
        report["resolutions"][resolution.to_string()] = entry;
        if args.mode == Mode::Run {
            break;
        }
    }
    Ok(report)
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    let device = device(&args.device)?;
    let start = Instant::now();
    let pipeline = TripoSrPipeline::load_with_options(
        ModelAssetOptions {
            canonical_dir: Some(args.package.clone()),
            cache_dir: None,
        },
        args.options,
    )?;
    let load_s = start.elapsed().as_secs_f64();
    let mut selected = photos(&args.golden)?;
    if !args.photos.is_empty() {
        selected.retain(|photo| args.photos.contains(&photo.name));
        anyhow::ensure!(
            selected.len() == args.photos.len(),
            "some --photo names aren't in the golden set"
        );
    }
    let mut reports = Vec::new();
    for photo in &selected {
        let report = run_photo(&args, &pipeline, &device, photo)
            .with_context(|| format!("photo {}", photo.name))?;
        println!("{}", serde_json::to_string(&report)?);
        reports.push(report);
    }
    let all = json!({
        "package": args.package,
        "device": args.device,
        "options": format!("{:?}", args.options),
        "compute_dtype": format!("{:?}", pipeline.compute_dtype(&device)?),
        "mode": format!("{:?}", args.mode),
        "chunk": args.chunk,
        "manifest_check_s": load_s,
        "photos": reports,
    });
    if let Some(path) = &args.json {
        std::fs::write(path, serde_json::to_string_pretty(&all)?)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}
