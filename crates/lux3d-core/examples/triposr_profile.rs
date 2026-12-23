// SPDX-License-Identifier: Apache-2.0
//! Profiling probe for TripoSR's encoder and transformer on wgpu (not merged).
//!
//! ```text
//! triposr_profile stages --package <dir> --input <input.safetensors> \
//!     [--precision f32|f16] [--residency resident|per-stage] [--runs 3]
//! triposr_profile matmul [--dtype f32|f16] [--iters 20]
//! ```
//!
//! `stages` times the image tokenizer alone and the whole `scene_codes`
//! (tokenizer + transformer + upsampler), after a warm-up run, with a device
//! sync around each. With `CANDLE_WGPU_GPU_PROFILE=1` it also prints Candle's
//! per-kernel GPU time (timestamp queries, one pass per dispatch) for each.
//! `matmul` times TripoSR's matmul shapes alone.
//!
//! `triposr_profile_f16_attention.patch` (beside this file) is the experiment
//! that runs TripoSR's attention matmuls in F16 when `LUX3D_EXP_F16_ATTN` is
//! set: apply it with `git apply` to measure, then revert. Results and the
//! report: h3ckman/sampo-3d#73 (timings provisional: measured under load).

use std::time::Instant;

use anyhow::{Context, bail};
use candle_core::{DType, Device, Tensor};
use lux3d_core::ModelAssetOptions;
use lux3d_core::runtime::{TripoSrOptions, TripoSrPipeline, TripoSrPrecision, TripoSrResidency};
use serde_json::{Value, json};

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

type Profile = std::collections::HashMap<&'static str, (u64, f64)>;

fn snapshot() -> Profile {
    candle_core::wgpu_gpu_profile_report()
        .unwrap_or_default()
        .into_iter()
        .map(|(name, count, ms)| (name, (count, ms)))
        .collect()
}

/// Candle resolves timestamps only once ~1024 dispatches are pending; queue
/// enough of a kernel TripoSR never runs (cumsum) to force the drain.
fn flush_profile(device: &Device) -> anyhow::Result<()> {
    let t = Tensor::ones(16, DType::F32, device)?;
    for _ in 0..1100 {
        let _ = t.cumsum(0)?;
    }
    device.synchronize()?;
    Ok(())
}

fn diff(after: &Profile, before: &Profile) -> Value {
    let mut rows: Vec<(&str, u64, f64)> = after
        .iter()
        .filter(|(name, _)| !name.contains("cumsum"))
        .map(|(name, (count, ms))| {
            let (c0, m0) = before.get(name).copied().unwrap_or((0, 0.0));
            (*name, count - c0, ms - m0)
        })
        .filter(|(_, count, _)| *count > 0)
        .collect();
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    let total_ms: f64 = rows.iter().map(|r| r.2).sum();
    let dispatches: u64 = rows.iter().map(|r| r.1).sum();
    json!({
        "gpu_ms": total_ms,
        "dispatches": dispatches,
        "kernels": rows.iter().map(|(n, c, m)| json!([n, c, m])).collect::<Vec<_>>(),
    })
}

fn stages(args: &[String]) -> anyhow::Result<()> {
    let package = arg(args, "--package").context("--package")?;
    let input = arg(args, "--input").context("--input")?;
    let runs: usize = arg(args, "--runs").map_or(Ok(3), |v| v.parse())?;
    let options = TripoSrOptions {
        precision: match arg(args, "--precision").as_deref().unwrap_or("f32") {
            "f32" => TripoSrPrecision::F32,
            "f16" => TripoSrPrecision::F16,
            other => bail!("--precision f32|f16, not {other}"),
        },
        residency: match arg(args, "--residency").as_deref().unwrap_or("resident") {
            "resident" => TripoSrResidency::Resident,
            "per-stage" => TripoSrResidency::PerStage,
            other => bail!("--residency resident|per-stage, not {other}"),
        },
        max_attention_scores_bytes: arg(args, "--attention-mib")
            .map(|v| v.parse::<usize>().map(|m| m << 20))
            .transpose()?,
    };
    let device = Device::new_wgpu(0)?;
    let profiling = std::env::var_os("CANDLE_WGPU_GPU_PROFILE").is_some_and(|v| v != "0");
    let pipeline = TripoSrPipeline::load_with_options(
        ModelAssetOptions {
            canonical_dir: Some(package.into()),
            cache_dir: None,
        },
        options,
    )?;
    let image = candle_core::safetensors::load(&input, &Device::Cpu)?
        .remove("image")
        .context("tensor `image`")?
        .to_dtype(DType::F32)?
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .unsqueeze(1)?
        .to_device(&device)?;

    // Warm-up: compiles pipelines and, when resident, uploads the weights.
    let start = Instant::now();
    pipeline.scene_codes(&image)?;
    device.synchronize()?;
    let warmup_s = start.elapsed().as_secs_f64();
    if profiling {
        flush_profile(&device)?;
    }

    let mut encoder_s = Vec::new();
    let mut total_s = Vec::new();
    let mut encoder_profile = Value::Null;
    let mut total_profile = Value::Null;
    for run in 0..runs {
        let before = snapshot();
        let start = Instant::now();
        let tokens = pipeline.image_tokens(&image)?;
        device.synchronize()?;
        encoder_s.push(start.elapsed().as_secs_f64());
        drop(tokens);
        if profiling {
            flush_profile(&device)?;
            if run == 0 {
                encoder_profile = diff(&snapshot(), &before);
            }
        }

        let before = snapshot();
        let start = Instant::now();
        let out = pipeline.scene_codes(&image)?;
        device.synchronize()?;
        total_s.push(start.elapsed().as_secs_f64());
        drop(out);
        if profiling {
            flush_profile(&device)?;
            if run == 0 {
                total_profile = diff(&snapshot(), &before);
            }
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "options": format!("{options:?}"),
            "compute_dtype": format!("{:?}", pipeline.compute_dtype(&device)?),
            "profiling": profiling,
            "warmup_s": warmup_s,
            "encoder_s_median": median(&mut encoder_s),
            "scene_codes_s_median": median(&mut total_s),
            "encoder_s": encoder_s,
            "scene_codes_s": total_s,
            "encoder_profile": encoder_profile,
            "scene_codes_profile": total_profile,
        }))?
    );
    Ok(())
}

fn matmul(args: &[String]) -> anyhow::Result<()> {
    let dtype = match arg(args, "--dtype").as_deref().unwrap_or("f32") {
        "f32" => DType::F32,
        "f16" => DType::F16,
        other => bail!("--dtype f32|f16, not {other}"),
    };
    let iters: usize = arg(args, "--iters").map_or(Ok(20), |v| v.parse())?;
    let device = Device::new_wgpu(0)?;
    // (label, batch, m, k, n, weight-style: B given as [n, k] and transposed)
    let shapes = [
        ("encoder qkv/out 1025x768x768", 1, 1025, 768, 768, true),
        ("encoder mlp up 1025x768x3072", 1, 1025, 768, 3072, true),
        ("transformer proj 3072x1024x1024", 1, 3072, 1024, 1024, true),
        (
            "transformer ff up 3072x1024x8192",
            1,
            3072,
            1024,
            8192,
            true,
        ),
        (
            "transformer ff down 3072x4096x1024",
            1,
            3072,
            4096,
            1024,
            true,
        ),
        (
            "self-attn scores 16x3072x64x3072",
            16,
            3072,
            64,
            3072,
            false,
        ),
        (
            "self-attn values 16x3072x3072x64",
            16,
            3072,
            3072,
            64,
            false,
        ),
        (
            "cross-attn scores 16x3072x64x1025",
            16,
            3072,
            64,
            1025,
            false,
        ),
    ];
    let mut rows = Vec::new();
    for (label, batch, m, k, n, weight) in shapes {
        let a = Tensor::randn(0f32, 1.0, (batch, m, k), &device)?.to_dtype(dtype)?;
        let b = if weight {
            Tensor::randn(0f32, 1.0, (n, k), &device)?.to_dtype(dtype)?
        } else {
            Tensor::randn(0f32, 1.0, (batch, k, n), &device)?.to_dtype(dtype)?
        };
        let run = || -> candle_core::Result<Tensor> {
            if weight {
                a.broadcast_matmul(&b.t()?)
            } else {
                a.matmul(&b)
            }
        };
        run()?;
        device.synchronize()?;
        let start = Instant::now();
        for _ in 0..iters {
            run()?;
        }
        device.synchronize()?;
        let secs = start.elapsed().as_secs_f64() / iters as f64;
        let flops = 2.0 * (batch * m * k * n) as f64;
        rows.push(json!({
            "shape": label,
            "ms": secs * 1e3,
            "gflops": flops / secs / 1e9,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "dtype": format!("{dtype:?}"),
            "coop": std::env::var("CANDLE_WGPU_COOP_MATMUL").ok(),
            "rows": rows,
            "profile": candle_core::wgpu_gpu_profile_report().map(|r| r
                .into_iter()
                .map(|(n, c, m)| json!([n, c, m]))
                .collect::<Vec<_>>()),
        }))?
    );
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("stages") => stages(&args),
        Some("matmul") => matmul(&args),
        _ => bail!("usage: triposr_profile stages|matmul ..."),
    }
}
