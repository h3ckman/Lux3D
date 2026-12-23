// SPDX-License-Identifier: Apache-2.0
//! Probe (not merged): GEMM through wgpu's cooperative matrices (Metal
//! simdgroup_matrix, 8x8 tiles) against TripoSR's shapes.
//!
//! `coop_probe [f16|f32] [iters]`. Each workgroup of 128 threads (4 Apple
//! simdgroups of 32) computes a 64x64 tile of C = A x B (row-major A: MxK,
//! B: KxN, C: MxN in f32), staging 64x32 / 32x64 panels in workgroup memory;
//! each simdgroup owns a 32x32 block = 4x4 accumulators of 8x8.
//!
//! `f32`: f32 in and out. `f16acc`: f16 in, f16 accumulate. `f16` (f16 in,
//! f32 accumulate) fails Metal compilation through naga 29; wgpu 30 added it
//! (gfx-rs/wgpu#9629). The loads and stores use `coopLoad` / `coopStore` on
//! row-major data because naga 29 passes WGSL's row-major flag straight into
//! Metal's `transpose` argument, so the `T` forms come out transposed there;
//! naga 31 negates it. Under wgpu 31 these become `coopLoadT` / `coopStoreT`.
//! Measured on an M3 Max (30-core GPU), under unknown load (provisional):
//! f16acc 5.0-6.2 TFLOP/s on TripoSR's GEMM shapes, f32 0.7-1.9.

use std::time::Instant;

use anyhow::{Context, bail};
use wgpu::util::DeviceExt;

fn shader(elem: &str) -> String {
    let (enable, ty, acc) = match elem {
        "f16" => ("enable f16;\n", "f16", "f32"),
        "f16acc" => ("enable f16;\n", "f16", "f16"),
        _ => ("", "f32", "f32"),
    };
    let mut decl = String::new();
    let mut mma = String::new();
    let mut store = String::new();
    for i in 0..4 {
        for j in 0..4 {
            decl.push_str(&format!(
                "    var acc{i}{j} = coopLoad<coop_mat8x8<{acc}, C>>(&sc[0], BN);\n"
            ));
            mma.push_str(&format!(
                "            acc{i}{j} = coopMultiplyAdd(a{i}, b{j}, acc{i}{j});\n"
            ));
            store.push_str(&format!(
                "    coopStore(acc{i}{j}, &sc[(sg_r + {i}u * 8u) * BN + sg_c + {j}u * 8u], BN);\n"
            ));
        }
    }
    let mut loads = String::new();
    for i in 0..4 {
        loads.push_str(&format!(
            "            let a{i} = coopLoad<coop_mat8x8<{ty}, A>>(&sa[(sg_r + {i}u * 8u) * BK + kk * 8u], BK);\n"
        ));
    }
    for j in 0..4 {
        loads.push_str(&format!(
            "            let b{j} = coopLoad<coop_mat8x8<{ty}, B>>(&sb[(kk * 8u) * BN + sg_c + {j}u * 8u], BN);\n"
        ));
    }
    format!(
        r#"{enable}enable wgpu_cooperative_matrix;

struct Params {{ m: u32, n: u32, k: u32, pad: u32 }};
@group(0) @binding(0) var<storage, read> a: array<{ty}>;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 32u;
var<workgroup> sa: array<{ty}, 2048>;
var<workgroup> sb: array<{ty}, 2048>;
var<workgroup> sc: array<{acc}, 4096>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{
    let row0 = wg.y * BM;
    let col0 = wg.x * BN;
    let sg = tid / 32u;
    let sg_r = (sg / 2u) * 32u;
    let sg_c = (sg % 2u) * 32u;
    for (var i = 0u; i < 32u; i++) {{
        sc[tid * 32u + i] = {acc}(0.0);
    }}
    workgroupBarrier();
{decl}
    for (var k0 = 0u; k0 < p.k; k0 += BK) {{
        workgroupBarrier();
        for (var i = 0u; i < 16u; i++) {{
            let e = tid * 16u + i;
            let ar = e / BK;
            let ac = e % BK;
            sa[e] = a[(row0 + ar) * p.k + k0 + ac];
            let br = e / BN;
            let bc = e % BN;
            sb[e] = b[(k0 + br) * p.n + col0 + bc];
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < 4u; kk++) {{
{loads}{mma}        }}
    }}
    workgroupBarrier();
{store}    workgroupBarrier();
    for (var i = 0u; i < 32u; i++) {{
        let e = tid * 32u + i;
        let r = e / BN;
        let cc = e % BN;
        c[(row0 + r) * p.n + col0 + cc] = f32(sc[e]);
    }}
}}
"#
    )
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        return sign; // flush tiny values (the probe's data stays in [-1, 1])
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut half = sign as u32 | ((exp as u32) << 10) | (mant >> 13);
    let rest = mant & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (half & 1) == 1) {
        half += 1;
    }
    half as u16
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        return f32::from_bits(sign);
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu() -> anyhow::Result<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let features = adapter.features();
    eprintln!(
        "adapter {} ({:?}); cooperative matrix {}, f16 {}, subgroup {}",
        info.name,
        info.backend,
        features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
        features.contains(wgpu::Features::SHADER_F16),
        features.contains(wgpu::Features::SUBGROUP)
    );
    let required = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX | wgpu::Features::SHADER_F16;
    if !features.contains(required) {
        bail!("adapter lacks cooperative matrix or f16");
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("coop-probe"),
        required_features: required,
        required_limits: adapter.limits(),
        // SAFETY: an experimental feature the adapter advertises; probe only.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))?;
    Ok(Gpu { device, queue })
}

/// Returns (seconds per GEMM, C).
fn gemm(
    gpu: &Gpu,
    pipeline: &wgpu::ComputePipeline,
    elem: &str,
    (m, k, n): (u32, u32, u32),
    a: &[f32],
    b: &[f32],
    iters: u32,
) -> anyhow::Result<(f64, Vec<f32>)> {
    let to_bytes = |v: &[f32]| -> Vec<u8> {
        if elem.starts_with("f16") {
            v.iter()
                .flat_map(|x| f32_to_f16_bits(*x).to_le_bytes())
                .collect()
        } else {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }
    };
    let dev = &gpu.device;
    let usage = wgpu::BufferUsages::STORAGE;
    let a_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &to_bytes(a),
        usage,
    });
    let b_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &to_bytes(b),
        usage,
    });
    let c_bytes = (m * n * 4) as u64;
    let c_buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: c_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params: Vec<u8> = [m, n, k, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let p_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &params,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: a_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: c_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: p_buf.as_entire_binding(),
            },
        ],
    });
    let run = |count: u32| -> anyhow::Result<f64> {
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            for _ in 0..count {
                pass.dispatch_workgroups(n / 64, m / 64, 1);
            }
        }
        let start = Instant::now();
        gpu.queue.submit([enc.finish()]);
        dev.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(start.elapsed().as_secs_f64())
    };
    run(1)?;
    let secs = run(iters)? / iters as f64;

    let read = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: c_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&c_buf, 0, &read, 0, c_bytes);
    gpu.queue.submit([enc.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    dev.poll(wgpu::PollType::wait_indefinitely())?;
    let c: Vec<f32> = read
        .slice(..)
        .get_mapped_range()
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    Ok((secs, c))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let elem = args.get(1).map_or("f16", String::as_str).to_owned();
    let iters: u32 = args.get(2).map_or(Ok(20), |v| v.parse())?;
    let gpu = gpu()?;
    let code = shader(&elem);
    if std::env::var_os("COOP_PROBE_DUMP").is_some() {
        println!("{code}");
    }
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("coop-gemm"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("coop-gemm"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    // Correctness on a small shape, against an f64 CPU product of the same
    // (rounded) inputs.
    let mut seed = 1u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    };
    let (m, k, n) = (128u32, 96u32, 192u32);
    let round = |x: f32| {
        if elem.starts_with("f16") {
            f16_bits_to_f32(f32_to_f16_bits(x))
        } else {
            x
        }
    };
    let a: Vec<f32> = (0..m * k).map(|_| round(rand())).collect();
    let b: Vec<f32> = (0..k * n).map(|_| round(rand())).collect();
    let (_, c) = gemm(&gpu, &pipeline, &elem, (m, k, n), &a, &b, 1).context("small gemm")?;
    let mut max_err = 0f64;
    for i in 0..m as usize {
        for j in 0..n as usize {
            let mut s = 0f64;
            for t in 0..k as usize {
                s += f64::from(a[i * k as usize + t]) * f64::from(b[t * n as usize + j]);
            }
            max_err = max_err.max((s - f64::from(c[i * n as usize + j])).abs());
        }
    }
    println!("{elem}: max |error| on 128x96x192 = {max_err:.2e}");

    for (label, (m, k, n)) in [
        (
            "transformer proj 3072x1024x1024",
            (3072u32, 1024u32, 1024u32),
        ),
        ("transformer ff up 3072x1024x8192", (3072, 1024, 8192)),
        ("transformer ff down 3072x4096x1024", (3072, 4096, 1024)),
        ("encoder mlp up 1088x768x3072", (1088, 768, 3072)),
    ] {
        let a: Vec<f32> = (0..m * k).map(|_| rand()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rand()).collect();
        let (secs, _) = gemm(&gpu, &pipeline, &elem, (m, k, n), &a, &b, iters)?;
        let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
        println!(
            "{elem}: {label:<36} {:8.2} ms {:8.0} GFLOP/s",
            secs * 1e3,
            flops / secs / 1e9
        );
    }
    Ok(())
}
