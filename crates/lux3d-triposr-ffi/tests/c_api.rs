// SPDX-License-Identifier: Apache-2.0
//! The C API end to end, through the same symbols a C caller links.
//!
//! Needs `LUX3D_TRIPOSR_PACKAGE_DIR` (a canonical TripoSR package) and
//! `LUX3D_TRIPOSR_INPUT` (an `input.safetensors` with tensor `image`,
//! `[1, 3, 512, 512]`); skipped, with the reason, when either is unset. On the
//! iOS Simulator, pass them as `SIMCTL_CHILD_<name>` to `xcrun simctl spawn`.
//! `LUX3D_TRIPOSR_PRECISION` is 0 (F32, default), 1 (F16) or 2 (auto).
//! The end-to-end test needs the `wgpu` feature:
//! `cargo test -p lux3d-triposr-ffi --features wgpu`.

use std::ffi::{CStr, CString};
use std::ptr;

#[cfg(feature = "wgpu")]
use candle_core::{DType, Device};
use lux3d_triposr_ffi::*;

fn last_error() -> String {
    unsafe {
        let message = lux3d_triposr_last_error();
        if message.is_null() {
            String::new()
        } else {
            CStr::from_ptr(message).to_string_lossy().into_owned()
        }
    }
}

#[cfg(not(feature = "wgpu"))]
#[test]
fn open_without_wgpu_fails_with_the_reason() {
    let dir = CString::new("/nonexistent").unwrap();
    let handle = unsafe { lux3d_triposr_open(dir.as_ptr(), ptr::null()) };
    assert!(handle.is_null());
    assert!(
        last_error().contains("without its `wgpu` feature"),
        "{}",
        last_error()
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn opens_runs_and_frees() {
    let (Some(package), Some(input)) = (
        std::env::var_os("LUX3D_TRIPOSR_PACKAGE_DIR"),
        std::env::var_os("LUX3D_TRIPOSR_INPUT"),
    ) else {
        eprintln!("skipped: set LUX3D_TRIPOSR_PACKAGE_DIR and LUX3D_TRIPOSR_INPUT");
        return;
    };
    let precision = std::env::var("LUX3D_TRIPOSR_PRECISION")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let image: Vec<f32> = candle_core::safetensors::load(&input, &Device::Cpu)
        .expect("input safetensors")
        .remove("image")
        .expect("tensor `image`")
        .to_dtype(DType::F32)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1())
        .expect("image values");
    assert_eq!(image.len(), 3 * 512 * 512);

    let dir = CString::new(package.to_str().expect("UTF-8 path")).unwrap();
    let options = Lux3dTripoSrOptions {
        precision,
        per_stage: 1,
        attention_mib: 32,
    };
    let handle = unsafe { lux3d_triposr_open(dir.as_ptr(), &options) };
    assert!(!handle.is_null(), "open failed: {}", last_error());

    let mut output = std::mem::MaybeUninit::<Lux3dTripoSrOutput>::uninit();
    let input = Lux3dTripoSrInput {
        image_path: ptr::null(),
        image: image.as_ptr(),
        resolution: 128,
    };
    let status = unsafe { lux3d_triposr_run(handle, &input, output.as_mut_ptr()) };
    assert_eq!(status, 0, "run failed: {}", last_error());
    let mut output = unsafe { output.assume_init() };
    eprintln!(
        "triplane {} values, {} vertices, {} faces, f16 {}, neural {:.2}s, mesh {:.2}s",
        output.triplane_len,
        output.vertex_count,
        output.face_count,
        output.compute_f16,
        output.neural_seconds,
        output.mesh_seconds
    );
    assert_eq!(output.triplane_len, 3 * 40 * 64 * 64);
    assert!(output.vertex_count > 1000 && output.face_count > 1000);
    let triplane = unsafe { std::slice::from_raw_parts(output.triplane, output.triplane_len) };
    assert!(triplane.iter().all(|v| v.is_finite()));

    let bad = Lux3dTripoSrInput {
        image_path: ptr::null(),
        image: ptr::null(),
        resolution: 0,
    };
    let mut empty = std::mem::MaybeUninit::<Lux3dTripoSrOutput>::uninit();
    assert_ne!(
        unsafe { lux3d_triposr_run(handle, &bad, empty.as_mut_ptr()) },
        0
    );
    assert!(last_error().contains("exactly one"), "{}", last_error());

    for resolution in [1, 513] {
        let too_fine = Lux3dTripoSrInput {
            image_path: ptr::null(),
            image: image.as_ptr(),
            resolution,
        };
        let mut rejected = std::mem::MaybeUninit::<Lux3dTripoSrOutput>::uninit();
        assert_ne!(
            unsafe { lux3d_triposr_run(handle, &too_fine, rejected.as_mut_ptr()) },
            0
        );
        assert!(last_error().contains("2 to 512"), "{}", last_error());
    }

    unsafe {
        lux3d_triposr_output_free(&mut output);
        lux3d_triposr_output_free(empty.as_mut_ptr());
        lux3d_triposr_close(handle);
    }
    assert!(output.triplane.is_null() && output.vertices.is_null());
}
