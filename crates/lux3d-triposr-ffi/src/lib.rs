// SPDX-License-Identifier: Apache-2.0
//! C entry point for TripoSR on wgpu, for apps that link a static library
//! (the iOS trial harness). The C API is `include/lux3d_triposr.h`.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use lux3d_core::ModelAssetOptions;
use lux3d_core::runtime::{TripoSrOptions, TripoSrPipeline, TripoSrPrecision, TripoSrResidency};

/// TripoSR's iso level on the activated density.
const ISO_LEVEL: f32 = 25.0;
/// Points per decoder dispatch while meshing (the CLI's measured default).
const QUERY_CHUNK: usize = 32768;
const IMAGE_EDGE: usize = 512;
/// Largest marching-cubes grid accepted (Sampo3D's bound): a 512³ density
/// grid is 512 MiB of F32, and an allocation failure aborts the process.
const MAX_RESOLUTION: u32 = 512;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(message: String) {
    let message = CString::new(message.replace('\0', " ")).expect("no interior NUL");
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(message));
}

/// Runs `body`, turning an error or a panic into the thread's last error.
fn guarded<T>(fallback: T, body: impl FnOnce() -> Result<T, String>) -> T {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => value,
        Ok(Err(message)) => {
            set_error(message);
            fallback
        }
        Err(panic) => {
            let detail = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "unknown panic".to_owned());
            set_error(format!("panic: {detail}"));
            fallback
        }
    }
}

/// Mirrors `Lux3dTripoSrOptions`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Lux3dTripoSrOptions {
    pub precision: u32,
    pub per_stage: u32,
    pub attention_mib: u32,
}

/// Mirrors `Lux3dTripoSrInput`.
#[repr(C)]
pub struct Lux3dTripoSrInput {
    pub image_path: *const c_char,
    pub image: *const f32,
    pub resolution: u32,
}

/// Mirrors `Lux3dTripoSrOutput`.
#[repr(C)]
pub struct Lux3dTripoSrOutput {
    pub triplane: *mut f32,
    pub triplane_len: usize,
    pub vertices: *mut f32,
    pub colors: *mut f32,
    pub vertex_count: usize,
    pub faces: *mut u32,
    pub face_count: usize,
    pub compute_f16: u32,
    pub neural_seconds: f64,
    pub mesh_seconds: f64,
}

impl Lux3dTripoSrOutput {
    const ZEROED: Self = Self {
        triplane: ptr::null_mut(),
        triplane_len: 0,
        vertices: ptr::null_mut(),
        colors: ptr::null_mut(),
        vertex_count: 0,
        faces: ptr::null_mut(),
        face_count: 0,
        compute_f16: 0,
        neural_seconds: 0.0,
        mesh_seconds: 0.0,
    };
}

/// An open package and device (`Lux3dTripoSr`).
pub struct Lux3dTripoSr {
    pipeline: TripoSrPipeline,
    device: Device,
}

fn options_from(raw: Option<&Lux3dTripoSrOptions>) -> Result<TripoSrOptions, String> {
    let Some(raw) = raw else {
        return Ok(TripoSrOptions::default());
    };
    Ok(TripoSrOptions {
        precision: match raw.precision {
            0 => TripoSrPrecision::F32,
            1 => TripoSrPrecision::F16,
            2 => TripoSrPrecision::Auto,
            other => return Err(format!("unknown precision {other}; expected 0, 1 or 2")),
        },
        residency: match raw.per_stage {
            0 => TripoSrResidency::Resident,
            1 => TripoSrResidency::PerStage,
            other => return Err(format!("per_stage must be 0 or 1, not {other}")),
        },
        max_attention_scores_bytes: (raw.attention_mib > 0)
            .then_some((raw.attention_mib as usize) << 20),
    })
}

/// # Safety
/// `package_dir` must be a NUL-terminated UTF-8 path; `options` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lux3d_triposr_open(
    package_dir: *const c_char,
    options: *const Lux3dTripoSrOptions,
) -> *mut Lux3dTripoSr {
    guarded(ptr::null_mut(), || {
        if !cfg!(feature = "wgpu") {
            return Err(
                "this library was built without its `wgpu` feature, so it has no GPU backend"
                    .to_owned(),
            );
        }
        if package_dir.is_null() {
            return Err("package_dir is NULL".to_owned());
        }
        // SAFETY: the caller passes a NUL-terminated string.
        let dir = unsafe { CStr::from_ptr(package_dir) }
            .to_str()
            .map_err(|_| "package_dir is not UTF-8".to_owned())?;
        // SAFETY: the caller passes NULL or a valid options struct.
        let options = options_from(unsafe { options.as_ref() })?;
        let pipeline = TripoSrPipeline::load_with_options(
            ModelAssetOptions {
                canonical_dir: Some(PathBuf::from(dir)),
                cache_dir: None,
            },
            options,
        )
        .map_err(|e| e.to_string())?;
        let device = Device::new_wgpu(0).map_err(|e| format!("no wgpu device: {e}"))?;
        // Resolve the precision now, so an unsupported F16 fails at open.
        pipeline.compute_dtype(&device).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(Lux3dTripoSr { pipeline, device })))
    })
}

fn into_raw<T>(values: Vec<T>) -> (*mut T, usize) {
    let len = values.len();
    if len == 0 {
        return (ptr::null_mut(), 0);
    }
    (Box::into_raw(values.into_boxed_slice()).cast::<T>(), len)
}

/// # Safety
/// `ptr`/`len` must come from `into_raw` and not be freed yet.
unsafe fn free_raw<T>(ptr: *mut T, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: reconstructs the boxed slice `into_raw` leaked.
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)) });
    }
}

fn run(handle: &Lux3dTripoSr, input: &Lux3dTripoSrInput) -> Result<Lux3dTripoSrOutput, String> {
    let Lux3dTripoSr { pipeline, device } = handle;
    if input.resolution == 1 || input.resolution > MAX_RESOLUTION {
        return Err(format!(
            "resolution must be 0 (triplane only) or 2 to {MAX_RESOLUTION}, not {}",
            input.resolution
        ));
    }
    let err = |e: &dyn std::fmt::Display| e.to_string();
    let start = Instant::now();
    let image = match (input.image_path.is_null(), input.image.is_null()) {
        (false, true) => {
            // SAFETY: the caller passes a NUL-terminated string.
            let path = unsafe { CStr::from_ptr(input.image_path) }
                .to_str()
                .map_err(|_| "image_path is not UTF-8".to_owned())?;
            pipeline
                .prepare_inputs_from_path(path.as_ref(), device)
                .map_err(|e| err(&e))?
                .preprocessed_image
        }
        (true, false) => {
            let len = 3 * IMAGE_EDGE * IMAGE_EDGE;
            // SAFETY: the caller passes 3 x 512 x 512 floats.
            let values = unsafe { std::slice::from_raw_parts(input.image, len) };
            Tensor::from_slice(values, (1, 3, IMAGE_EDGE, IMAGE_EDGE), &Device::Cpu)
                .and_then(|t| t.permute((0, 2, 3, 1)))
                .and_then(|t| t.contiguous())
                .and_then(|t| t.unsqueeze(1))
                .and_then(|t| t.to_device(device))
                .map_err(|e| err(&e))?
        }
        _ => return Err("set exactly one of image_path and image".to_owned()),
    };
    let (_, _, _, _, scene_codes) = pipeline.scene_codes(&image).map_err(|e| err(&e))?;
    let triplane: Vec<f32> = scene_codes
        .to_dtype(DType::F32)
        .and_then(|t| t.to_device(&Device::Cpu))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1())
        .map_err(|e| err(&e))?;
    let neural_seconds = start.elapsed().as_secs_f64();
    let compute_f16 = u32::from(pipeline.compute_dtype(device).map_err(|e| err(&e))? == DType::F16);

    let start = Instant::now();
    let (vertices, colors, faces) = if input.resolution == 0 {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        let mesh = pipeline
            .extract_mesh(&scene_codes, input.resolution, ISO_LEVEL, QUERY_CHUNK)
            .map_err(|e| err(&e))?;
        let mesh = pipeline
            .geometry
            .cpu_from_buffers(&mesh)
            .map_err(|e| err(&e))?;
        let faces = mesh
            .faces
            .iter()
            .map(|&i| u32::try_from(i).map_err(|_| format!("face index {i} out of range")))
            .collect::<Result<Vec<u32>, String>>()?;
        (mesh.vertices, mesh.vertex_colors, faces)
    };
    let mesh_seconds = start.elapsed().as_secs_f64();
    if vertices.len() % 3 != 0 || faces.len() % 3 != 0 {
        return Err(format!(
            "mesh buffers aren't triples: {} vertex values, {} face indices",
            vertices.len(),
            faces.len()
        ));
    }
    if colors.len() != vertices.len() {
        return Err(format!(
            "{} color values for {} vertex values",
            colors.len(),
            vertices.len()
        ));
    }
    let (triplane, triplane_len) = into_raw(triplane);
    let (vertices, vertex_values) = into_raw(vertices);
    let (colors, _) = into_raw(colors);
    let (faces, face_values) = into_raw(faces);
    Ok(Lux3dTripoSrOutput {
        triplane,
        triplane_len,
        vertices,
        colors,
        vertex_count: vertex_values / 3,
        faces,
        face_count: face_values / 3,
        compute_f16,
        neural_seconds,
        mesh_seconds,
    })
}

/// # Safety
/// `handle` from `lux3d_triposr_open`; `input` and `output` valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lux3d_triposr_run(
    handle: *mut Lux3dTripoSr,
    input: *const Lux3dTripoSrInput,
    output: *mut Lux3dTripoSrOutput,
) -> i32 {
    if output.is_null() {
        set_error("output is NULL".to_owned());
        return 1;
    }
    // SAFETY: checked non-NULL; the caller owns it.
    unsafe { output.write(Lux3dTripoSrOutput::ZEROED) };
    guarded(1, || {
        // SAFETY: the caller passes a handle from `lux3d_triposr_open` and a
        // valid input, used from one thread at a time.
        let (handle, input) = unsafe { (handle.as_ref(), input.as_ref()) };
        let handle = handle.ok_or("handle is NULL")?;
        let input = input.ok_or("input is NULL")?;
        let result = run(handle, input)?;
        // SAFETY: as above.
        unsafe { output.write(result) };
        Ok(0)
    })
}

/// # Safety
/// `output` NULL, zeroed, or filled by `lux3d_triposr_run` and not freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lux3d_triposr_output_free(output: *mut Lux3dTripoSrOutput) {
    // SAFETY: the caller passes NULL or an output from `lux3d_triposr_run`.
    let Some(out) = (unsafe { output.as_mut() }) else {
        return;
    };
    // SAFETY: each array came from `into_raw` with these lengths.
    unsafe {
        free_raw(out.triplane, out.triplane_len);
        free_raw(out.vertices, out.vertex_count * 3);
        free_raw(out.colors, out.vertex_count * 3);
        free_raw(out.faces, out.face_count * 3);
    }
    *out = Lux3dTripoSrOutput::ZEROED;
}

/// # Safety
/// `handle` NULL or from `lux3d_triposr_open`, not closed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lux3d_triposr_close(handle: *mut Lux3dTripoSr) {
    if !handle.is_null() {
        // SAFETY: the handle came from `Box::into_raw` in `lux3d_triposr_open`.
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lux3d_triposr_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(ptr::null(), |message| message.as_ptr())
    })
}
