// SPDX-License-Identifier: Apache-2.0
//! Compare Lux3D's TripoSR against golden outputs written by a float32
//! PyTorch reference run (one folder per photo).
//!
//! Layout read here, per photo folder `<root>/examples-v0/<photo>/`:
//! - `input.safetensors`: tensor `image`, `[1, 3, 512, 512]`, RGB in `[0, 1]`;
//! - `<photo>.triplane.safetensors`: tensor `triplane`, `[3, 40, 64, 64]`;
//! - `<photo>-<n>.grid.safetensors`: tensor `density`, `[n, n, n]`, TripoSR's
//!   activated density (`exp(raw - 1)`), x slowest and z fastest, sampled on
//!   the corners of `[-0.87, 0.87]^3`; the surface is at 25, inside greater;
//! - `mesh-<n>.ply`: binary little-endian PLY, float x/y/z (plus colors),
//!   triangles as `list uchar int`, in TripoSR's model space.
//!
//! Shared by the `triposr_golden` example and the `wgpu_triposr_golden` test.

#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail, ensure};
use candle_core::{DType, Device, Tensor};

/// TripoSR's iso level on the activated density.
pub const ISO_LEVEL: f32 = 25.0;
/// Half-edge of TripoSR's sampling cube.
pub const RADIUS: f32 = 0.87;

/// One golden photo folder.
#[derive(Debug, Clone)]
pub struct Photo {
    pub name: String,
    pub dir: PathBuf,
}

impl Photo {
    pub fn input_path(&self) -> PathBuf {
        self.dir.join("input.safetensors")
    }

    pub fn triplane_path(&self) -> PathBuf {
        self.dir.join(format!("{}.triplane.safetensors", self.name))
    }

    pub fn grid_path(&self, resolution: u32) -> PathBuf {
        self.dir
            .join(format!("{}-{resolution}.grid.safetensors", self.name))
    }

    pub fn mesh_path(&self, resolution: u32) -> PathBuf {
        self.dir.join(format!("mesh-{resolution}.ply"))
    }
}

/// Every photo folder under `<root>/examples-v0`, sorted by name.
pub fn photos(root: &Path) -> anyhow::Result<Vec<Photo>> {
    let examples = root.join("examples-v0");
    let mut photos = Vec::new();
    for entry in fs::read_dir(&examples)
        .with_context(|| format!("reading golden photos in {}", examples.display()))?
    {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        photos.push(Photo {
            name,
            dir: entry.path(),
        });
    }
    photos.sort_by(|a, b| a.name.cmp(&b.name));
    ensure!(
        !photos.is_empty(),
        "no photo folders in {}",
        examples.display()
    );
    Ok(photos)
}

fn load_tensor(path: &Path, name: &str) -> anyhow::Result<Tensor> {
    let mut tensors = candle_core::safetensors::load(path, &Device::Cpu)
        .with_context(|| format!("reading {}", path.display()))?;
    tensors
        .remove(name)
        .with_context(|| format!("{} has no tensor `{name}`", path.display()))
}

/// The model input as Lux3D wants it: `[1, 1, 512, 512, 3]`, channels last.
pub fn load_input(photo: &Photo, device: &Device) -> anyhow::Result<Tensor> {
    let image = load_tensor(&photo.input_path(), "image")?;
    ensure!(
        image.dims() == [1, 3, 512, 512],
        "{}: expected image [1, 3, 512, 512], got {:?}",
        photo.name,
        image.dims()
    );
    Ok(image
        .to_dtype(DType::F32)?
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .unsqueeze(1)?
        .to_device(device)?)
}

/// The golden triplane, `[3, 40, 64, 64]`, flattened.
pub fn load_triplane(photo: &Photo) -> anyhow::Result<Vec<f32>> {
    let triplane = load_tensor(&photo.triplane_path(), "triplane")?;
    ensure!(
        triplane.dims() == [3, 40, 64, 64],
        "{}: expected triplane [3, 40, 64, 64], got {:?}",
        photo.name,
        triplane.dims()
    );
    Ok(triplane.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
}

/// The golden activated-density grid, flattened (x slowest, z fastest).
pub fn load_grid(photo: &Photo, resolution: u32) -> anyhow::Result<Vec<f32>> {
    let grid = load_tensor(&photo.grid_path(resolution), "density")?;
    let n = resolution as usize;
    ensure!(
        grid.dims() == [n, n, n],
        "{}: expected density [{n}, {n}, {n}], got {:?}",
        photo.name,
        grid.dims()
    );
    Ok(grid.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
}

/// Largest and mean absolute difference.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Diff {
    pub max_abs: f32,
    pub mean_abs: f32,
}

pub fn diff(ours: &[f32], golden: &[f32]) -> anyhow::Result<Diff> {
    ensure!(
        ours.len() == golden.len(),
        "length mismatch: {} vs {}",
        ours.len(),
        golden.len()
    );
    let mut max_abs = 0f32;
    let mut sum = 0f64;
    for (&a, &b) in ours.iter().zip(golden) {
        let d = (a - b).abs();
        ensure!(d.is_finite(), "non-finite difference ({a} vs {b})");
        max_abs = max_abs.max(d);
        sum += f64::from(d);
    }
    Ok(Diff {
        max_abs,
        mean_abs: (sum / ours.len().max(1) as f64) as f32,
    })
}

/// A density grid against the golden one.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct GridComparison {
    /// On the activated density itself, which spans orders of magnitude.
    pub density: Diff,
    /// On `ln(density)`, the decoder's raw output minus its bias: a relative
    /// measure that doesn't grow with the density's size.
    pub log_density: Diff,
    /// Samples inside the surface (`density > 25`) in one grid but not the
    /// other, as a share of all samples.
    pub inside_mismatch: f64,
    /// Intersection over union of the two grids' inside samples.
    pub inside_iou: f64,
}

pub fn compare_grids(ours: &[f32], golden: &[f32]) -> anyhow::Result<GridComparison> {
    let density = diff(ours, golden)?;
    let log = |values: &[f32]| -> Vec<f32> {
        values
            .iter()
            .map(|v| v.max(f32::MIN_POSITIVE).ln())
            .collect()
    };
    let log_density = diff(&log(ours), &log(golden))?;
    let (mut both, mut either, mut mismatch) = (0u64, 0u64, 0u64);
    for (&a, &b) in ours.iter().zip(golden) {
        let (ia, ib) = (a > ISO_LEVEL, b > ISO_LEVEL);
        both += u64::from(ia && ib);
        either += u64::from(ia || ib);
        mismatch += u64::from(ia != ib);
    }
    Ok(GridComparison {
        density,
        log_density,
        inside_mismatch: mismatch as f64 / ours.len().max(1) as f64,
        inside_iou: if either == 0 {
            1.0
        } else {
            both as f64 / either as f64
        },
    })
}

/// A triangle mesh in model units.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

impl Mesh {
    /// From Lux3D's flat buffers.
    pub fn from_flat(vertices: &[f32], faces: &[i64]) -> anyhow::Result<Self> {
        ensure!(
            vertices.len() % 3 == 0 && faces.len() % 3 == 0,
            "ragged mesh buffers"
        );
        let count = vertices.len() / 3;
        let mut out = Mesh {
            vertices: vertices
                .chunks_exact(3)
                .map(|v| [v[0], v[1], v[2]])
                .collect(),
            faces: Vec::with_capacity(faces.len() / 3),
        };
        for f in faces.chunks_exact(3) {
            let mut tri = [0u32; 3];
            for (slot, &index) in tri.iter_mut().zip(f) {
                ensure!(
                    (0..count as i64).contains(&index),
                    "face index {index} out of range"
                );
                *slot = index as u32;
            }
            out.faces.push(tri);
        }
        Ok(out)
    }

    /// The same mesh with every vertex mapped through `map`.
    pub fn mapped(&self, map: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
        Mesh {
            vertices: self.vertices.iter().copied().map(map).collect(),
            faces: self.faces.clone(),
        }
    }
}

/// Reads the binary little-endian PLY the golden set uses: a `vertex`
/// element whose first three properties are float x, y, z, then any other
/// fixed-size scalar properties, and a `face` element with one
/// `list uchar int|uint` property.
pub fn read_ply(path: &Path) -> anyhow::Result<Mesh> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let header_end = bytes
        .windows(11)
        .position(|w| w == b"end_header\n")
        .context("PLY has no end_header")?
        + 11;
    let header = std::str::from_utf8(&bytes[..header_end]).context("PLY header is not UTF-8")?;
    ensure!(
        header.contains("format binary_little_endian 1.0"),
        "{}: only binary little-endian PLY is supported",
        path.display()
    );
    let (mut vertex_count, mut face_count) = (0usize, 0usize);
    let mut vertex_props: Vec<(String, usize)> = Vec::new();
    let mut element = "";
    for line in header.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["element", "vertex", n] => {
                element = "vertex";
                vertex_count = n.parse()?;
            }
            ["element", "face", n] => {
                element = "face";
                face_count = n.parse()?;
            }
            ["element", ..] => bail!("{}: unexpected element `{line}`", path.display()),
            ["property", "list", count, index, _] if element == "face" => ensure!(
                *count == "uchar" && (*index == "int" || *index == "uint"),
                "{}: unsupported face list `{line}`",
                path.display()
            ),
            ["property", ty, name] if element == "vertex" => {
                let size = match *ty {
                    "float" | "float32" | "int" | "uint" | "int32" | "uint32" => 4,
                    "double" | "float64" => 8,
                    "uchar" | "char" | "uint8" | "int8" => 1,
                    "short" | "ushort" | "int16" | "uint16" => 2,
                    other => bail!("{}: unsupported property type {other}", path.display()),
                };
                vertex_props.push(((*name).to_owned(), size));
            }
            _ => {}
        }
    }
    ensure!(
        vertex_props.len() >= 3
            && vertex_props[..3]
                .iter()
                .map(|(name, size)| (name.as_str(), *size))
                .eq([("x", 4), ("y", 4), ("z", 4)]),
        "{}: vertices must start with float x, y, z",
        path.display()
    );
    let stride: usize = vertex_props.iter().map(|(_, size)| size).sum();
    let mut cursor = header_end;
    let mut mesh = Mesh::default();
    let f32_at = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    ensure!(
        bytes.len() >= cursor + vertex_count * stride,
        "{}: truncated vertices",
        path.display()
    );
    for _ in 0..vertex_count {
        mesh.vertices
            .push([f32_at(cursor), f32_at(cursor + 4), f32_at(cursor + 8)]);
        cursor += stride;
    }
    for _ in 0..face_count {
        ensure!(cursor < bytes.len(), "{}: truncated faces", path.display());
        let n = bytes[cursor] as usize;
        cursor += 1;
        ensure!(n == 3, "{}: non-triangle face ({n} sides)", path.display());
        ensure!(
            bytes.len() >= cursor + 12,
            "{}: truncated faces",
            path.display()
        );
        let mut tri = [0u32; 3];
        for slot in &mut tri {
            *slot = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
            ensure!(
                (*slot as usize) < vertex_count,
                "{}: face index out of range",
                path.display()
            );
            cursor += 4;
        }
        mesh.faces.push(tri);
    }
    Ok(mesh)
}

/// Size, bounds and closedness of one mesh.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MeshStats {
    pub vertices: usize,
    pub faces: usize,
    /// Edges used by exactly one triangle: zero for a closed mesh.
    pub boundary_edges: usize,
    /// Edges used by more than two triangles.
    pub nonmanifold_edges: usize,
    pub closed: bool,
    /// Signed volume (divergence theorem): positive when faces wind outward.
    pub signed_volume: f64,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

pub fn mesh_stats(mesh: &Mesh) -> MeshStats {
    let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(mesh.faces.len() * 3 / 2);
    for f in &mesh.faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let boundary_edges = edges.values().filter(|&&n| n == 1).count();
    let nonmanifold_edges = edges.values().filter(|&&n| n > 2).count();
    let mut bounds_min = [f32::INFINITY; 3];
    let mut bounds_max = [f32::NEG_INFINITY; 3];
    for v in &mesh.vertices {
        for axis in 0..3 {
            bounds_min[axis] = bounds_min[axis].min(v[axis]);
            bounds_max[axis] = bounds_max[axis].max(v[axis]);
        }
    }
    let signed_volume = mesh
        .faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| mesh.vertices[i as usize].map(f64::from));
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum();
    MeshStats {
        vertices: mesh.vertices.len(),
        signed_volume,
        faces: mesh.faces.len(),
        boundary_edges,
        nonmanifold_edges,
        closed: boundary_edges == 0 && nonmanifold_edges == 0 && !mesh.faces.is_empty(),
        bounds_min,
        bounds_max,
    }
}

/// Nearest-vertex lookups through a static k-d tree.
struct KdTree<'a> {
    points: &'a [[f32; 3]],
    /// Point indices, arranged so each subrange's median splits it.
    order: Vec<u32>,
}

impl<'a> KdTree<'a> {
    fn new(points: &'a [[f32; 3]]) -> Self {
        let mut order: Vec<u32> = (0..points.len() as u32).collect();
        Self::build(points, &mut order, 0);
        Self { points, order }
    }

    fn build(points: &[[f32; 3]], ids: &mut [u32], depth: usize) {
        if ids.len() <= 1 {
            return;
        }
        let axis = depth % 3;
        let mid = ids.len() / 2;
        ids.select_nth_unstable_by(mid, |&a, &b| {
            points[a as usize][axis].total_cmp(&points[b as usize][axis])
        });
        let (left, right) = ids.split_at_mut(mid);
        Self::build(points, left, depth + 1);
        Self::build(points, &mut right[1..], depth + 1);
    }

    /// Squared distance from `p` to the nearest point.
    fn nearest_sq(&self, p: [f32; 3]) -> f32 {
        let mut best = f32::INFINITY;
        self.search(&self.order, 0, p, &mut best);
        best
    }

    fn search(&self, ids: &[u32], depth: usize, p: [f32; 3], best: &mut f32) {
        if ids.is_empty() {
            return;
        }
        let mid = ids.len() / 2;
        let q = self.points[ids[mid] as usize];
        let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
        *best = best.min(d);
        let axis = depth % 3;
        let delta = p[axis] - q[axis];
        let (near, far) = if delta < 0.0 {
            (&ids[..mid], &ids[mid + 1..])
        } else {
            (&ids[mid + 1..], &ids[..mid])
        };
        self.search(near, depth + 1, p, best);
        if delta * delta < *best {
            self.search(far, depth + 1, p, best);
        }
    }
}

/// One-way nearest-vertex distances, `from` to `to`: (mean, max).
fn one_way(from: &Mesh, to: &Mesh) -> (f64, f32) {
    let tree = KdTree::new(&to.vertices);
    let mut sum = 0f64;
    let mut max = 0f32;
    for &p in &from.vertices {
        let d = tree.nearest_sq(p).sqrt();
        sum += f64::from(d);
        max = max.max(d);
    }
    (sum / from.vertices.len().max(1) as f64, max)
}

/// A mesh against the golden one, in model units and in grid cells.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MeshComparison {
    pub ours: MeshStats,
    pub golden: MeshStats,
    /// Symmetric mean nearest-vertex distance (a vertex Chamfer distance).
    pub chamfer_mean: f64,
    /// Symmetric largest nearest-vertex distance (a vertex Hausdorff distance).
    pub hausdorff: f32,
    /// The grid's cell size, `2 * 0.87 / (n - 1)`, to read the above in cells.
    pub cell: f32,
    /// Largest difference of any bounds coordinate.
    pub bounds_max_delta: f32,
}

pub fn compare_meshes(ours: &Mesh, golden: &Mesh, resolution: u32) -> MeshComparison {
    let cell = 2.0 * RADIUS / (resolution - 1) as f32;
    let (a_mean, a_max) = one_way(ours, golden);
    let (b_mean, b_max) = one_way(golden, ours);
    let ours_stats = mesh_stats(ours);
    let golden_stats = mesh_stats(golden);
    let mut bounds_max_delta = 0f32;
    for axis in 0..3 {
        bounds_max_delta = bounds_max_delta
            .max((ours_stats.bounds_min[axis] - golden_stats.bounds_min[axis]).abs())
            .max((ours_stats.bounds_max[axis] - golden_stats.bounds_max[axis]).abs());
    }
    MeshComparison {
        ours: ours_stats,
        golden: golden_stats,
        chamfer_mean: 0.5 * (a_mean + b_mean),
        hausdorff: a_max.max(b_max),
        cell,
        bounds_max_delta,
    }
}
