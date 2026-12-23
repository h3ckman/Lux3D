// SPDX-License-Identifier: Apache-2.0
//
// TripoSR on wgpu (Metal on Apple devices), from Lux3D's TripoSR-only build.
//
// Load a package once with lux3d_triposr_open, call lux3d_triposr_run for each
// input, free each output with lux3d_triposr_output_free, and close the handle.
// Every call returns or leaves a message for lux3d_triposr_last_error on
// failure. A handle is not thread-safe: use it from one thread at a time.
//
// Memory: Candle's wgpu backend keeps freed buffers for reuse. To bound that,
// set CANDLE_WGPU_POOL_MAX_BYTES, CANDLE_WGPU_BACKLOG_MAX_BYTES,
// CANDLE_WGPU_INFLIGHT_MAX_BYTES and CANDLE_WGPU_HOT_RING_MAX (to 0 for the
// smallest peak) in the environment before the first lux3d_triposr_open.

#ifndef LUX3D_TRIPOSR_H
#define LUX3D_TRIPOSR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Lux3dTripoSr Lux3dTripoSr;

enum {
  LUX3D_TRIPOSR_PRECISION_F32 = 0,
  // lux3d_triposr_open fails if the GPU lacks native 16-bit math (SHADER_F16).
  LUX3D_TRIPOSR_PRECISION_F16 = 1,
  // 16-bit where the GPU has native 16-bit math, else 32-bit.
  LUX3D_TRIPOSR_PRECISION_AUTO = 2,
};

typedef struct {
  uint32_t precision;      // LUX3D_TRIPOSR_PRECISION_*
  uint32_t per_stage;      // 1: load, run and free each stage; 0: keep all loaded
  uint32_t attention_mib;  // cap on attention scores in MiB; 0: no cap
} Lux3dTripoSrOptions;

typedef struct {
  // Either a photo whose alpha channel holds the cut-out (PNG and other
  // formats the `image` crate reads), cropped and padded as TripoSR does...
  const char *image_path;
  // ...or the model's input: 1 x 3 x 512 x 512 floats, RGB in [0, 1], not
  // normalized, channels first (TripoSR's own input tensor). Set exactly one.
  const float *image;
  // Marching-cubes grid size, 2 to 512 (for example 256). 0 returns the
  // triplane only.
  uint32_t resolution;
} Lux3dTripoSrInput;

typedef struct {
  // The triplane after the upsampler: 3 x 40 x 64 x 64 floats, planes XY, XZ, YZ.
  float *triplane;
  size_t triplane_len;
  // Mesh in model units (the cube +-0.87), Z up, faces wound outward.
  float *vertices;  // vertex_count x 3
  float *colors;    // vertex_count x 3, RGB in [0, 1]
  size_t vertex_count;
  uint32_t *faces;  // face_count x 3
  size_t face_count;
  // 1 if the encoder and transformer ran in 16-bit.
  uint32_t compute_f16;
  double neural_seconds;
  double mesh_seconds;
} Lux3dTripoSrOutput;

// Opens a canonical TripoSR package directory (nothing is downloaded) and the
// first wgpu adapter, and checks the precision against it. Returns NULL on
// failure. options may be NULL (32-bit, all stages kept, no attention cap).
Lux3dTripoSr *lux3d_triposr_open(const char *package_dir, const Lux3dTripoSrOptions *options);

// Runs TripoSR. Returns 0 and fills *output on success; non-zero on failure,
// with *output zeroed.
int32_t lux3d_triposr_run(Lux3dTripoSr *handle, const Lux3dTripoSrInput *input,
                          Lux3dTripoSrOutput *output);

// Frees an output's arrays and zeroes it. Safe on a zeroed output.
void lux3d_triposr_output_free(Lux3dTripoSrOutput *output);

// Closes a handle. Safe on NULL.
void lux3d_triposr_close(Lux3dTripoSr *handle);

// The last failure on this thread, or NULL. Valid until the next call on it.
const char *lux3d_triposr_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
