# Agent guide: Lux3D, Thingforge's fork

This is [h3ckman/Lux3D](https://github.com/h3ckman/Lux3D), Alex's public fork of [FerrisMind/Lux3D](https://github.com/FerrisMind/Lux3D) (Apache-2.0): a Rust workspace that runs 3D models such as TripoSR and TripoSG on a fork of Candle, with CUDA, Vulkan, wgpu and Metal backends. Upstream's `README.md` and `docs/` describe the code. This file says what Thingforge uses the fork for and how to work in it. Facts are as of 2026-12-22.

## What we use it for
- **The Rust route for photo to 3D:** TripoSR end to end in Rust on wgpu, on the Mac first, then the iPhone. That's the spike, https://github.com/h3ckman/sampo-3d/issues/73.
- **It races Core ML.** The trial (https://github.com/h3ckman/forge-ios/issues/409) measures both routes on the same photos and devices. If this route wins, its kernels move into Sampo3D on wgpu 31.
- **Maybe TripoSG later,** through the same engine, on M-series iPads (https://github.com/h3ckman/forge-ios/issues/410).
- **The fork stays a clean copy of upstream:** our changes are few and small, so FerrisMind's work keeps merging in.

| Crate | For us |
|---|---|
| `lux3d-core` | The engine: TripoSR's stages, marching cubes, weight loading. The only crate anything of ours links |
| `lux3d-cli` | A Mac-side tool for the spike (`run`, `weights normalize`); never shipped |
| `lux3d-server-core`, `lux3d-server` | Not used |

## The Candle fork
- **Today:** the workspace `Cargo.toml` pins `candle-core`, `candle-nn` and `candle-transformers` to `https://github.com/FerrisMind/candle` at rev `3cc6736812fe39332eeb07bd5339a562a786ed79`, the tip of its `wgpu/vulkan` branch. [h3ckman/candle](https://github.com/h3ckman/candle) has the same commit on its default branch, `wgpu/vulkan`.
- **Our changes repoint all three to `https://github.com/h3ckman/candle`,** at a full rev already pushed there, with `Cargo.lock` in the same commit.
- **Candle changes happen in a session in h3ckman/candle,** never here. To build against an unpushed Candle worktree, use a `[patch."https://github.com/h3ckman/candle"]` entry that you never commit.
- **`lux3d-core` also depends on `wgpu = "29"` directly,** to probe `SHADER_F16`. It must match Candle's wgpu, so the two move together, from 29 to 31 in the spike's stop 3 (below).
- **ggml's MIT notice:** the fork's WGSL shaders derive from llama.cpp's WebGPU backend. The notice is the Candle fork's `candle-wgpu-kernels/src/shaders/LICENSE`, and anything we ship with those shaders carries it.

## Models and their licenses
| Model | Code / weights | For us |
|---|---|---|
| TripoSR | MIT / MIT | Ours to use: the spike |
| TripoSG | MIT / MIT | Ours to use, later; its RMBG-1.4 helper isn't |
| VGGT-1B | VGGT License / CC BY-NC; a gated commercial checkpoint | Not in this plan |
| Pi3, Pi3X | BSD / CC BY-NC, "strictly non-commercial" | Never |
| TRELLIS.2-4B | MIT / MIT | Out: 16 GB, and its DINOv3 and RMBG-2.0 helpers are gated and non-commercial |

## Rules
- **Weights come from a local path, never a download.** With no `--model-path`, Lux3D fetches `oxide-lab/*` packages from Hugging Face through `hf-hub`. So:
  - pass `--model-path` on every run, and leave `HF_TOKEN` unset;
  - our weight packages are built in the private `forge-private` repo from the official weights, never from `oxide-lab` uploads;
  - tests that need raw weights download them unless `LUX3D_<FAMILY>_RAW_MODEL_DIR` points at a local copy (`crates/lux3d-core/src/test_support.rs`).
- **We ship only a TripoSR-only build:** no other models, and no `hf-hub`, `meshopt`, `xatlas-rs-v2` or `isomesh`. Upstream compiles them all, every time. Add features that leave them out, and keep upstream's default build as it is.
- **Never RMBG-1.4, RMBG-2.0 or rembg's default model** (non-commercial). The cut-out comes from Apple Vision or BiRefNet_lite (MIT), outside this repo.
- **Licenses:** check every new dependency, model, shader or snippet against forge [D-23](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-23-license-boundaries.md) before it lands.
- **No weights, models, golden data or large files in git.** They stay on a local disk; upstream already ignores `/models/`, `/3d/`, `/test-assets/` and `/out/`.
- **The fork is public:** nothing secret and no business detail. Name `forge-private`, never quote it.
- **Touch upstream's files only as far as the work needs,** in upstream's style (Rust 2024, Conventional Commits), so merges stay easy. New files of ours start with `// SPDX-License-Identifier: Apache-2.0`.
- **Check a GPU feature in the hardware references below before relying on it.**
- **No Claude attribution** in commits or PRs. American English in what we write.

## How work runs
- **One session per repo, one worktree per session.** The main checkout, `~/Development/Lux3D`, stays on `main`. Cut a worktree with the sandbox off: `git -C ~/Development/Lux3D worktree add ~/Development/Lux3D/.claude/worktrees/<name> -b <type>/<name> origin/main`. Upstream's `.gitignore` doesn't list `.claude/`, so this clone ignores it in `.git/info/exclude`; a fresh clone needs the same line.
- **Branches:** `feat/`, `fix/`, `docs/`, `chore/`. Push explicitly: `git push origin HEAD:refs/heads/<branch>`.
- **PRs go into h3ckman/Lux3D's `main`.** On a fork, `gh` targets the parent repo by default, so every `gh pr` command carries `--repo h3ckman/Lux3D`, and `gh pr create` also `--base main`. Open drafts; squash-merge our own changes.
- **Commits:** Conventional Commits, with a `Refs h3ckman/sampo-3d#73` trailer, or the step's own issue (`Refs h3ckman/forge#336` for this guide).
- **Tracking:** the fork has no issues of its own. Progress, findings and the spike's report go on the step's issue through `~/Development/forge/tools/github/track.py`.
- **CI:** upstream's `ci.yml` and `metal.yml` run only by hand; `release.yml` builds and publishes a release on tags `v*.*.*` and `b*`. Push no such tags and dispatch nothing without your parent's yes. Test on the Mac.
- **Builds:** at most two build sessions in the family at once, 20 GB free (`df -h ~`), long builds in the background.

## Keeping up with upstream
1. The main checkout's `upstream` remote is `https://github.com/FerrisMind/Lux3D.git`. In your worktree: `git -C <worktree> fetch upstream`.
2. On a `chore/sync-upstream-<date>` branch cut from `origin/main`: `git -C <worktree> merge upstream/main`. Resolve conflicts toward upstream, except where our change is the point.
3. Build and test (below), then open a PR into the fork's `main` and merge it with a merge commit: `gh pr merge <n> --repo h3ckman/Lux3D --merge`. A squash would drop upstream as a parent and make every later sync conflict again; if the repo refuses merge commits, ask Alex.
4. If upstream moved its Candle rev, check our repointed rev against it.

Never push to upstream. Issues, PRs or messages to FerrisMind are Alex's call.

## The spike's four stops
Each stop is useful even if the next fails (https://github.com/h3ckman/sampo-3d/issues/73). Changes worth keeping go by PR into the fork; throwaway experiments stay out of git.
1. **Build and parity on Metal.** Build with the `wgpu` feature, which runs on Metal on the Mac, add the TripoSR-only build, load F32 weights from a local path, and hold the stages to `tests/runtime_triposr.rs`'s tolerances against our golden outputs (https://github.com/h3ckman/forge-ios/issues/408). Today those tests need CUDA (`Device::new_cuda(0)`) and reference files that aren't in the repo. They look for them under the workspace's parent (`runtime_root()` in `test_support.rs`), which in a worktree is `.claude/worktrees/`.
2. **16-bit and per-stage freeing.** TripoSR runs in F32 today, with all five sub-models loaded together. Run its path in F16 where the adapter reports `SHADER_F16` (check it at run time, and in the hardware references below, rather than assuming it), free each stage after use, then measure peak memory. Weight packages: F32 1.56 GiB, F16 0.78 GiB (`docs/weights.md`).
3. **wgpu 31.** The Candle fork moves first, in its own session in h3ckman/candle. Then this repo repoints Candle and bumps `lux3d-core`'s own wgpu. The breaking changes are listed in forge's research, [`docs/research/photo-to-3d.md`](https://github.com/h3ckman/forge/blob/main/docs/research/photo-to-3d.md), round 6, section B.
4. **iOS build** (`aarch64-apple-ios`), handed to the trial. Nobody has built it yet.

## Commands
Run them as plain commands, pointed at your worktree with `--manifest-path`, never after a `cd`. Builds and tests go in the background. The workspace asks for Rust 1.85+ (edition 2024) and has no `rust-toolchain` file; this Mac has 1.100.1 with the `aarch64-apple-ios` and `-sim` targets.

| What | Command | State |
|---|---|---|
| Build the engine on wgpu | `cargo build --manifest-path <worktree>/Cargo.toml -p lux3d-core --features wgpu --release` | To confirm |
| Build and unit-test on Metal | `cargo build --manifest-path <worktree>/Cargo.toml -p lux3d-core --features metal`, then `cargo test --manifest-path <worktree>/Cargo.toml -p lux3d-core --features metal --lib` | Upstream's `metal.yml`; not run here yet |
| CPU unit tests | `cargo test --manifest-path <worktree>/Cargo.toml -p lux3d-core --lib` | Upstream's `ci.yml`; not run here yet |
| Run TripoSR on wgpu | `cargo run --manifest-path <worktree>/Cargo.toml --release -p lux3d-cli --features wgpu -- run triposr --device wgpu --model-path <package dir> --source <image> --mc-resolution 256 --output <out.glb>`; `LUX3D_STAGE_TIME=1` prints per-stage times | To confirm |
| TripoSR-only build | Not built yet: stop 1 adds it | Not built yet |
| iOS build | Not built yet: stop 4 | Not built yet |

## Hardware references
Check here before relying on a GPU feature:
- https://vulkan.gpuinfo.org, the public Vulkan device database (Android and desktop);
- Apple's Metal feature set tables, https://developer.apple.com/metal/capabilities/;
- wgpu's https://docs.rs/wgpu/latest/wgpu/struct.Features.html and https://docs.rs/wgpu/latest/wgpu/struct.Limits.html;
- forge `docs/platforms.md`, *Hardware references*, once it lands.

## Where things live
- **The plan:** forge `docs/plans/photo-to-3d.md` (landing; https://github.com/h3ckman/forge/blob/main/docs/plans/photo-to-3d.md), under the [making plan](https://github.com/h3ckman/forge/blob/main/docs/plans/making-after-the-overhaul.md).
- **The research:** forge [`docs/research/photo-to-3d.md`](https://github.com/h3ckman/forge/blob/main/docs/research/photo-to-3d.md); round 6 holds the Lux3D and Candle deep dives (sections A to C).
- **Issues:** the tracking issue https://github.com/h3ckman/forge/issues/336; the spike https://github.com/h3ckman/sampo-3d/issues/73; conversion and golden outputs https://github.com/h3ckman/forge-ios/issues/408; Sampo3D's meshing https://github.com/h3ckman/sampo-3d/issues/72; the trial https://github.com/h3ckman/forge-ios/issues/409; TripoSG https://github.com/h3ckman/forge-ios/issues/410; the app feature https://github.com/h3ckman/forge-ios/issues/411.
- **Decisions:** [D-09](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-09-model-creation.md) (model creation), [D-23](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-23-license-boundaries.md) (licenses), [D-24](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-24-positioning.md) (on device and private), [D-51](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-51-ai-providers-shared-instructions.md) (AI models on the device), [D-56](https://github.com/h3ckman/forge/blob/main/docs/decisions/D-56-one-wgpu-viewport-renderer.md) (one wgpu renderer).
- **Upstream's docs:** `docs/inference.md` (run flags, experimental backends), `docs/weights.md` (packages, quantization), `docs/models.md` (licenses), `docs/performance.md` (memory, pool caps).

## Who to ask
- **Scope, order and merges:** the session that briefed you, named in your brief (today, Manager · AI models, which works for Alex directly), on the spike's issue.
- **Alex, first:** anything on forge's *Ask Alex first* list (https://github.com/h3ckman/forge/blob/main/docs/guides/working-with-claude.md), including contact with FerrisMind and PRs upstream; a license D-23 doesn't clear; repo settings.
