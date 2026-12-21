# Swirrel: plan

A free, optimised, node-based realtime fluid tool: smoke and fire (EmberGen's territory) and
liquid (LiquiGen's territory) in one small native app, with a one-click route into Blender.

## Decisions

| Area | Choice | Why |
|---|---|---|
| Language | Rust | One native binary, no runtime, easy to cross-check on Linux |
| GPU | `wgpu` compute (WGSL) | Runs on **Metal** on a Mac and Vulkan elsewhere from one set of shaders |
| UI | `egui` with a custom node editor | Immediate, light, and lets us keep the look minimal |
| Up axis | Z, metres | Same as Blender, so exports line up with no conversion |
| Export | Our own OpenVDB writer | Blender reads `.vdb` natively. No C++ dependency to ship |

## Supporting Apple Silicon without a Mac to hand

1. The shaders avoid anything Metal lacks: no float atomics, no 64-bit types, core texture formats only.
2. During development every kernel runs here on llvmpipe (software Vulkan).
3. Every push runs on GitHub's `macos` arm64 runners, which are real Apple Silicon with a Metal
   device. CI runs the tests, renders the presets, packages `Swirrel.app` and opens it.
4. What CI cannot answer is how it *feels*: frame rate on a real GPU, trackpad gestures, and
   Gatekeeper. That is the hands-on checklist in `docs/TESTING_ON_MAC.md`.

## Simulation

**Gas.** Staggered (MAC) grid in 3D textures. MacCormack advection, combustion (fuel, heat, soot,
expansion), buoyancy, vorticity confinement, curl-noise turbulence, colliders, open or closed walls.

**Liquid.** APIC/FLIP particles with fixed-point atomic transfers, the same pressure solver with a
free surface, density correction to stop volume loss, and a smoothed surface field.

**Pressure.** Geometric multigrid with red-black Gauss-Seidel smoothing, shared by both.

**Speed.** Four scalars packed per texture, empty-tile skipping in advection and rendering,
warm-started pressure, CFL-driven substeps, reduced-resolution lighting.

## Nodes

`Shape -> Emitter / Collider -> Solver <- Forces`, then `Solver -> Look -> Output`.
Any number can be exposed as a socket and driven by value nodes (Number, Time, Wave, Noise, Math).
All nodes are described in one table that drives the UI, saving and evaluation.

## Interface

Viewport on top, graph below, one parameter panel for the selected node, one transport bar.
Orbit, pan, zoom, frame. Drag handles for anything with a position.

## Blender

Export bakes `density`, `temperature`, `flame` and `velocity` (gas) or `surface` and `velocity`
(liquid) as a VDB sequence, with a script that builds the finished setup: volume, material, timing.
"Open in Blender" runs it for you.

## Milestones

1. GPU core, multigrid with a convergence test
2. Gas solver and renderer, headless image output
3. VDB export, verified in real Blender
4. Liquid solver and renderer
5. Node graph, evaluation, presets, save/load
6. The app: viewport, node editor, inspector, transport, export
7. macOS CI on Metal, `.app` bundle
8. Optimisation pass, docs, Mac testing checklist

## Not in the first version

Multi-GPU, sparse memory, foam/spray particles, mesh-cache export, exporting colliders, notarised builds
(these need a paid Apple Developer account).
