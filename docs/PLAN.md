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
free surface, density correction to stop volume loss, and a smoothed surface field. The surface is
measured against the fullest liquid nearby, so thin sheets and spray stay visible. Taps keep pushing
when they are under the surface. The renderer follows light through up to five sheets.

**Pressure.** Geometric multigrid with red-black Gauss-Seidel smoothing, shared by both.

**Speed.** Four scalars packed per texture, empty-tile skipping in advection and rendering,
warm-started pressure, CFL-driven substeps, reduced-resolution lighting.

**Detail finer than the grid.** The renderer multiplies smoke and flame by noise that moves with the gas. It
needs only the velocity of each 4 x 4 x 4 block, which is kept with every frame. The noise is carried from
where it would have been up to a quarter of a second ago, and a fresh one fades in before it is pulled out
of shape. So nothing builds up, and any frame can be drawn alone. **Contrast** is a curve on the density of
smoke and flame, not on the picture. The Blender engine uses the same shader. For Cycles and EEVEE, the
material does the same with nodes.

## Nodes

`Shape -> Emitter / Collider -> Solver <- Forces`, then `Solver -> Look -> Output`.
Any number can be exposed as a socket and driven by value nodes (Number, Time, Wave, Noise, Math), or
keyed on the timeline.
All nodes are described in one table that drives the UI, saving and evaluation.

## Interface

Viewport on top, timeline and graph below, one parameter panel for the selected node. Blender's keys and
colours, and no menus inside menus.
Orbit, pan, zoom, frame. Drag handles for anything with a position.

## Blender

Export bakes `density`, `temperature`, `flame` and `velocity` (gas) or `surface` and `velocity`
(liquid) as a VDB sequence, with a script that builds the finished setup: volume, material, timing.
"Open in Blender" runs it for you.

Exports keep only the precision a picture can show: values are rounded so they compress well, liquid is
exact only around its surface, and velocity is stored on a grid twice as coarse. Cycles renders differ
from full precision by less than its own noise.

The add-on writes objects to `.swirmesh` files: topology once, then how far the points moved each frame, in
steps of 1/16384 of the object's size, zipped. Swirrel
turns each frame into a distance field that also stores how the surface moves, so a running character
drags the fluid along.

## Timeline

Finished frames stay on the GPU, packed to 1 byte a cell for liquid and 4 for gas, up to 2 GB. When a run
needs more, every other frame is let go, so all of it stays playable and scrubbing never starts the
simulation over. An edit only discards the frames it can affect, which is
found by comparing what the two graphs evaluate to. Stepping and scrubbing show what an export would.

## Pictures and video

Drawn at twice the size and averaged down. Video is H.264 in MP4, encoded on the CPU by OpenH264, which
is compiled in.

## Milestones

1. GPU core, multigrid with a convergence test
2. Gas solver and renderer, headless image output
3. VDB export, verified in real Blender
4. Liquid solver and renderer
5. Node graph, evaluation, presets, save/load
6. The app: viewport, node editor, inspector, transport, export
7. macOS CI on Metal, `.app` bundle
8. Optimisation pass, docs, Mac testing checklist
9. Keyframes, objects from Blender, frame stepping, pictures and video
10. Swirrel as a render engine in Blender: see [RENDER_ENGINE.md](RENDER_ENGINE.md)

## Not in the first version

Multi-GPU, sparse memory, foam/spray particles, mesh-cache export, exporting colliders, notarised builds
(these need a paid Apple Developer account).
