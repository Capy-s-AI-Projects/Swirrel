# Swirrel

Free, node-based realtime fluid simulation for smoke, fire and liquid, with one-click export to
Blender. Built for Apple Silicon.

![Swirrel](docs/images/app.png)

![Explosion, Fire Tornado, Dam Break and Pour](docs/images/presets.jpg)

## Get it

**Ready-made:** open the latest green run on the [Actions page](https://github.com/Capy-s-AI-Projects/Swirrel/actions),
download `Swirrel-mac-arm64` and unzip it. The app is not notarised by Apple, so the first launch
needs one extra step: see [docs/TESTING_ON_MAC.md](docs/TESTING_ON_MAC.md).

**From source:** install [Rust](https://rustup.rs), then

```bash
cargo run --release
```

`packaging/bundle_mac.sh` turns a release build into `dist/Swirrel.app`.

## Use it

Pick a starting point under **File > New from preset**, press Space, and change things while it plays.

| | |
|---|---|
| Orbit, pan, zoom | Drag, Shift-drag, scroll wheel. Trackpad: two fingers, Shift + two fingers, pinch |
| Play or pause, restart | Space, R |
| Frame everything | F |
| Show or hide the graph | G |
| Add a node | Double-click or right-click the graph, or Shift+A, then type |
| Connect | Drag from a socket. Let go in empty space to add a node that fits |
| Copy, delete | Cmd+D, Delete |
| Undo, redo | Cmd+Z, Cmd+Shift+Z |
| Export | Cmd+E |

The graph reads left to right: **shapes** feed **emitters**, emitters and **forces** feed a
**solver** (Smoke & Fire, or Liquid), then a **look**, then the **output**. The small ring beside any
number turns it into a socket, so Time, Wave, Noise and Math nodes can animate it.

You can also drop an `.obj` onto the window to use it as a shape.

**Resolution** on the solver node is the main trade between speed and detail.

## Blender

**Export to Blender** simulates every frame, more carefully than the live preview, into an OpenVDB
sequence. **Export and open** then starts Blender with the volume or liquid surface, material,
camera, light and timing already set up. To add a bake to an existing scene, install
`open_in_blender.py` from the export folder as an add-on and use **File > Import > Swirrel**.

Smoke and fire arrive as `density`, `temperature` and `flame`, liquid as `surface`, both with
`velocity` for motion blur. Objects the fluid hits are not exported.

## Command line

```bash
swirrel bake campfire --frames 120 -o exports
```

`swirrel --help` lists the rest, including `render` and `bench`.

## How it works

Rust and [wgpu](https://wgpu.rs) compute shaders, running on Metal on a Mac. Both solvers share a
multigrid pressure solver. Every push is tested on an Apple Silicon machine, and on Linux the VDB
files are compared with the reference OpenVDB library. Design notes are in [docs/PLAN.md](docs/PLAN.md).
