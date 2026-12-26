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

Pick a starting point under **Presets**, press Space, and change things while it plays. The keys are
Blender's wherever Blender has one.

| | |
|---|---|
| Orbit, pan, zoom | Middle-drag, Shift + middle-drag, scroll wheel. Dragging empty space orbits too. Trackpad: two fingers, Shift + two fingers, pinch |
| Front, right, top view | 1, 3, 7 |
| Frame everything | Home or F |
| Play or pause | Space |
| Previous or next frame | Left, Right. With Shift: first and last frame |
| Previous or next key | Down, Up |
| Move, turn, scale | G, R, S, then X, Y or Z to lock an axis, or type a number |
| Add or remove a key | I, Alt+I |
| Add a node | Shift+A, double-click or right-click the graph, then type |
| Connect | Drag from a socket. Let go in empty space to add a node that fits |
| Copy, delete | Shift+D, X |
| Undo, redo | Cmd+Z, Cmd+Shift+Z |
| Show or hide the graph | Cmd+G |
| Save a picture of this frame | F12 |
| Export | Cmd+E |

The graph reads left to right: **shapes** feed **emitters**, emitters and **forces** feed a
**solver** (Smoke & Fire, or Liquid), then a **look**, then the **output**. The small ring beside any
number turns it into a socket, so Time, Wave, Noise and Math nodes can animate it.

You can also drop an `.obj` onto the window to use it as a shape.

**Resolution** on the solver node is the main trade between speed and detail. **Fit to shapes**
sizes its box around everything connected to it, including where it moves.

**Better fire without a finer grid:** on the **Gas Look**, **Contrast** gives fire brighter cores and darker gaps,
and **Fine detail** adds small wisps that travel with the gas. Both cost far less than more Resolution, and
exports bring them along to Blender.

## Animate

Point at a setting and press I to key it, or point at the viewport to key the selected object's
position, rotation and scale. Fields turn yellow on a key and green between keys, and changing an
animated value keys it by itself. Keys sit on the timeline: drag them, or right-click for Bezier,
Linear, Constant and Delete.

The orange bar under the timeline marks frames that are ready to scrub and replay.

## Blender

**Set up once:** choose **File > Add Swirrel to Blender**. Blender's sidebar (N) then has a Swirrel tab.

**From Blender:** select an object, or a rigged character, and press **Send to Swirrel**. It arrives with
its animation, as a node to connect to an emitter or a collider, and its movement pushes the fluid.
Send it again after changing it and Swirrel updates. Select several and each arrives as its own node, while
a rig and its parts stay together. More than four are joined into one, apart from the floor. Once connected, the domain sizes itself around the
object for its whole path. **Fit to shapes** on the solver keeps it that way. Objects over a metre
wide, or tiny ones, also get a **Scale**, so the fluid moves well at their size. Set it to 1 for true to life.

**To Blender:** **Export > Blender** simulates every frame, more carefully than the live preview, into an
OpenVDB sequence. **Export and open** starts Blender with the volume or liquid surface, material,
camera, light and timing already set up. To add it to the scene you have open, press
**Bring in simulation** in the Swirrel tab. It adds the latest finished export, not the live preview.
**Match Swirrel's look** adds its sun, sky and ground too. Fire looks right in EEVEE and Cycles, water needs Cycles.

**Swirrel as render engine:** fluid looks best in Swirrel's own renderer, so with the add-on it is also in
Blender's list of render engines, next to EEVEE and Cycles. Pick **Swirrel** in the Render tab, and under it
what draws **Everything Else**: EEVEE or Cycles, with their usual settings below. F12, animations and
Rendered shading in the viewport all work. Fire lights the objects around it, smoke and water cast shadows,
and you can see through water. Change how a fluid looks under **Swirrel Look** in its Data tab. The Swirrel app has to be on the
same computer. What it cannot do yet, such as fluid in mirrors, is in [docs/RENDER_ENGINE.md](docs/RENDER_ENGINE.md).

Smoke and fire arrive as `density`, `temperature` and `flame`, liquid as `surface`, both with
`velocity` for motion blur. Objects the fluid hits are not exported.

## Pictures and video

**Export > Video** makes an MP4 and **Export > Pictures** a PNG sequence, from the current view and at any
size up to 4K. F12 saves just the frame on screen.

## Command line

```bash
swirrel bake campfire --frames 120 -o exports
```

`swirrel --help` lists the rest, including `render`, `film` and `bench`.

## How it works

Rust and [wgpu](https://wgpu.rs) compute shaders, running on Metal on a Mac. Both solvers share a
multigrid pressure solver. Every push is tested on an Apple Silicon machine, and on Linux the VDB
files are compared with the reference OpenVDB library. Design notes are in [docs/PLAN.md](docs/PLAN.md).
