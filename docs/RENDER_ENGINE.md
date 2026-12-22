# Swirrel as a render engine in Blender: plan

Pick **Swirrel** in Blender's render engine list and press F12. Swirrel draws the fluid from Blender's
camera, EEVEE or Cycles draws everything else, and the two are combined by depth.

## How a frame is made

Blender gives an add-on no way to call EEVEE from inside another engine. So:

1. **Add-on** (in the user's Blender) writes a copy of the scene and says which fluids are in it.
2. **Swirrel**, running without a window (`swirrel blender`), reads the fluid's frame and works out the
   firelight and the shadow it casts.
3. **Helper**, a second Blender without a window, opens the copy and leaves the fluid out. It adds the
   firelight and shadows, and renders with EEVEE or Cycles: the picture, a sharper depth picture, a small
   360 degree view from the fluid, and depth as seen from each lamp.
4. **Swirrel** draws the fluid into that picture, in linear light. Blender's own colour management,
   compositor and file output then work as usual.

Both programs stay open between frames, so an animation pays for starting them once. The user's own file
is never changed.

**The viewport** works the same way, with a second pair of programs of its own and on a thread of its own, so
Blender never waits. While things move it asks for small, coarse pictures, and once they are still for sharp
ones. Moving the view needs only a new picture. Moving an object needs a new copy of the scene, and a new frame
needs new firelight and shadows.

With EEVEE, the helper keeps EEVEE's own viewport running where nobody sees it, instead of rendering: a render
starts from nothing each time, however small it is. Depth comes from a copy of the view layer without lamps, as
each pixel's place in the world. Shadows are half as fine until the last, sharpest picture. EEVEE
takes a second or so to start with each new size, so there are only three, and smaller ones are used only while
they save time. If this does not work
somewhere, the live view goes back to renders by itself. It always does for a transparent film, and in Blender 4.

Measured on a computer without a graphics card, a 420x280 view of a campfire:

| | With renders | With EEVEE kept running |
|---|---|---|
| Moving the view | 1.15 s | 0.09 s |
| A new frame | 39 s | 2.0 s |
| First picture | 40 s | 7.4 s |

The sharp pictures are the same to within 0.0003.

| Question | Choice | Why |
|---|---|---|
| Where the fluid comes from | Our own exports, read back by Swirrel | One file for every engine, any frame at once, old exports work. Simulating again would have to start from frame 1 |
| Which objects are fluid | Any volume whose file sits beside a `swirrel.json` | Nothing to tag or set up |
| Smooth edges | Depth at twice the size, fluid averaged over it | A single depth per pixel leaves jagged outlines |
| Firelight on objects | Lamps placed where the fire is, in the copy | Real light and shadow from either engine |
| Fluid shadows on objects | A stack of tinted sheets the camera cannot see | EEVEE volumes cast no shadow on objects |
| Object shadows on smoke | Depth from each lamp | Same in both engines |
| Seen through water | Bent rays look things up in the picture, then in the 360 degree view | Works with any material |

## Risks, and what the prototypes showed

Tested in Blender 5.3.1, as `bpy` and as the full program with a window.

| Risk | Result |
|---|---|
| The other engine's picture cannot be had from inside F12 | **Works**, also from the render thread of a windowed Blender. The scene copy took 0.02 s |
| The helper is slow to start | Under 1 s, once |
| EEVEE ignores fluid shadows | **True for volumes.** Tinted sheets work. Cycles matches the tint asked for, EEVEE darkens it to about its power of 1.4, which is corrected |
| Firelight only roughly right | Compared with a fire Cycles simulates fully: about 0.9 times as bright, in nearly the same colour. EEVEE matches Cycles without bounced light exactly |
| EEVEE's depth has holes where a surface is partly see-through, like the fading floor | Water rays fell through them to the bright sky and left white dots. Holes that are mostly surrounded are now filled |
| Lamps inside the fire are blocked by its own sheets | Light linking leaves the sheets out, in both engines |
| No 360 degree view from EEVEE | **Works** |
| No live EEVEE picture for the viewport | Asking for one while the viewport draws **crashes Blender**. Asking between redraws works, but has to change the user's own viewport settings for a moment and can only show EEVEE. The viewport uses the helper instead, where EEVEE's viewport **works** without a window |
| EEVEE without a window on a Mac | Works (tested on the Mac in CI) |

## Order

1. Read exports back, checked against what was written
2. Still images, then animations
3. Firelight, shadows, objects through water
4. Live viewport

## Limits of the first version

- Fluid does not appear in mirrors, and is hidden behind glass objects, whose depth counts as solid.
- No motion blur or depth of field on the fluid itself. Objects keep theirs.
- Water bends what the camera could see without it. Hidden sides come from the small 360 degree view.
- Up to seven lamps light a fluid. The strongest are used.
- EEVEE does not bounce light between surfaces, so firelight looks dimmer there than in Cycles.
- In the viewport, water reflects its surroundings without their shadows.
- The viewport shows a mesh being edited once Edit Mode is left.
