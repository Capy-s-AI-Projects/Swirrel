# Testing on a Mac

CI already builds, tests and opens Swirrel on an Apple Silicon machine. This list is what only a
person at a real Mac can judge. It takes about fifteen minutes.

## Open it

1. On the [Actions page](https://github.com/Capy-s-AI-Projects/Swirrel/actions), open the latest green run,
   download **Swirrel-mac-arm64** and unzip until you have `Swirrel.app`.
2. Double-click it. macOS will refuse, because the app is not notarised.
3. Go to **System Settings > Privacy & Security**, scroll down and choose **Open Anyway**.

If macOS says the app is damaged, clear the download flag instead:

```bash
xattr -dr com.apple.quarantine ~/Downloads/Swirrel.app
```

Building it yourself with `cargo run --release` avoids this entirely.

## Check

- [ ] **Speed.** Campfire plays on launch. Note the fps at the bottom right, then try Explosion and Dam
      Break. The target is 30.
- [ ] **Sharpness.** The picture may soften while playing if the GPU falls behind. It should be crisp
      when paused.
- [ ] **Contrast and Fine detail.** On Campfire, select Gas Look and drag both from 0 to full while it plays.
      The fire should get crisper, its wisps should rise with it instead of flickering, and it should stay smooth.
- [ ] **Trackpad.** Two fingers orbit, Shift + two fingers pan, pinch zooms. In the graph, two fingers
      move and pinch zooms. Do the directions feel right?
- [ ] **Mouse.** Drag orbits, the wheel zooms at a comfortable speed.
- [ ] **Editing.** Select a shape and drag its arrows while the fluid plays.
- [ ] **Keyframes.** Select a shape, press I over the viewport, step to a later frame, press G then X, move
      and click. Play: the shape should travel and the fluid follow.
- [ ] **Stepping.** Left and Right move one frame at a time. Scrub along the orange bar.
- [ ] **Long liquid runs.** Let Fountain play to the end. Then scrub anywhere, press play, and press pause:
      each should respond at once.
- [ ] **File dialogs.** Save, close, reopen. Change something and press Cmd+Q: it should offer to save.
- [ ] **Blender.** Press Cmd+E, set 40 frames, choose **Export and open**. Blender should open with
      everything in place. Switch the viewport to Rendered and play.
- [ ] **From Blender.** Choose **File > Add Swirrel to Blender** with Blender closed. In Blender, press N,
      open the Swirrel tab, select something animated and press **Send to Swirrel**. Connect the node that
      appears to an emitter, and the domain should fit itself around it.
- [ ] **Back into Blender.** Export for Blender with **Export only**, then press **Bring in simulation** in the
      Swirrel tab.
- [ ] **Swirrel as render engine.** Put a few objects around an exported fire or Dam Break. In the Render tab,
      set Render Engine to **Swirrel**, and press F12. Try both EEVEE and Cycles under it. Fluid should sit in
      front of some objects and behind others, and fire should light them.
- [ ] **Stopping it.** Press Esc during a long render. It should stop within a second, and F12 should work again.
- [ ] **Live view.** Switch the viewport to Rendered. Orbit, move an object, and play. The picture is coarse
      while things move, and should be sharp about a second after. How smooth does it feel?
- [ ] **Video.** Export a video and open it in QuickTime. Press F12 for a single picture.
- [ ] **High resolution.** Set the solver's Resolution to 256. It should run slowly or explain that
      memory ran out, never crash.

For a full speed report:

```bash
/path/to/Swirrel.app/Contents/MacOS/swirrel bench --stages
```

## Telling us about a problem

The output of `bench --stages`, the Mac model, and the saved `.swirrel` file are enough to
reproduce almost anything.
