# Testing on a Mac

CI already builds, tests and opens Swirrel on an Apple Silicon machine. This list is what only a
person at a real Mac can judge. It takes about ten minutes.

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
- [ ] **Trackpad.** Two fingers orbit, Shift + two fingers pan, pinch zooms. In the graph, two fingers
      move and pinch zooms. Do the directions feel right?
- [ ] **Mouse.** Drag orbits, the wheel zooms at a comfortable speed.
- [ ] **Editing.** Select a shape and drag its arrows while the fluid plays.
- [ ] **File dialogs.** Save, close, reopen. Change something and press Cmd+Q: it should offer to save.
- [ ] **Blender.** Press Cmd+E, set 40 frames, choose **Export and open**. Blender should open with
      everything in place. Switch the viewport to Rendered and play.
- [ ] **High resolution.** Set the solver's Resolution to 256. It should run slowly or explain that
      memory ran out, never crash.

For a full speed report:

```bash
/path/to/Swirrel.app/Contents/MacOS/swirrel bench --stages
```

## Telling us about a problem

The output of `bench --stages`, the Mac model, and the saved `.swirrel` file are enough to
reproduce almost anything.
