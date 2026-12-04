# Kiosk rig: hardware, layout and setup

The rig the Phase 1 software (`kiosk/rig`, `kiosk/gate`, `kiosk/data/enroll.py`) is built for.
Budget for a desk prototype is roughly **$250–450** in addition to the M4 Mac.

## Shopping list

| item | spec that matters | why |
|---|---|---|
| **4× USB cameras** | UVC, 1080p MJPEG at ≥ 15 fps; **manual exposure, white balance and focus that persist in the camera** (onboard memory, or a fixed-focus lens) | macOS's camera stack ignores OpenCV's exposure/WB/focus lock (measured on this Mac: all three refused). If the camera re-adjusts on its own, embeddings drift. Fixed-focus M12-lens UVC board cameras, or webcams with vendor control software that saves settings, both work. |
| **Powered USB 3 hub(s)** | ideally two separate hubs or ports | four 1080p MJPEG streams can saturate one USB controller |
| **Camera mounts** | 4× articulated arms or 20×20 mm aluminium extrusion frame, ¼"-20 screws | rigid: a bumped camera invalidates calibration (the tray's ChArUco border detects it) |
| **Lighting** | 1–2 diffuse LED panels, CRI ≥ 90, **no flicker** (high-frequency PWM or DC); 5000–5600 K | even light without hot spots on glossy packaging; flicker shows up as motion and blocks the stability gate |
| **Tray** | matte mid-gray, ~50 × 40 cm (foam board or matte acrylic) | plain background = clean automatic segmentation in enrollment |
| **Calibration board** | `python -m kiosk.rig.calibrate board` → print at 100% on A3, glue flat to foam board | defines the tray coordinate frame (mm) |
| Optional: diffuser hood | white fabric or opal acrylic around the tray | blocks room light changes |

## Layout

```text
            top camera (straight down, ~70 cm above tray)
                         │
     left cam ╲          ▼          ╱ right cam      (~45°, ~50 cm from tray centre)
               ╲   ┌───────────┐   ╱
                   │   tray    │
                   └───────────┘
                         ▲
                     front cam (~45°, facing the customer side; reads barcodes on product fronts)
```

* Every tray location should be seen by **≥ 2 cameras**. `python -m kiosk.rig.calibrate report` prints the coverage after calibration.
* Put the side cameras **below the light panels** so packaging glare points away from the lenses.
* Point cameras at the tray only, with the customer outside the frame. That keeps faces out of view.

## Setup steps

```bash
cp rig/rig.example.yaml rig/rig.yaml        # edit camera sources ("0".."3") and names
python -m kiosk.rig.cameras --probe         # which indices are your cameras
python -m kiosk.rig.cameras --preview 0 1 2 3   # check framing, focus, fps (aim: steady >= 15 fps each)

python -m kiosk.rig.calibrate board --out rig/board.png      # print it, measure one square: 40.0 mm
python -m kiosk.rig.calibrate intrinsics --rig rig/rig.yaml --cam top    # per camera, 15-25 varied board poses
python -m kiosk.rig.calibrate extrinsics --rig rig/rig.yaml              # board flat on the tray, all cameras
python -m kiosk.rig.calibrate report --rig rig/rig.yaml                  # errors + coverage

python -m kiosk.data.enroll --rig rig/rig.yaml --poses 15                # enroll products
```

Targets: intrinsic RMS < 0.5 px, extrinsic reprojection < 1.5 px, ≥ 95% of the tray seen by ≥ 2 cameras.

## Enrollment protocol (per SKU, about 1 minute)

1. Tray empty → **B** (once per session, or after a lighting change).
2. **N**, type the SKU (or leave empty: the barcode names it once any camera reads it).
3. Place the product and let go. The kiosk captures when everything is still. Then turn or flip it and let it settle again. Cover: front, back, both sides, top, bottom, and the barcode facing each side camera, plus 2–3 "casual" placements (tilted, lying down).
4. After 15 poses it asks for the next product.

Images stay in `data/enroll/`, which is git-ignored. Product packaging belongs to its brands, so the public repository never contains enrollment images.
