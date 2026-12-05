# Safety Helmet Detection

Real-time helmet detection for construction sites: watch a video file or a webcam, flag anyone without a helmet, and log every violation with a timestamp.

<!-- GIF: a 5 to 10 second screen recording of the detection window is the best possible proof this works, e.g. ![Demo](docs/demo.gif) -->
<!-- Screenshot: or a still frame with boxes drawn, e.g. ![Detection](docs/screenshot.png) -->

## What it does

A YOLOv8 model trained to see three things: a person, a person wearing a helmet, and a head with no helmet. `realtime_detection.py` runs the model over a video file or a live camera feed, draws the boxes, plays a warning sound when someone without a helmet appears, and writes each violation to a CSV file so the footage can be reviewed later.

The problem it solves is the one safety officers have on any large site: someone has to watch footage and notice who is unprotected. This turns that into a live overlay and a log.

## Features

- Real-time detection on a webcam, a video file or an RTSP stream
- Three classes: `No Helmet`, `Helmet`, `Person`
- Confidence slider in the detection window, default 85%, to filter false helmet hits on bare hair
- Audible warning when an unhelmeted head is detected
- Every violation appended to `safety_violations_log.csv` with a timestamp, type and confidence
- Cooldown on logging so the same violation is not written thirty times a second
- Training notebook included

## Tech stack

- Python 3
- Ultralytics YOLOv8 for detection
- OpenCV for video capture, drawing and the control window
- A Jupyter notebook for training
- CSV for the violation log

## Project structure

```
Safety-Helmet-Detection-/
├── realtime_detection.py          # live detection, overlay, alert and logging
├── best.pt                        # trained YOLOv8 weights
├── SourceCode.ipynb               # training notebook (dataset prep, training, evaluation)
├── test.mp4                       # sample clip
├── safety_test.mp4                # sample clip with violations
├── safety_violations_log.csv      # output log produced by realtime_detection.py
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/alaaawael/Safety-Helmet-Detection-.git
cd Safety-Helmet-Detection-

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install ultralytics opencv-python
```

`realtime_detection.py` imports `winsound` for the alert tone, which only exists on Windows. On macOS or Linux, replace that block with a cross-platform beep, for example `print("\a")` or a `simpleaudio` call, and remove the `cv2.CAP_DSHOW` flag, which is also Windows-only.

## Usage

Run on a video file:

```bash
python realtime_detection.py --weights best.pt --source test.mp4
```

Run on the default webcam:

```bash
python realtime_detection.py --weights best.pt --source 0
```

Inside the window: drag the confidence slider to trade false positives for missed detections, and press `q` to quit. Each violation is appended to `safety_violations_log.csv`:

| Timestamp | Violation Type | Confidence |
| --- | --- | --- |
| 2026-05-23 17:41:02 | No Helmet | 0.91 |

## Training

Open `SourceCode.ipynb` to see how `best.pt` was produced: dataset preparation, training runs, and validation on held-out frames. If you retrain, drop the new weights in the project root and pass them with `--weights`.

## What I learned

- The difference between a detector that is accurate on a validation set and one that is usable live, and how much the confidence threshold decides that.
- Handling false positives on a specific failure mode (hair read as a helmet) by raising the threshold rather than retraining.
- Writing an alert that does not flood: a cooldown window is the whole difference between a useful log and an unreadable one.
- Reading a webcam and a file through the same code path.

## What is next

- Replace `winsound` and `CAP_DSHOW` so it runs on any OS.
- Add a small dashboard that reads the CSV and summarises violations per hour.
- Run it on a Jetson or a Raspberry Pi for a real edge deployment.
- Dockerise the inference script with the weights mounted as a volume.
- Add a test that runs the model on one frame of `test.mp4` and asserts the expected classes come back.

## Notes

The model weights (`best.pt`, about 22 MB) and the sample videos are committed here because they are small enough and make the project runnable without extra downloads. The large training notebook is kept for reference; if the repository gets heavy again, move training outputs to a release instead.
