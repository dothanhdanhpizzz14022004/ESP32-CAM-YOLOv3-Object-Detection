# ESP32-S3-CAM AI Object Detection

A real-time computer-vision project that combines an **ESP32-S3-CAM** camera stream with a Python application running **YOLOv3 through OpenCV DNN**. The camera streams MJPEG video over Wi-Fi; the computer decodes each frame, runs object detection, and displays detected objects with bounding boxes, class names, and confidence scores.

> **Model note:** The checked-in Python implementation uses **YOLOv3 (Darknet)**, not YOLOv8. The repository name is retained for now, but the README describes the implementation accurately.

## Demo

[Watch the project demo](https://youtu.be/7piaPqYl4Fc)

## System overview

```text
ESP32-S3-CAM
  |  Wi-Fi / HTTP MJPEG stream
  v
Python application on PC
  |  Decode JPEG frames with OpenCV
  v
YOLOv3 + OpenCV DNN (CPU)
  |  Confidence filtering + NMS
  v
Display bounding boxes, labels and confidence
```

### Main features

- Live MJPEG streaming from the ESP32-S3-CAM.
- Real-time multi-class object detection using the COCO class list.
- Bounding boxes, class labels, and confidence percentages.
- Configurable confidence and Non-Maximum Suppression thresholds.
- Detection inference on the host computer using the CPU.

## Hardware and software

**Hardware**
- ESP32-S3-EYE-compatible camera configuration (the firmware currently defines `CAMERA_MODEL_ESP32S3_EYE`).
- Host computer running Windows, Linux, or macOS.
- Wi-Fi network shared by the camera and host computer.
- USB cable for programming and powering the board.

**Software**
- Arduino IDE with the ESP32 Arduino core and ESP32 camera support.
- Python 3.
- OpenCV, NumPy.
- YOLOv3 Darknet configuration and weights.

## Repository structure

```text
.
├── Sketch_32.1_CameraWebServer/
│   ├── Sketch_32.1_CameraWebServer.ino
│   ├── app_httpd.cpp
│   ├── board_config.h
│   ├── camera_index.h
│   ├── camera_pins.h
│   └── partitions.csv
├── detection.py
├── .gitignore
├── secrets.example.h
└── README.md
```

The following model files are downloaded separately and placed beside `detection.py`:

- `coco.names`
- `yolov3.cfg`
- `yolov3.weights`

They are excluded from Git by `.gitignore`.

## 1. Clone the project

```bash
git clone https://github.com/dothanhdanhpizzz14022004/Camera-AI-detect-object-with-YOLO-v8.git
cd Camera-AI-detect-object-with-YOLO-v8
```

## 2. Configure Wi-Fi credentials safely

The firmware reads Wi-Fi settings from a local `secrets.h` file. This file is ignored by Git and must **not** be committed.

1. Copy `secrets.example.h` to a new file named `secrets.h` in the project root.
2. Enter your own Wi-Fi network name and password in `secrets.h`.
3. Keep `secrets.h` private. Only `secrets.example.h` should be committed.

Example local file:

```cpp
#pragma once

#define WIFI_SSID "YOUR_WIFI_NAME"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
```

Open `Sketch_32.1_CameraWebServer/Sketch_32.1_CameraWebServer.ino` in Arduino IDE. Install/select the ESP32 board package, select the camera model configured in the source, enable PSRAM where available, choose a partition scheme with sufficient application space, and upload the firmware.

## 3. Download the YOLOv3 model files

Download these three files:

| File | Source |
|---|---|
| `coco.names` | [Darknet COCO names](https://github.com/pjreddie/darknet/blob/master/data/coco.names) |
| `yolov3.cfg` | [Darknet YOLOv3 config](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3.cfg) |
| `yolov3.weights` | [YOLOv3 weights](https://pjreddie.com/media/files/yolov3.weights) |

Place all three files in the repository root, next to `detection.py`.

## 4. Install Python dependencies

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install opencv-python numpy
```

## 5. Connect to the camera stream

After the ESP32-S3-CAM connects to Wi-Fi, open Serial Monitor at **115200 baud** and note the IP address printed by the firmware.

The MJPEG endpoint is:

```text
http://<CAMERA_IP_ADDRESS>:81/stream
```

The computer and camera must be connected to the same reachable network. Open the URL in a browser first to verify that the stream is available.

Set the `CAMERA_STREAM_URL` environment variable to the camera's current stream URL. If it is not set, the script uses the default example address:

```python
PowerShell example:\n\n```powershell\n$env:CAMERA_STREAM_URL = "http://<CAMERA_IP>:81/stream"\n```
```

## 6. Run object detection

From the repository root:

```bash
python detection.py
```

The application connects to the MJPEG stream, extracts JPEG frames, preprocesses them for YOLOv3, runs inference through OpenCV DNN, applies Non-Maximum Suppression, and displays the results. Press **Q** to close the window.

## Detection parameters

The current defaults in `detection.py` are:

| Parameter | Default | Purpose |
|---|---:|---|
| `whT` | 320 | Network input width and height |
| `confThreshold` | 0.5 | Minimum confidence for a detection |
| `nmsThreshold` | 0.3 | NMS overlap threshold |
| `url` | Set by user | ESP32-S3-CAM MJPEG stream URL |

A higher confidence threshold can reduce false positives but may also miss objects.

## Troubleshooting

- **Cannot open stream:** Check that the camera and computer are on the same network, verify the IP address, and test `http://<CAMERA_IP>:81/stream` in a browser.
- **Wi-Fi does not connect:** Check the local `secrets.h` file and ensure the board supports the selected Wi-Fi network.
- **Model files not found:** Confirm that `coco.names`, `yolov3.cfg`, and `yolov3.weights` are in the same directory as `detection.py`.
- **No detections:** Check the model files and confidence threshold. Ensure the objects are included in the COCO classes.
- **Low processing speed:** The current code uses CPU inference; performance depends on the host computer and stream resolution.

## Current limitations and possible improvements

- Inference runs on the host computer, not on the ESP32-S3-CAM.
- The current implementation uses YOLOv3 and CPU inference.
- The stream IP address is configured manually.
- Performance depends on Wi-Fi quality and host-computer capability.

Possible next steps include migrating to YOLOv8, adding GPU inference, automatic camera discovery, object tracking, and saving detection results.

## References

- [ESP32 Camera driver](https://github.com/espressif/esp32-camera)
- [OpenCV documentation](https://docs.opencv.org/)
- [Darknet / YOLOv3](https://github.com/pjreddie/darknet)
- [COCO dataset](https://cocodataset.org/)
