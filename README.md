# AI-Powered Smart Surveillance and Object Detection System

A Python computer-vision toolkit that combines classical image processing with deep-learning object detection to build a smart surveillance pipeline. It runs from a simple command-line menu and covers image analysis, YOLO object detection, motion detection, optical flow, multi-object tracking, and OCR.

## Features

| Module | What it does |
|---|---|
| **1. Image Laboratory** | Resize, grayscale, histogram equalization, Canny edges, Otsu thresholding, connected-component segmentation, HOG and LBP descriptors, Haar-cascade face detection. Saves a 3x3 dashboard image. |
| **2. YOLO Detection** | Detects objects in an image with YOLO11 (`yolo11n.pt`), prints class names with confidence scores, saves the annotated result. |
| **3. Video Motion / Tracking** | Background subtraction (MOG2), motion bounding boxes, Farneback dense optical flow, optional YOLO + ByteTrack multi-object tracking, optional periodic OCR. Shows a live 4-panel dashboard and saves the processed video. |
| **4. OCR** | Extracts text from an image using Tesseract after Otsu binarization. |

The live video dashboard shows four panels: **Original / YOLO tracking**, **Motion**, **Foreground mask**, and **Optical flow**.

## Tech Stack

- Python 3.9+
- OpenCV
- NumPy, Matplotlib
- scikit-image (HOG, LBP)
- Ultralytics YOLO11 (detection and ByteTrack tracking)
- Tesseract OCR via `pytesseract`

## Project Structure

```
.
├── main.py          # Main application (interactive menu)
├── inputs/          # Sample inputs
│   ├── astronaut.jpg
│   ├── cat.jpg
│   ├── motion_demo.mp4
│   └── ocr_sign.png
├── outputs/         # Generated results (created automatically)
└── README.md
```

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/ganesh-intech/AI-powered-smart-surveillenace-and-object-detection-system.git
   cd AI-powered-smart-surveillenace-and-object-detection-system
   ```

2. **Install Python dependencies**

   ```bash
   pip install opencv-python numpy matplotlib scikit-image pytesseract ultralytics
   ```

3. **Install Tesseract OCR** (required for OCR features)

   - **Windows:** download the installer from the [UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki). The default path `C:\Program Files\Tesseract-OCR\tesseract.exe` is detected automatically.
   - **Linux:** `sudo apt install tesseract-ocr`
   - **macOS:** `brew install tesseract`

   If Tesseract is installed somewhere else, set the environment variable:

   ```bash
   # Linux / macOS
   export TESSERACT_CMD=/path/to/tesseract
   # Windows (PowerShell)
   $env:TESSERACT_CMD = "C:\path\to\tesseract.exe"
   ```

4. **YOLO weights:** `yolo11n.pt` is downloaded automatically by Ultralytics on first use (internet required once).

## Usage

```bash
python main.py
```

You will see this menu:

```
1. Image laboratory  2. YOLO detection  3. Video motion/tracking  4. OCR  0. Exit
```

- Enter a file path when prompted, or press **Enter** to use the bundled sample from `inputs/`.
- For video (option 3), enter `0` to use your **webcam**, or a video file path.
- Press **Q** in the video window to stop processing.
- In option 3 you can toggle **YOLO tracking** and **video OCR** (OCR runs every 30 frames).

## Outputs

All results are saved in the `outputs/` folder:

| File | Produced by |
|---|---|
| `image_dashboard.png` | Image Laboratory |
| `objects.jpg` | YOLO Detection |
| `processed_video.mp4` | Video Motion / Tracking |
| `video_ocr.txt` | Video mode with OCR enabled |
| `ocr.txt` | OCR module |

## How It Works

1. **Preprocessing:** frames are resized and converted to grayscale.
2. **Motion analysis:** MOG2 background subtraction finds moving regions; contours above 500 px area are boxed.
3. **Optical flow:** Farneback flow is visualized in HSV (direction = hue, magnitude = brightness).
4. **Detection and tracking:** YOLO11 detects objects, and ByteTrack assigns persistent IDs across frames.
5. **Text recognition:** Tesseract reads text from Otsu-thresholded frames.

## Troubleshooting

- **`Cannot open image` / `Cannot open video`:** check the file path or that the webcam is available.
- **`Tesseract OCR is required`:** install Tesseract and/or set `TESSERACT_CMD`.
- **Slow performance:** use a smaller video, disable tracking/OCR, or run on a machine with a GPU.
- **Window doesn't appear on a server/headless machine:** `cv2.imshow` needs a display; run locally.

## Future Improvements

- Event logging and alerts (intrusion zones, loitering)
- Face recognition
- Multi-camera / RTSP stream support
- Deployment on edge devices (Jetson, Raspberry Pi)

## License

Add your preferred license here (e.g., MIT).

## Author

**Ganesh** — [@ganesh-intech](https://github.com/ganesh-intech)
