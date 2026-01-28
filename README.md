# Number Plate Detection System

A real-time number plate detection system that recognizes and detects number plates from your camera feed using YOLOv8 deep learning model.

## Features

- **Real-time Detection**: Processes camera feed in real-time
- **High Accuracy**: Uses YOLOv8 for accurate number plate detection
- **Live Annotation**: Displays bounding boxes and confidence scores on video feed
- **Frame Capture**: Save detected frames for later review
- **Performance Metrics**: Shows FPS and detection count

## Requirements

- Python 3.8 or higher
- Webcam/Camera device
- Internet connection (for first-time model download)

## Installation

1. **Clone or download this project**

2. **Install required packages**:
```bash
pip install -r requirements.txt
```

This will install:
- OpenCV for video processing
- PyTorch and TorchVision for deep learning
- Ultralytics YOLO for number plate detection
- NumPy and Pillow for image processing

## Usage

### Running the Detection System

```bash
python plate_detector.py
```

### Controls

- **Q** - Quit the application
- **S** - Save the current frame with detections

## How It Works

1. **Video Capture**: The system captures video from your default camera
2. **Frame Processing**: Each frame is processed by the YOLOv8 model
3. **Detection**: Number plates are identified with bounding boxes
4. **Display**: Results are displayed in real-time with:
   - Bounding boxes around detected plates
   - Confidence scores
   - Frame count
   - FPS (Frames Per Second)

## Output

The system displays:
- Real-time video feed with detected number plates
- Console output showing:
  - Frame number
  - Number of plates detected
  - Confidence scores for each detection

## Performance Tips

- **Better Lighting**: Ensure good lighting for better detection
- **Camera Angle**: Position camera perpendicular to plates for optimal recognition
- **GPU Support**: If you have NVIDIA GPU, PyTorch will automatically use CUDA for faster processing

## Troubleshooting

### Camera Not Opening
- Check if camera is connected
- Ensure no other application is using the camera
- Try changing camera_index in the code (0, 1, 2, etc.)

### Poor Detection
- Ensure good lighting conditions
- Position camera closer to the number plates
- Make sure number plates are clearly visible

### Model Download Issues
- Ensure you have internet connection
- The model will be downloaded automatically on first run (~6 MB)

## Project Structure

```
number-plate-detection/
├── plate_detector.py      # Main detection script
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Notes

- The first run will download the YOLOv8 model (~6 MB)
- Detection accuracy depends on image quality and lighting conditions
- Detected frames are saved in the project root directory

## Future Enhancements

- OCR integration for text recognition
- Multiple camera support
- Custom model training with your own dataset
- Database logging of detected plates
- API endpoint for remote detection
