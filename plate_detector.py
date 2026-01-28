"""
Number Plate Detection System
Detects and recognizes number plates from camera feed in real-time
"""

import cv2
import numpy as np
from ultralytics import YOLO
import sys


class NumberPlateDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Initialize the number plate detector
        
        Args:
            model_path: Path to the YOLO model
        """
        try:
            # Load YOLOv8 model - using nano model for speed
            print("Loading YOLOv8 model...")
            self.model = YOLO(model_path)
            print("✓ Model loaded successfully")
            print(f"  Model: {model_path}")
            print(f"  Task: Detection")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
        
        self.cap = None
        self.is_running = False
    
    def open_camera(self, camera_index=0):
        """
        Open the camera device
        
        Args:
            camera_index: Index of the camera (0 for default camera)
        """
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            print(f"Error: Cannot open camera {camera_index}")
            return False
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Camera opened successfully")
        return True
    
    def detect_plates(self, frame, confidence_threshold=0.5):
        """
        Detect number plates in a frame
        
        Args:
            frame: Input frame from camera
            confidence_threshold: Minimum confidence score for detections
        
        Returns:
            Annotated frame and list of detections
        """
        # Run inference
        results = self.model(frame, conf=confidence_threshold, verbose=False)
        
        detections = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get confidence score
                conf = box.conf[0].item()
                
                # Get class name
                class_name = result.names[int(box.cls[0])]
                
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf,
                    'class': class_name
                })
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"{class_name}: {conf:.2f}"
                cv2.putText(
                    frame, 
                    label, 
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
        
        return frame, detections
    
    def run(self):
        """
        Main loop to run the number plate detection
        """
        if not self.open_camera():
            return
        
        self.is_running = True
        
        print("\n" + "="*70)
        print("NUMBER PLATE DETECTION SYSTEM")
        print("="*70)
        print("✓ Camera initialized")
        print("✓ Model ready")
        print("\nKEYBOARD CONTROLS:")
        print("  Q - Quit the application")
        print("  S - Save the current frame with detections")
        print("\nShow your number plate to the camera...")
        print("="*70 + "\n")
        
        frame_count = 0
        plate_count = 0
        
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                
                if not ret:
                    print("Error: Failed to read frame")
                    break
                
                frame_count += 1
                
                # Detect plates
                annotated_frame, detections = self.detect_plates(frame)
                
                # Display frame count and detection count
                info_text = f"Frame: {frame_count} | Plates Found: {len(detections)}"
                cv2.putText(
                    annotated_frame,
                    info_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
                
                # Display detection instruction
                if len(detections) == 0 and frame_count % 30 == 0:
                    cv2.putText(
                        annotated_frame,
                        "Point camera at a number plate",
                        (10, annotated_frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2
                    )
                
                # Display the frame
                cv2.imshow('Number Plate Detection', annotated_frame)
                
                # Print detections to console
                if len(detections) > 0 and (frame_count == 1 or len(detections) > plate_count):
                    plate_count = len(detections)
                    print(f"\n🎯 DETECTION ALERT - Frame {frame_count}:")
                    print(f"   Found {len(detections)} number plate(s)!")
                    for i, det in enumerate(detections):
                        print(f"   • Plate {i+1}: Confidence: {det['confidence']*100:.1f}%")
                
                # Handle keyboard input with proper key checking
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    print("\n\n✓ Quitting application...")
                    self.is_running = False
                
                elif key == ord('s') or key == ord('S'):
                    filename = f"plate_detection_{frame_count}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"\n📁 Frame saved as: {filename}")
        
        except KeyboardInterrupt:
            print("\n\n✓ Interrupted by user")
        
        finally:
            self.cleanup()
    
    
    def cleanup(self):
        """
        Clean up resources
        """
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Resources cleaned up")


def main():
    """
    Main entry point
    """
    print("Initializing Number Plate Detection System...")
    
    # Create detector instance
    detector = NumberPlateDetector()
    
    # Run detection
    detector.run()


if __name__ == "__main__":
    main()
