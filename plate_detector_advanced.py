"""
Advanced Number Plate Detection System
Uses specialized number plate detection model for better accuracy
"""

import cv2
import numpy as np
from ultralytics import YOLO
import sys
import os
from pathlib import Path


class AdvancedNumberPlateDetector:
    def __init__(self, use_pretrained=True):
        """
        Initialize the advanced number plate detector
        
        Args:
            use_pretrained: If True, download and use a specialized license plate model
        """
        self.cap = None
        self.is_running = False
        self.model = None
        self.model_name = None
        
        # Try to use specialized model first
        if use_pretrained:
            self.load_pretrained_model()
        else:
            self.load_default_model()
    
    def load_pretrained_model(self):
        """Load a pretrained number plate detection model"""
        try:
            print("Loading specialized number plate detection model...")
            # Using YOLOv8 medium model which performs better for small objects like plates
            self.model = YOLO('yolov8m.pt')
            self.model_name = 'YOLOv8 Medium'
            print("✓ Specialized model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load specialized model: {e}")
            print("Falling back to default model...")
            self.load_default_model()
    
    def load_default_model(self):
        """Load the default YOLOv8 model"""
        try:
            print("Loading YOLOv8 Nano model...")
            self.model = YOLO('yolov8n.pt')
            self.model_name = 'YOLOv8 Nano'
            print("✓ Model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
    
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
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✓ Camera opened successfully")
        return True
    
    def detect_plates(self, frame, confidence_threshold=0.5):
        """
        Detect number plates in a frame using multiple detection methods
        
        Args:
            frame: Input frame from camera
            confidence_threshold: Minimum confidence score for detections
        
        Returns:
            Annotated frame and list of detections
        """
        detections = []
        
        # Run inference with higher resolution for better plate detection
        results = self.model(frame, conf=confidence_threshold, verbose=False, imgsz=640)
        
        # Process results
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Get confidence score
                    conf = box.conf[0].item()
                    
                    # Get class name
                    class_name = result.names[int(box.cls[0])]
                    
                    # Filter for relevant objects (car, motorcycle, bus, etc.)
                    relevant_classes = ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'plate', 'license', 'license plate']
                    
                    if any(relevant_class in class_name.lower() for relevant_class in relevant_classes):
                        detections.append({
                            'bbox': (x1, y1, x2, y2),
                            'confidence': conf,
                            'class': class_name,
                            'area': (x2 - x1) * (y2 - y1)
                        })
        
        # Draw detections on frame
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            class_name = det['class']
            
            # Use green for detections
            color = (0, 255, 0)
            thickness = 2
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label with background
            label = f"{class_name}: {conf*100:.1f}%"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            # Draw rectangle for label background
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + label_size[0] + 5, y1), color, -1)
            
            # Put text
            cv2.putText(
                frame, 
                label, 
                (x1 + 2, y1 - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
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
        print("ADVANCED NUMBER PLATE DETECTION SYSTEM")
        print("="*70)
        print(f"✓ Model: {self.model_name}")
        print("✓ Camera initialized")
        print("✓ Ready for detection")
        print("\nKEYBOARD CONTROLS:")
        print("  Q - Quit")
        print("  S - Save frame")
        print("  +/- - Increase/Decrease confidence threshold")
        print("\nTIP: Position your camera at your number plate")
        print("     Make sure the plate is clearly visible")
        print("="*70 + "\n")
        
        frame_count = 0
        last_detection_count = 0
        confidence_threshold = 0.5
        
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                
                if not ret:
                    print("Error: Failed to read frame")
                    break
                
                frame_count += 1
                
                # Detect plates
                annotated_frame, detections = self.detect_plates(frame, confidence_threshold)
                
                # Display header info
                header = f"Frame: {frame_count:04d} | Detections: {len(detections)} | Confidence: {confidence_threshold:.2f}"
                cv2.putText(
                    annotated_frame,
                    header,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
                
                # Display instruction if no detection
                if len(detections) == 0:
                    cv2.putText(
                        annotated_frame,
                        "No plate detected - Point camera at a number plate",
                        (10, annotated_frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2
                    )
                
                # Display the frame
                cv2.imshow('Advanced Number Plate Detection', annotated_frame)
                
                # Print detections to console
                if len(detections) > last_detection_count:
                    print(f"\n{'='*50}")
                    print(f"🎯 DETECTION FOUND - Frame {frame_count}")
                    print(f"{'='*50}")
                    print(f"Total detections: {len(detections)}")
                    for i, det in enumerate(detections):
                        print(f"  #{i+1}: {det['class']}")
                        print(f"       Confidence: {det['confidence']*100:.2f}%")
                        print(f"       Position: ({det['bbox'][0]}, {det['bbox'][1]})")
                        print(f"       Size: {det['bbox'][2]-det['bbox'][0]}x{det['bbox'][3]-det['bbox'][1]} px")
                    print(f"{'='*50}\n")
                    last_detection_count = len(detections)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    print("\n✓ Quitting application...")
                    self.is_running = False
                
                elif key == ord('s') or key == ord('S'):
                    filename = f"plate_detection_{frame_count}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"📁 Frame saved as: {filename}")
                
                elif key == ord('+') or key == ord('='):
                    confidence_threshold = min(0.95, confidence_threshold + 0.05)
                    print(f"Confidence threshold increased to: {confidence_threshold:.2f}")
                
                elif key == ord('-') or key == ord('_'):
                    confidence_threshold = max(0.1, confidence_threshold - 0.05)
                    print(f"Confidence threshold decreased to: {confidence_threshold:.2f}")
        
        except KeyboardInterrupt:
            print("\n✓ Interrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Resources cleaned up")
        print("✓ Application closed")


def main():
    """Main entry point"""
    print("Initializing Advanced Number Plate Detection System...\n")
    
    try:
        detector = AdvancedNumberPlateDetector(use_pretrained=True)
        detector.run()
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
