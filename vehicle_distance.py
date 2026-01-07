"""
Vehicle Distance Estimation with Advanced Lane Detection
======================================================
- Lane Detection: Uses lane_detection.py
- Vehicle Detection: YOLOv8
- Tire Bottom Refinement: Scan bottom 15% of YOLO bbox
- Lane Filtering: Only calculate distance for vehicles in lane polygon
- Distance Display: Show at top-center (small number)
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
from ultralytics import YOLO
import sys

from lane_detection import process_image as detect_lanes, reset_lines


class VehicleDetector:
    """YOLOv8 Vehicle Detection"""
    
    def __init__(self, model_path: str = "yolov8n.pt"):
        """Initialize YOLO model"""
        try:
            self.model = YOLO(model_path)
            print(f"[OK] YOLO model loaded: {model_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load YOLO model: {e}")
            sys.exit(1)
    
    def detect_vehicles(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect vehicles using multiple preprocessing methods for stability
        
        Returns:
            List of (x1, y1, x2, y2, confidence) bounding boxes
            Only returns 'car', 'truck', 'bus', 'motorcycle' classes
        """
        vehicles = []
        vehicle_classes = [2, 3, 5, 7]
        
        results_original = self.model(image, verbose=False, conf=0.15)
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        enhanced_clahe = cv2.merge([l_enhanced, a, b])
        enhanced_clahe = cv2.cvtColor(enhanced_clahe, cv2.COLOR_LAB2BGR)
        results_clahe = self.model(enhanced_clahe, verbose=False, conf=0.15)
        
        gamma = 1.5
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        enhanced_gamma = cv2.LUT(image, table)
        results_gamma = self.model(enhanced_gamma, verbose=False, conf=0.15)
        
        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        enhanced_hist = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        results_hist = self.model(enhanced_hist, verbose=False, conf=0.15)
        
        all_detections = []
        
        for results, method in [(results_original, 'original'), 
                                (results_clahe, 'clahe'),
                                (results_gamma, 'gamma'),
                                (results_hist, 'hist')]:
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    if cls in vehicle_classes and conf > 0.15:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        bbox_area = (x2 - x1) * (y2 - y1)
                        if bbox_area > 250:
                            all_detections.append((int(x1), int(y1), int(x2), int(y2), conf, method))
        
        if len(all_detections) > 0:
            boxes_np = np.array([[x1, y1, x2, y2, conf] for x1, y1, x2, y2, conf, _ in all_detections])
            
            indices = cv2.dnn.NMSBoxes(
                boxes_np[:, :4].tolist(),
                boxes_np[:, 4].tolist(),
                0.15,
                0.5
            )
            
            if len(indices) > 0:
                for i in indices.flatten():
                    x1, y1, x2, y2, conf, method = all_detections[i]
                    vehicles.append((x1, y1, x2, y2, conf))
            else:
                all_detections.sort(key=lambda x: x[4], reverse=True)
                for x1, y1, x2, y2, conf, method in all_detections[:5]:
                    vehicles.append((x1, y1, x2, y2, conf))
        
        return vehicles


class TireBottomDetector:
    """Find precise tire bottom point from YOLO bbox"""
    
    def find_tire_bottom(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[int]:
        """
        Find Y-coordinate of tire bottom from bottom 15% of YOLO bbox
        
        Args:
            image: Original image
            bbox: (x1, y1, x2, y2) bounding box from YOLO
            
        Returns:
            Y-coordinate of tire bottom or None
        """
        x1, y1, x2, y2 = bbox
        height, width = image.shape[:2]
        
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        bbox_height = y2 - y1
        scan_start_y = int(y2 - bbox_height * 0.15)
        scan_start_y = max(y1, scan_start_y)
        
        roi = image[scan_start_y:y2, x1:x2]
        
        if roi.size == 0:
            return None
        
        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi
        
        tire_bottom_y = None
        
        for y_offset in range(roi_gray.shape[0] - 1, 0, -1):
            y_abs = scan_start_y + y_offset
            
            if y_abs >= height:
                continue
            
            row_current = roi_gray[y_offset, :]
            row_above = roi_gray[y_offset - 1, :]
            
            gradient = np.abs(row_current.astype(np.float32) - row_above.astype(np.float32))
            max_gradient = np.max(gradient)
            
            if max_gradient > 30:
                tire_bottom_y = y_abs
                break
        
        if tire_bottom_y is None:
            tire_bottom_y = y2
        
        return tire_bottom_y


class LanePolygonFilter:
    """Create lane polygon and check if vehicle is in lane"""
    
    def get_lane_polygon(self, left_params, right_params, image_shape: Tuple[int, int]) -> Optional[np.ndarray]:
        """
        Create polygon from left and right lane parameters
        
        Args:
            left_params: (A, B, C, x_bottom) or None
            right_params: (A, B, C, x_bottom) or None
            image_shape: (height, width)
            
        Returns:
            Polygon points or None
        """
        height, width = image_shape
        
        if left_params is None and right_params is None:
            return None
        
        y_samples = np.linspace(int(height * 0.3), height - 1, 20).astype(int)
        
        polygon_points = []
        
        for y in y_samples:
            left_x = None
            right_x = None
            
            if left_params is not None:
                A, B, C, _ = left_params
                left_x = int(A * y**2 + B * y + C)
                left_x = max(0, min(width - 1, left_x))
            
            if right_params is not None:
                A, B, C, _ = right_params
                right_x = int(A * y**2 + B * y + C)
                right_x = max(0, min(width - 1, right_x))
            
            if left_x is None and right_x is not None:
                left_x = max(0, right_x - 100)
            elif right_x is None and left_x is not None:
                right_x = min(width - 1, left_x + 100)
            
            if left_x is not None and right_x is not None:
                polygon_points.append([left_x, y])
        
        for y in reversed(y_samples):
            if right_params is not None:
                A, B, C, _ = right_params
                right_x = int(A * y**2 + B * y + C)
                right_x = max(0, min(width - 1, right_x))
                polygon_points.append([right_x, y])
        
        if len(polygon_points) < 3:
            return None
        
        return np.array(polygon_points, dtype=np.int32)
    
    def is_vehicle_in_lane(self, tire_bottom_point: Tuple[int, int], lane_polygon: np.ndarray) -> bool:
        """
        Check if tire bottom point is inside lane polygon
        
        Args:
            tire_bottom_point: (x, y) of tire bottom
            lane_polygon: Polygon points
            
        Returns:
            True if in lane
        """
        if lane_polygon is None:
            return False
        
        x, y = tire_bottom_point
        result = cv2.pointPolygonTest(lane_polygon, (x, y), False)
        return result >= 0


class DistanceCalculator:
    """Calculate distance using Golden Formula"""
    
    def __init__(self):
        """Initialize with Golden Formula parameters"""
        self.a = 367871.4
        self.b = -2.061256
        self.y_horizon = 52.85
        self.calibration_height = 426
    
    def calculate_distance(self, tire_bottom_y: int, current_image_height: int) -> float:
        """
        Calculate distance from tire bottom Y-coordinate
        
        Args:
            tire_bottom_y: Y-coordinate of tire bottom
            current_image_height: Current image height
            
        Returns:
            Distance in meters
        """
        if current_image_height != self.calibration_height:
            scale_factor = self.calibration_height / current_image_height
            tire_bottom_y = int(tire_bottom_y * scale_factor)
        
        if tire_bottom_y <= self.y_horizon:
            return float('inf')
        
        distance = self.a * np.power(tire_bottom_y - self.y_horizon, self.b)
        return max(0, distance)


class VideoProcessor:
    """Process video/image sequence and display results"""
    
    def __init__(self):
        self.vehicle_detector = VehicleDetector()
        self.tire_detector = TireBottomDetector()
        self.lane_filter = LanePolygonFilter()
        self.distance_calc = DistanceCalculator()
    
    def process_frame(self, image: np.ndarray) -> np.ndarray:
        """
        Process one frame: detect lanes, vehicles, calculate distance
        
        Returns:
            Image with results drawn
        """
        height, width = image.shape[:2]
        result_image = image.copy()
        
        lane_image, lane_params = detect_lanes(image)
        left_params, right_params = lane_params
        
        lane_polygon = None
        if left_params is not None or right_params is not None:
            lane_polygon = self.lane_filter.get_lane_polygon(left_params, right_params, (height, width))
        
        vehicles = self.vehicle_detector.detect_vehicles(image)
        
        vehicles_in_lane = []
        vehicles_out_lane = []
        
        for x1, y1, x2, y2, conf in vehicles:
            tire_bottom_y = self.tire_detector.find_tire_bottom(image, (x1, y1, x2, y2))
            
            if tire_bottom_y is None:
                tire_bottom_y = y2
            
            distance = self.distance_calc.calculate_distance(tire_bottom_y, height)
            
            if distance >= 300:
                continue
            
            tire_bottom_point = ((x1 + x2) // 2, tire_bottom_y)
            bbox_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            in_lane = False
            if lane_polygon is not None:
                in_lane = (self.lane_filter.is_vehicle_in_lane(tire_bottom_point, lane_polygon) or
                          self.lane_filter.is_vehicle_in_lane(bbox_center, lane_polygon))
            else:
                center_x = (x1 + x2) // 2
                if abs(center_x - width // 2) < width * 0.3:
                    in_lane = True
            
            if in_lane:
                vehicles_in_lane.append((distance, x1, y1, x2, y2, tire_bottom_y, conf))
            else:
                vehicles_out_lane.append((distance, x1, y1, x2, y2, tire_bottom_y, conf))
        
        distances = vehicles_in_lane
        
        min_distance = None
        for distance, x1, y1, x2, y2, tire_y, conf in distances:
            color = (0, 0, 255)
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            cv2.circle(result_image, ((x1 + x2) // 2, tire_y), 5, (255, 0, 0), -1)
            
            if min_distance is None or distance < min_distance:
                min_distance = distance
        
        if min_distance is not None:
            distance_text = f"{min_distance:.1f}m"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            color = (0, 0, 255)
            
            (text_width, text_height), baseline = cv2.getTextSize(distance_text, font, font_scale, thickness)
            text_x = (width - text_width) // 2
            text_y = 30
            
            overlay = result_image.copy()
            cv2.rectangle(overlay, (text_x - 5, text_y - text_height - 5), 
                         (text_x + text_width + 5, text_y + baseline + 5), (0, 0, 0), -1)
            result_image = cv2.addWeighted(result_image, 0.7, overlay, 0.3, 0)
            cv2.putText(result_image, distance_text, (text_x, text_y), font, font_scale, color, thickness)
        else:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            color = (0, 0, 255)
            text = "No car"
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            text_x = (width - text_width) // 2
            text_y = 30
            
            overlay = result_image.copy()
            cv2.rectangle(overlay, (text_x - 5, text_y - text_height - 5), 
                         (text_x + text_width + 5, text_y + baseline + 5), (0, 0, 0), -1)
            result_image = cv2.addWeighted(result_image, 0.7, overlay, 0.3, 0)
            cv2.putText(result_image, text, (text_x, text_y), font, font_scale, color, thickness)
        
        return result_image
    
    def process_image_sequence(self, image_folder: Path, output_folder: Path):
        """Process image sequence"""
        output_folder.mkdir(parents=True, exist_ok=True)
        
        reset_lines()
        
        image_files = sorted(image_folder.glob("*.jpg"))
        
        if len(image_files) == 0:
            print(f"[Warning] No images found in {image_folder}")
            return
        
        print(f"Processing {len(image_files)} images from {image_folder.name}...")
        
        for idx, img_path in enumerate(image_files):
            img_array = np.fromfile(str(img_path), np.uint8)
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if image is None:
                print(f"[Warning] Could not read {img_path.name}")
                continue
            
            result = self.process_frame(image)
            
            output_path = output_folder / img_path.name
            cv2.imwrite(str(output_path), result)
            
            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(image_files)} images...")
        
        print(f"[OK] Results saved to: {output_folder}")
    
    def create_video_from_images(self, image_folder: Path, output_video_path: Path, fps: int = 10):
        """
        Create MP4 video from processed images
        
        Args:
            image_folder: Folder containing result images
            output_video_path: Output video file path
            fps: Frames per second
        """
        image_files = sorted(image_folder.glob("*.jpg"))
        
        if len(image_files) == 0:
            print(f"[Warning] No images found in {image_folder} to create video")
            return
        
        print(f"Creating video from {len(image_files)} images...")
        
        img_array = np.fromfile(str(image_files[0]), np.uint8)
        first_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if first_image is None:
            print(f"[Error] Could not read first image: {image_files[0]}")
            return
        
        height, width = first_image.shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"[Error] Could not create video writer")
            return
        
        for idx, img_path in enumerate(image_files):
            img_array = np.fromfile(str(img_path), np.uint8)
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if image is None:
                print(f"[Warning] Could not read {img_path.name}, skipping...")
                continue
            
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height))
            
            out.write(image)
            
            if (idx + 1) % 10 == 0:
                print(f"  Written {idx + 1}/{len(image_files)} frames...")
        
        out.release()
        print(f"[OK] Video saved to: {output_video_path}")


def main():
    """Main function"""
    print("=" * 60)
    print("VEHICLE DISTANCE ESTIMATION")
    print("=" * 60)
    
    processor = VideoProcessor()
    
    base_path = Path("Test sequences_Vehicle distance estimation/作業/test image")
    
    sequences = ["01", "02", "03"]
    
    for seq in sequences:
        image_folder = base_path / seq
        output_folder = Path("distance_results") / f"sequence_{seq}"
        
        if image_folder.exists():
            processor.process_image_sequence(image_folder, output_folder)
            
            video_path = Path("distance_results") / f"sequence_{seq}.mp4"
            processor.create_video_from_images(output_folder, video_path, fps=5)
        else:
            print(f"[Warning] Folder not found: {image_folder}")
    
    print("=" * 60)
    print("PROCESSING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
