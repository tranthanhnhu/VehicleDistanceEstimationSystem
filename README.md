# Vehicle Distance Estimation System

A computer vision system for estimating the distance to vehicles ahead using lane detection and YOLOv8 object detection. This project implements advanced lane detection techniques combined with vehicle detection to calculate real-world distances.

## Features

- **Advanced Lane Detection**: Uses combined thresholding (Sobel + HLS), Hough Transform, and temporal smoothing with polynomial fitting
- **Vehicle Detection**: Multi-strategy YOLOv8 detection with CLAHE, Gamma correction, and Histogram equalization
- **Tire Bottom Refinement**: Precise localization of tire-road contact point by scanning bottom 15% of bounding box
- **Lane Filtering**: Only calculates distance for vehicles within the detected lane polygon
- **Distance Calculation**: Uses calibrated "Golden Formula" to map image coordinates to real-world distances
- **Video Output**: Automatically creates MP4 videos from processed image sequences

## Requirements

- Python 3.7+
- OpenCV
- NumPy
- SciPy
- Matplotlib
- Pandas
- Ultralytics (YOLOv8)

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download YOLOv8 model (automatically downloaded on first run, or manually place `yolov8n.pt` in project root)

## Project Structure

```
RobotArm/
├── calibration_tool.py          # Phase 1: Manual calibration tool
├── lane_detection.py             # Lane detection with advanced techniques
├── vehicle_distance.py            # Phase 2: Vehicle distance estimation
├── requirements.txt               # Python dependencies
├── yolov8n.pt                    # YOLOv8 model weights
├── calibration_data.csv          # Calibration data (generated)
├── Vehicle photo for distance calibration/  # Calibration images
└── Test sequences_Vehicle distance estimation/  # Test image sequences
```

## Usage

### Phase 1: Calibration

1. Run the calibration tool to collect (distance, y_coordinate) pairs:
```bash
python calibration_tool.py
```

2. The tool will:
   - Load images from `Vehicle photo for distance calibration/`
   - Allow manual clicking on tire bottom points
   - Perform curve fitting (Power Law and Logarithmic models)
   - Calculate R-squared values
   - Export calibration data to `calibration_data.csv`
   - Display the "Golden Formula" parameters

### Phase 2: Lane Detection

Run lane detection on test sequences:
```bash
python lane_detection.py
```

Output: `lane_results/sequence_XX/` folders with detected lane lines drawn on images.

### Phase 3: Vehicle Distance Estimation

Run the complete vehicle distance estimation system:
```bash
python vehicle_distance.py
```

This will:
- Detect lanes (used for filtering, not displayed)
- Detect vehicles using YOLOv8
- Refine tire bottom points
- Filter vehicles by lane polygon
- Calculate distances using Golden Formula
- Display distance/No car at top-center
- Save processed images to `distance_results/sequence_XX/`
- Create MP4 videos at `distance_results/sequence_XX.mp4`

## Output

### Image Output
- **Bounding boxes**: Red rectangles around detected vehicles in lane
- **Tire bottom point**: Blue circle marking the tire-road contact point
- **Distance text**: Red text at top-center showing distance in meters (e.g., "4.5m")
- **No car**: Red "No car" text when no vehicle is detected in lane

### Video Output
- MP4 files with FPS=5 (adjustable in code)
- Same annotations as image output

## Golden Formula

The distance calculation uses a power law model:
```
d = a * (y - y_horizon)^b
```

Where:
- `d`: Distance in meters
- `y`: Y-coordinate of tire bottom in image
- `a`, `b`, `y_horizon`: Calibrated parameters from Phase 1

Default parameters (from calibration):
- `a = 367871.4`
- `b = -2.061256`
- `y_horizon = 52.85`

## Technical Details

### Lane Detection
- **Combined Thresholding**: Sobel X, Magnitude, Direction, and HLS S-channel
- **Hough Transform**: Detects line segments
- **Polynomial Fitting**: 2nd order polynomial (parabola) for smooth curves
- **Temporal Smoothing**: Moving average over 5 frames
- **Weighted Fitting**: Higher weights for points closer to camera
- **Outlier Removal**: IQR-based filtering

### Vehicle Detection
- **Multi-Strategy**: Original, CLAHE, Gamma correction, Histogram equalization
- **Non-Maximum Suppression**: Removes duplicate detections
- **Confidence Threshold**: 0.15 (low for small/dark vehicles)
- **Minimum Area**: 250 pixels

### Lane Filtering
- Creates polygon from left and right lane parameters
- Checks if tire bottom point or bbox center is inside polygon
- Only processes vehicles within lane

## File Descriptions

### `calibration_tool.py`
Interactive tool for manual calibration. Click on tire bottom points in calibration images to collect data pairs.

### `lane_detection.py`
Advanced lane detection using combined thresholding and Hough Transform. Returns lane parameters for filtering.

### `vehicle_distance.py`
Main system that combines lane detection, vehicle detection, and distance calculation. Processes image sequences and creates videos.

## Notes

- Lane lines and polygon are detected but not displayed in final output (only used for filtering)
- Only vehicles within the detected lane are shown
- Distance is calculated for the closest vehicle in lane
- Video FPS can be adjusted in `vehicle_distance.py` (default: 5)

## License

This project is for educational purposes (Intelligent vision system course).

