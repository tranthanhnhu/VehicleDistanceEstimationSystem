"""
Lane Detection with Advanced Techniques
======================================
Combines techniques from advanced_lane_detection with Hough Transform.
- Combined Thresholding (Sobel + HLS)
- Hough Transform
- Temporal Smoothing with Line class
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


class Line:
    """
    Smooth lane line coefficients across multiple frames
    Supports both linear and polynomial (2nd order) curves
    """
    def __init__(self, n=5):
        """n: window size for moving average"""
        self.n = n
        self.detected = False
        
        self.A = []
        self.B = []
        self.C = []
        
        self.A_avg = 0.
        self.B_avg = 0.
        self.C_avg = 0.
    
    def get_fit(self):
        """Return smoothed polynomial coefficients (A, B, C)"""
        return (self.A_avg, self.B_avg, self.C_avg)
    
    def add_fit(self, A, B, C):
        """Add new fit (2nd order polynomial) and update smoothed values"""
        self.A.append(A)
        self.B.append(B)
        self.C.append(C)
        
        if len(self.A) > self.n:
            self.A.pop(0)
            self.B.pop(0)
            self.C.pop(0)
        
        if len(self.A) > 0:
            self.A_avg = np.mean(self.A)
            self.B_avg = np.mean(self.B)
            self.C_avg = np.mean(self.C)
            self.detected = True
        else:
            self.detected = False
        
        return (self.A_avg, self.B_avg, self.C_avg)


left_line = Line(n=5)
right_line = Line(n=5)


def reset_lines():
    """Reset lines when starting new sequence"""
    global left_line, right_line
    left_line = Line(n=5)
    right_line = Line(n=5)


def abs_sobel_thresh(img, orient='x', thresh_min=20, thresh_max=100):
    """Absolute Sobel threshold"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    if orient == 'x':
        abs_sobel = np.absolute(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    else:
        abs_sobel = np.absolute(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    
    scaled_sobel = np.uint8(255 * abs_sobel / np.max(abs_sobel))
    binary_output = np.zeros_like(scaled_sobel)
    binary_output[(scaled_sobel >= thresh_min) & (scaled_sobel <= thresh_max)] = 255
    
    return binary_output


def mag_thresh(img, sobel_kernel=3, mag_thresh=(30, 100)):
    """Magnitude Sobel threshold"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    gradmag = np.sqrt(sobelx**2 + sobely**2)
    
    scale_factor = np.max(gradmag) / 255
    gradmag = (gradmag / scale_factor).astype(np.uint8)
    
    binary_output = np.zeros_like(gradmag)
    binary_output[(gradmag >= mag_thresh[0]) & (gradmag <= mag_thresh[1])] = 255
    
    return binary_output


def dir_threshold(img, sobel_kernel=3, thresh=(0.7, 1.3)):
    """Direction threshold"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
    absgraddir = np.arctan2(np.absolute(sobely), np.absolute(sobelx))
    
    binary_output = np.zeros_like(absgraddir)
    binary_output[(absgraddir >= thresh[0]) & (absgraddir <= thresh[1])] = 255
    
    return binary_output


def hls_thresh(img, thresh=(100, 255)):
    """HLS color space threshold (S channel)"""
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    s_channel = hls[:,:,2]
    binary_output = np.zeros_like(s_channel)
    binary_output[(s_channel > thresh[0]) & (s_channel <= thresh[1])] = 255
    
    return binary_output


def combined_thresh(img):
    """Combined thresholding: Sobel X, Magnitude, Direction, HLS"""
    abs_bin = abs_sobel_thresh(img, orient='x', thresh_min=50, thresh_max=255)
    mag_bin = mag_thresh(img, sobel_kernel=3, mag_thresh=(50, 255))
    dir_bin = dir_threshold(img, sobel_kernel=15, thresh=(0.7, 1.3))
    hls_bin = hls_thresh(img, thresh=(170, 255))
    
    combined = np.zeros_like(dir_bin, dtype=np.uint8)
    combined[((abs_bin == 255) | ((mag_bin == 255) & (dir_bin == 255))) | (hls_bin == 255)] = 255
    
    if len(combined.shape) == 3:
        combined = cv2.cvtColor(combined, cv2.COLOR_BGR2GRAY)
    combined = combined.astype(np.uint8)
    
    return combined


def region_of_interest(image):
    """ROI mask (trapezoid)"""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    height = image.shape[0]
    width = image.shape[1]
    
    bottom_left = (0, height)
    bottom_right = (width, height)
    top_left = (int(width * 0.2), int(height * 0.4))
    top_right = (int(width * 0.8), int(height * 0.4))
    
    polygons = np.array([[bottom_left, bottom_right, top_right, top_left]], dtype=np.int32)
    
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def draw_lane_lines(image, lines):
    """
    Draw lane lines with Hough Transform and temporal smoothing
    Uses 2nd order polynomial (parabola) to handle curves and dashed lines
    """
    global left_line, right_line
    
    height, width = image.shape[:2]
    midpoint = width / 2
    bottom_of_image = height
    
    left_xs = []
    left_ys = []
    right_xs = []
    right_ys = []
    
    if lines is not None:
        for line in lines:
            for x1, y1, x2, y2 in line:
                if abs(x2 - x1) < 5:
                    continue
                
                try:
                    slope_temp = (y2 - y1) / (x2 - x1) if abs(x2 - x1) > 0.001 else 0
                except:
                    continue
                
                if abs(slope_temp) > 0.001:
                    x_at_bottom = x1 + (bottom_of_image - y1) / slope_temp
                else:
                    x_at_bottom = x1
                
                if slope_temp < 0:
                    if x_at_bottom < midpoint * 1.2 and (x1 < midpoint * 1.15 or x2 < midpoint * 1.15):
                        left_xs.append(x1)
                        left_ys.append(y1)
                        left_xs.append(x2)
                        left_ys.append(y2)
                elif slope_temp > 0:
                    if x_at_bottom > midpoint * 0.8 and (x1 > midpoint * 0.85 or x2 > midpoint * 0.85):
                        right_xs.append(x1)
                        right_ys.append(y1)
                        right_xs.append(x2)
                        right_ys.append(y2)
        
        if len(left_xs) >= 3:
            try:
                left_xs_arr = np.array(left_xs)
                left_ys_arr = np.array(left_ys)
                
                if len(left_xs_arr) > 5:
                    x_median = np.median(left_xs_arr)
                    x_q1 = np.percentile(left_xs_arr, 25)
                    x_q3 = np.percentile(left_xs_arr, 75)
                    x_iqr = x_q3 - x_q1
                    
                    mask = np.abs(left_xs_arr - x_median) < 2.5 * x_iqr
                    left_xs_arr = left_xs_arr[mask]
                    left_ys_arr = left_ys_arr[mask]
                
                if len(left_xs_arr) >= 3:
                    weights = np.ones(len(left_ys_arr))
                    y_max = np.max(left_ys_arr)
                    y_min = np.min(left_ys_arr)
                    if y_max > y_min:
                        weights = 1.0 + 2.0 * (left_ys_arr - y_min) / (y_max - y_min)
                    
                    left_fit = np.polyfit(left_ys_arr, left_xs_arr, 2, w=weights)
                    A, B, C = left_fit[0], left_fit[1], left_fit[2]
                    
                    y_test = np.array([min(left_ys_arr), max(left_ys_arr)])
                    x_test = A * y_test**2 + B * y_test + C
                    
                    x_valid = True
                    if np.any(x_test < -width * 0.1) or np.any(x_test >= width * 1.1):
                        x_valid = False
                    
                    x_bottom_test = A * bottom_of_image**2 + B * bottom_of_image + C
                    if x_bottom_test < -width * 0.1 or x_bottom_test > midpoint * 1.3:
                        x_valid = False
                    
                    if abs(A) > 0.003:
                        x_valid = False
                    
                    if x_valid:
                        left_line.add_fit(A, B, C)
                        left_A, left_B, left_C = left_line.get_fit()
                    else:
                        if len(left_xs_arr) >= 2:
                            left_fit_linear = np.polyfit(left_ys_arr, left_xs_arr, 1, w=weights)
                            left_line.add_fit(0, left_fit_linear[0], left_fit_linear[1])
                            left_A, left_B, left_C = left_line.get_fit()
                        elif left_line.detected:
                            left_A, left_B, left_C = left_line.get_fit()
                        else:
                            left_A, left_B, left_C = None, None, None
                else:
                    if left_line.detected:
                        left_A, left_B, left_C = left_line.get_fit()
                    else:
                        left_A, left_B, left_C = None, None, None
            except:
                if left_line.detected:
                    left_A, left_B, left_C = left_line.get_fit()
                else:
                    left_A, left_B, left_C = None, None, None
        elif left_line.detected:
            left_A, left_B, left_C = left_line.get_fit()
        else:
            left_A, left_B, left_C = None, None, None
        
        if len(right_xs) >= 3:
            try:
                right_xs_arr = np.array(right_xs)
                right_ys_arr = np.array(right_ys)
                
                if len(right_xs_arr) > 5:
                    x_median = np.median(right_xs_arr)
                    x_q1 = np.percentile(right_xs_arr, 25)
                    x_q3 = np.percentile(right_xs_arr, 75)
                    x_iqr = x_q3 - x_q1
                    
                    mask = np.abs(right_xs_arr - x_median) < 2.5 * x_iqr
                    right_xs_arr = right_xs_arr[mask]
                    right_ys_arr = right_ys_arr[mask]
                
                if len(right_xs_arr) >= 3:
                    weights = np.ones(len(right_ys_arr))
                    y_max = np.max(right_ys_arr)
                    y_min = np.min(right_ys_arr)
                    if y_max > y_min:
                        weights = 1.0 + 2.0 * (right_ys_arr - y_min) / (y_max - y_min)
                    
                    right_fit = np.polyfit(right_ys_arr, right_xs_arr, 2, w=weights)
                    A, B, C = right_fit[0], right_fit[1], right_fit[2]
                    
                    y_test = np.array([min(right_ys_arr), max(right_ys_arr)])
                    x_test = A * y_test**2 + B * y_test + C
                    
                    x_valid = True
                    if np.any(x_test < -width * 0.1) or np.any(x_test >= width * 1.1):
                        x_valid = False
                    
                    x_bottom_test = A * bottom_of_image**2 + B * bottom_of_image + C
                    if x_bottom_test < midpoint * 0.7 or x_bottom_test > width * 1.1:
                        x_valid = False
                    
                    if abs(A) > 0.003:
                        x_valid = False
                    
                    if x_valid:
                        right_line.add_fit(A, B, C)
                        right_A, right_B, right_C = right_line.get_fit()
                    else:
                        if len(right_xs_arr) >= 2:
                            right_fit_linear = np.polyfit(right_ys_arr, right_xs_arr, 1, w=weights)
                            right_line.add_fit(0, right_fit_linear[0], right_fit_linear[1])
                            right_A, right_B, right_C = right_line.get_fit()
                        elif right_line.detected:
                            right_A, right_B, right_C = right_line.get_fit()
                        else:
                            right_A, right_B, right_C = None, None, None
                else:
                    if right_line.detected:
                        right_A, right_B, right_C = right_line.get_fit()
                    else:
                        right_A, right_B, right_C = None, None, None
            except:
                if right_line.detected:
                    right_A, right_B, right_C = right_line.get_fit()
                else:
                    right_A, right_B, right_C = None, None, None
        elif right_line.detected:
            right_A, right_B, right_C = right_line.get_fit()
        else:
            right_A, right_B, right_C = None, None, None
    else:
        if left_line.detected and right_line.detected:
            left_A, left_B, left_C = left_line.get_fit()
            right_A, right_B, right_C = right_line.get_fit()
        else:
            return np.zeros_like(image), None, None
    
    line_image = np.zeros_like(image)
    line_thickness = 6
    
    left_lane_params = None
    right_lane_params = None
    
    if left_A is not None and left_B is not None and left_C is not None:
        if left_ys:
            y_top = max(0, min(left_ys))
            y_bottom = min(height - 1, max(left_ys))
        else:
            y_top = int(height * 0.4)
            y_bottom = height - 1
        
        ploty = np.linspace(y_top, y_bottom, max(50, y_bottom - y_top)).astype(int)
        plotx = (left_A * ploty**2 + left_B * ploty + left_C).astype(int)
        
        plotx = np.clip(plotx, 0, int(midpoint * 1.3))
        plotx = np.clip(plotx, 0, width - 1)
        ploty = np.clip(ploty, 0, height - 1)
        
        x_range = np.max(plotx) - np.min(plotx)
        if x_range > width * 0.6:
            if len(left_ys) >= 2:
                left_fit_linear = np.polyfit(left_ys, left_xs, 1)
                plotx = (left_fit_linear[0] * ploty + left_fit_linear[1]).astype(int)
                plotx = np.clip(plotx, 0, int(midpoint * 1.3))
        
        points = np.array(list(zip(plotx, ploty)), np.int32)
        cv2.polylines(line_image, [points], False, (0, 0, 255), line_thickness)
        
        x_bottom = int(left_A * y_bottom**2 + left_B * y_bottom + left_C)
        x_bottom = max(0, min(int(midpoint * 1.3), x_bottom))
        left_lane_params = (left_A, left_B, left_C, x_bottom)
    
    if right_A is not None and right_B is not None and right_C is not None:
        if right_ys:
            y_top = max(0, min(right_ys))
            y_bottom = min(height - 1, max(right_ys))
        else:
            y_top = int(height * 0.4)
            y_bottom = height - 1
        
        ploty = np.linspace(y_top, y_bottom, max(50, y_bottom - y_top)).astype(int)
        plotx = (right_A * ploty**2 + right_B * ploty + right_C).astype(int)
        
        plotx = np.clip(plotx, int(midpoint * 0.7), width - 1)
        plotx = np.clip(plotx, 0, width - 1)
        ploty = np.clip(ploty, 0, height - 1)
        
        x_range = np.max(plotx) - np.min(plotx)
        if x_range > width * 0.6:
            if len(right_ys) >= 2:
                right_fit_linear = np.polyfit(right_ys, right_xs, 1)
                plotx = (right_fit_linear[0] * ploty + right_fit_linear[1]).astype(int)
                plotx = np.clip(plotx, int(midpoint * 0.7), width - 1)
        
        points = np.array(list(zip(plotx, ploty)), np.int32)
        cv2.polylines(line_image, [points], False, (0, 255, 0), line_thickness)
        
        x_bottom = int(right_A * y_bottom**2 + right_B * y_bottom + right_C)
        x_bottom = max(int(midpoint * 0.7), min(width - 1, x_bottom))
        right_lane_params = (right_A, right_B, right_C, x_bottom)
    
    return line_image, left_lane_params, right_lane_params


def process_image(image):
    """Main pipeline with advanced techniques"""
    binary = combined_thresh(image)
    
    if len(binary.shape) == 3:
        binary = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)
    binary = binary.astype(np.uint8)
    
    cropped = region_of_interest(binary)
    
    if len(cropped.shape) == 3:
        cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    cropped = cropped.astype(np.uint8)
    
    lines = None
    for threshold in [50, 40, 30, 20, 15]:
        lines = cv2.HoughLinesP(
            cropped,
            2,
            np.pi/180,
            threshold,
            np.array([]),
            minLineLength=15,
            maxLineGap=20
        )
        if lines is not None and len(lines) >= 3:
            break
    
    line_image, left_lane_params, right_lane_params = draw_lane_lines(image, lines)
    
    combo_image = cv2.addWeighted(image, 0.8, line_image, 1.0, 0)
    
    lane_params = (left_lane_params, right_lane_params)
    return combo_image, lane_params


def process_image_sequence(image_folder: Path, output_folder: Path):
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
        
        result, lane_params = process_image(image)
        
        output_path = output_folder / img_path.name
        cv2.imwrite(str(output_path), result)
        
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(image_files)} images...")
    
    print(f"[OK] Results saved to: {output_folder}")


def test_single_image(image_path: str):
    """Test on a single image"""
    print(f"\nTesting: {Path(image_path).name}")
    
    reset_lines()
    
    img_array = np.fromfile(image_path, np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if image is None:
        print(f"[Error] Could not read image")
        return
    
    height, width = image.shape[:2]
    print(f"Image size: {width}x{height}")
    
    result, lane_params = process_image(image)
    
    cv2.imwrite("test_lane_output.jpg", result)
    print(f"Saved test output to: test_lane_output.jpg")
    
    binary = combined_thresh(image)
    roi = region_of_interest(binary)
    
    cv2.imwrite("test_binary.jpg", binary)
    cv2.imwrite("test_roi.jpg", roi)
    print(f"Saved intermediate steps: test_binary.jpg, test_roi.jpg")
    
    left_params, right_params = lane_params
    if left_params:
        A, B, C, x_bottom = left_params
        print(f"Left lane: A={A:.6f}, B={B:.3f}, C={C:.1f}, x_bottom={x_bottom}")
    if right_params:
        A, B, C, x_bottom = right_params
        print(f"Right lane: A={A:.6f}, B={B:.3f}, C={C:.1f}, x_bottom={x_bottom}")


def main():
    """Main function"""
    print("=" * 60)
    print("LANE DETECTION")
    print("=" * 60)
    
    test_image = "Test sequences_Vehicle distance estimation/作業/test image/01/314.jpg"
    if Path(test_image).exists():
        test_single_image(test_image)
        print("\n" + "=" * 60)
    
    base_path = Path("Test sequences_Vehicle distance estimation/作業/test image")
    
    sequences = ["01", "02", "03"]
    
    for seq in sequences:
        image_folder = base_path / seq
        output_folder = Path("lane_results") / f"sequence_{seq}"
        
        if image_folder.exists():
            process_image_sequence(image_folder, output_folder)
        else:
            print(f"[Warning] Folder not found: {image_folder}")
    
    print("=" * 60)
    print("PROCESSING COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
