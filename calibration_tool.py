"""
Vehicle Distance Estimation - Phase 1: Manual Calibration Tool
=============================================================
This script allows manual annotation of tire contact points on calibration images
and performs curve fitting to establish the distance-to-Y-coordinate mapping.
"""

import os
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path
from typing import List, Tuple, Optional


class CalibrationTool:
    """Main class for calibration data collection and curve fitting."""
    
    def __init__(self, calibration_folder: str = "Vehicle photo for distance calibration"):
        """
        Initialize the calibration tool.
        
        Args:
            calibration_folder: Path to folder containing calibration images
        """
        self.calibration_folder = Path(calibration_folder)
        self.data_points: List[Tuple[float, int]] = []  # List of (distance, y_coordinate) pairs
        self.current_image_idx = 0
        self.image_files = []
        self.click_y = None
        self.window_name = "Calibration Tool - Click on tire contact point"
        
    def parse_distance_from_filename(self, filename: str) -> Optional[float]:
        """
        Extract distance value from filename.
        
        Args:
            filename: Image filename (e.g., "4.5.jpg", "11.jpg")
            
        Returns:
            Distance in meters, or None if parsing fails
        """
        # Match pattern: number (with optional decimal) before .jpg
        match = re.match(r'^(\d+\.?\d*)\.jpg$', filename, re.IGNORECASE)
        if match:
            return float(match.group(1))
        return None
    
    def load_image_files(self) -> List[Tuple[str, float]]:
        """
        Load and sort all calibration images with their distances.
        
        Returns:
            List of (filename, distance) tuples, sorted by distance
        """
        if not self.calibration_folder.exists():
            raise FileNotFoundError(f"Calibration folder not found: {self.calibration_folder}")
        
        image_data = []
        for file_path in self.calibration_folder.glob("*.jpg"):
            distance = self.parse_distance_from_filename(file_path.name)
            if distance is not None:
                image_data.append((str(file_path), distance))
        
        # Sort by distance
        image_data.sort(key=lambda x: x[1])
        return image_data
    
    def mouse_callback(self, event, x, y, flags, param):
        """
        Mouse callback function for OpenCV window.
        Records Y coordinate when user clicks on the image.
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_y = y
            print(f"Clicked at Y = {y} pixels")
    
    def collect_data(self):
        """
        Step A: Interactive data collection using GUI.
        User clicks on tire contact point for each image.
        """
        print("=" * 60)
        print("CALIBRATION DATA COLLECTION")
        print("=" * 60)
        print("Instructions:")
        print("1. Click on the exact point where the rear tires touch the road")
        print("2. The image will automatically advance to the next one")
        print("3. Press 'q' to quit early, 'r' to redo current image")
        print("=" * 60)
        
        self.image_files = self.load_image_files()
        total_images = len(self.image_files)
        
        if total_images == 0:
            print("ERROR: No valid calibration images found!")
            return
        
        print(f"\nFound {total_images} calibration images\n")
        
        # Set up mouse callback
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        idx = 0
        while idx < total_images:
            file_path, distance = self.image_files[idx]
            
            # Load image
            img = cv2.imread(file_path)
            if img is None:
                print(f"Warning: Could not load {file_path}, skipping...")
                idx += 1
                continue
            
            # Create display image with progress info
            display_img = img.copy()
            progress_text = f"Image {idx + 1}/{total_images} | Distance: {distance}m"
            cv2.putText(display_img, progress_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display_img, "Click on tire contact point", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Reset click state
            self.click_y = None
            
            # Display image and wait for click
            cv2.imshow(self.window_name, display_img)
            
            while True:
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nCalibration interrupted by user.")
                    cv2.destroyAllWindows()
                    return
                
                if key == ord('r') and self.click_y is not None:
                    # Redo current image
                    self.click_y = None
                    cv2.imshow(self.window_name, display_img)
                    continue
                
                if self.click_y is not None:
                    # Record data point
                    self.data_points.append((distance, self.click_y))
                    print(f"Distance: {distance}m -> Captured Y: {self.click_y}px")
                    idx += 1
                    break
        
        cv2.destroyAllWindows()
        print(f"\nData collection complete! Collected {len(self.data_points)} data points.")
    
    def power_law_model(self, y: np.ndarray, a: float, b: float, y_horizon: float) -> np.ndarray:
        """
        Power law model: d = a * (y - y_horizon)^b
        
        Args:
            y: Y coordinates
            a: Scaling parameter
            b: Exponent parameter
            y_horizon: Horizon Y coordinate (vanishing point)
            
        Returns:
            Predicted distances
        """
        return a * np.power(y - y_horizon, b)
    
    def logarithmic_model(self, y: np.ndarray, a: float, b: float) -> np.ndarray:
        """
        Logarithmic model: d = a + b * ln(y)
        
        Args:
            y: Y coordinates
            a: Intercept parameter
            b: Slope parameter
            
        Returns:
            Predicted distances
        """
        return a + b * np.log(y)
    
    def calculate_r_squared(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate R-squared (coefficient of determination).
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            
        Returns:
            R-squared value
        """
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        return r_squared
    
    def fit_models(self):
        """
        Step B: Mathematical curve fitting using scipy.optimize.curve_fit.
        Fits both Power Law and Logarithmic models and calculates R².
        """
        if len(self.data_points) < 3:
            print("ERROR: Need at least 3 data points for curve fitting!")
            return None, None
        
        # Extract data
        distances = np.array([d for d, _ in self.data_points])
        y_coords = np.array([y for _, y in self.data_points])
        
        print("\n" + "=" * 60)
        print("CURVE FITTING")
        print("=" * 60)
        
        # Fit Power Law Model: d = a * (y - y_horizon)^b
        print("\nFitting Power Law Model: d = a * (y - y_horizon)^b")
        
        # Initial guess for parameters
        y_min = np.min(y_coords)
        y_max = np.max(y_coords)
        d_max = np.max(distances)
        d_min = np.min(distances)
        
        # Initial guess: y_horizon should be less than minimum y
        # Try a more reasonable approach: fit a simple model first to estimate
        initial_y_horizon = y_min - 100  # Reasonable offset
        # Better initial guess: use inverse relationship
        # If y increases, distance decreases, so b should be negative
        # Try: d = a * (y - y_h)^b where b < 0
        initial_b = -1.5  # Negative exponent makes sense
        # Estimate a from one data point
        mid_idx = len(y_coords) // 2
        y_mid = y_coords[mid_idx]
        d_mid = distances[mid_idx]
        initial_a = d_mid / ((y_mid - initial_y_horizon) ** initial_b)
        
        try:
            # Define bounds: y_horizon must be < min(y), a > 0, b can be negative
            bounds = ([1e-6, -10, initial_y_horizon - 500], [1e6, -0.01, y_min - 1])
            popt_power, pcov_power = curve_fit(
                self.power_law_model,
                y_coords,
                distances,
                p0=[initial_a, initial_b, initial_y_horizon],
                bounds=bounds,
                maxfev=20000
            )
            
            a_power, b_power, y_horizon = popt_power
            distances_pred_power = self.power_law_model(y_coords, a_power, b_power, y_horizon)
            r2_power = self.calculate_r_squared(distances, distances_pred_power)
            
            print(f"  Parameters:")
            print(f"    a = {a_power:.6e}")
            print(f"    b = {b_power:.6f}")
            print(f"    y_horizon = {y_horizon:.2f}")
            print(f"  R² = {r2_power:.6f}")
            
        except Exception as e:
            print(f"  ERROR fitting Power Law model: {e}")
            popt_power = None
            r2_power = 0.0
            y_horizon = None
        
        # Fit Logarithmic Model: d = a + b * ln(y)
        print("\nFitting Logarithmic Model: d = a + b * ln(y)")
        
        try:
            popt_log, pcov_log = curve_fit(
                self.logarithmic_model,
                y_coords,
                distances,
                p0=[d_min, 10],
                maxfev=10000
            )
            
            a_log, b_log = popt_log
            distances_pred_log = self.logarithmic_model(y_coords, a_log, b_log)
            r2_log = self.calculate_r_squared(distances, distances_pred_log)
            
            print(f"  Parameters:")
            print(f"    a = {a_log:.6f}")
            print(f"    b = {b_log:.6f}")
            print(f"  R² = {r2_log:.6f}")
            
        except Exception as e:
            print(f"  ERROR fitting Logarithmic model: {e}")
            popt_log = None
            r2_log = 0.0
        
        # Compare models
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        print(f"Power Law R²:     {r2_power:.6f}")
        print(f"Logarithmic R²:   {r2_log:.6f}")
        
        if r2_power > r2_log:
            print("\n[OK] Power Law model has better fit!")
            best_model = "power"
            best_params = popt_power
        else:
            print("\n[OK] Logarithmic model has better fit!")
            best_model = "log"
            best_params = popt_log
        
        return {
            'power': {
                'params': popt_power,
                'r2': r2_power,
                'y_horizon': y_horizon
            },
            'log': {
                'params': popt_log,
                'r2': r2_log
            },
            'best': best_model
        }
    
    def visualize_results(self, fit_results: dict):
        """
        Step C: Visualization using matplotlib.
        Plots raw data points and fitted curves.
        """
        if len(self.data_points) == 0:
            print("ERROR: No data to visualize!")
            return
        
        distances = np.array([d for d, _ in self.data_points])
        y_coords = np.array([y for _, y in self.data_points])
        
        # Create smooth curve for plotting
        y_smooth = np.linspace(np.min(y_coords), np.max(y_coords), 300)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot raw data points
        ax.scatter(y_coords, distances, color='blue', s=50, alpha=0.6, 
                  label='Calibration Data Points', zorder=3)
        
        # Plot fitted curves
        if fit_results['power']['params'] is not None:
            a, b, y_h = fit_results['power']['params']
            d_power = self.power_law_model(y_smooth, a, b, y_h)
            ax.plot(y_smooth, d_power, 'r-', linewidth=2, 
                   label=f"Power Law (R² = {fit_results['power']['r2']:.4f})", zorder=2)
        
        if fit_results['log']['params'] is not None:
            a, b = fit_results['log']['params']
            d_log = self.logarithmic_model(y_smooth, a, b)
            ax.plot(y_smooth, d_log, 'g--', linewidth=2, 
                   label=f"Logarithmic (R² = {fit_results['log']['r2']:.4f})", zorder=1)
        
        ax.set_xlabel('Y Coordinate (pixels)', fontsize=12)
        ax.set_ylabel('Distance (meters)', fontsize=12)
        ax.set_title('Calibration Curve: Distance vs Y-Coordinate', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('calibration_curve.png', dpi=300, bbox_inches='tight')
        print("\n[OK] Visualization saved as 'calibration_curve.png'")
        plt.show()
    
    def export_data(self):
        """
        Step C: Export collected data to CSV file.
        """
        if len(self.data_points) == 0:
            print("ERROR: No data to export!")
            return
        
        df = pd.DataFrame(self.data_points, columns=['Distance (m)', 'Y Coordinate (px)'])
        df = df.sort_values('Distance (m)')
        df.to_csv('calibration_data.csv', index=False)
        print("[OK] Calibration data exported to 'calibration_data.csv'")
    
    def print_golden_parameters(self, fit_results: dict):
        """
        Print the "Golden Parameters" clearly to console.
        """
        print("\n" + "=" * 60)
        print("GOLDEN PARAMETERS (Best Model)")
        print("=" * 60)
        
        best_model = fit_results['best']
        
        if best_model == 'power' and fit_results['power']['params'] is not None:
            a, b, y_h = fit_results['power']['params']
            print(f"\nModel: Power Law")
            print(f"Formula: d = a * (y - y_horizon)^b")
            print(f"\nParameters:")
            print(f"  a = {a:.6e}")
            print(f"  b = {b:.6f}")
            print(f"  y_horizon = {y_h:.2f}")
            print(f"\nR² = {fit_results['power']['r2']:.6f}")
            print(f"\nPython code to use this formula:")
            print(f"  import numpy as np")
            print(f"  def distance_from_y(y):")
            print(f"      a = {a:.6e}")
            print(f"      b = {b:.6f}")
            print(f"      y_horizon = {y_h:.2f}")
            print(f"      return a * np.power(y - y_horizon, b)")
        
        elif best_model == 'log' and fit_results['log']['params'] is not None:
            a, b = fit_results['log']['params']
            print(f"\nModel: Logarithmic")
            print(f"Formula: d = a + b * ln(y)")
            print(f"\nParameters:")
            print(f"  a = {a:.6f}")
            print(f"  b = {b:.6f}")
            print(f"\nR² = {fit_results['log']['r2']:.6f}")
            print(f"\nPython code to use this formula:")
            print(f"  import numpy as np")
            print(f"  def distance_from_y(y):")
            print(f"      a = {a:.6f}")
            print(f"      b = {b:.6f}")
            print(f"      return a + b * np.log(y)")
        
        print("=" * 60)
    
    def run(self):
        """
        Main execution method that runs all steps in sequence.
        """
        print("\n" + "=" * 60)
        print("VEHICLE DISTANCE ESTIMATION - CALIBRATION TOOL (Phase 1)")
        print("=" * 60)
        
        # Step A: Data Collection
        self.collect_data()
        
        if len(self.data_points) == 0:
            print("\nNo data collected. Exiting.")
            return
        
        # Step B: Curve Fitting
        fit_results = self.fit_models()
        
        if fit_results is None:
            print("\nCurve fitting failed. Exiting.")
            return
        
        # Step C: Visualization
        self.visualize_results(fit_results)
        
        # Step C: Export Data
        self.export_data()
        
        # Print Golden Parameters
        self.print_golden_parameters(fit_results)
        
        print("\n" + "=" * 60)
        print("CALIBRATION COMPLETE!")
        print("=" * 60)


def main():
    """Main entry point."""
    tool = CalibrationTool()
    tool.run()


if __name__ == "__main__":
    main()

