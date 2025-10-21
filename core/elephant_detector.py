import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional

class ElephantDetector:
    """
    ระบบตรวจจับและแยกส่วนต่างๆ ของช้าง (ตัวช้าง, หู, งา)
    """

    def __init__(self, image_path: str):
        """
        Initialize Elephant Detector

        Args:
            image_path: Path to elephant image
        """
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Cannot load image from {image_path}")

        self.original = self.image.copy()
        self.height, self.width = self.image.shape[:2]

    def detect_elephant_body(self) -> Optional[Tuple[int, int, int, int]]:
        """
        ตรวจจับตัวช้างโดยใช้ color segmentation และ contour detection

        Returns:
            (x, y, w, h) bounding box ของตัวช้าง หรือ None
        """
        # Convert to different color spaces
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        # สำหรับช้าง (สีเทาเข้ม - ดำ)
        # ช้างมักมีสีเทาเข้ม ดังนั้นเราจะใช้ threshold หลายๆ แบบ

        # Method 1: HSV thresholding for dark gray/black elephants
        lower_gray = np.array([0, 0, 0])
        upper_gray = np.array([180, 255, 120])
        mask_hsv = cv2.inRange(hsv, lower_gray, upper_gray)

        # Method 2: Grayscale thresholding
        _, mask_gray = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

        # Combine masks
        mask = cv2.bitwise_or(mask_hsv, mask_gray)

        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Find the largest contour (likely the elephant)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)

        # Filter by area (elephant should be significant portion of image)
        min_area = (self.width * self.height) * 0.1  # At least 10% of image

        if area < min_area:
            return None

        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)

        return (x, y, w, h)

    def detect_ears(self, elephant_bbox: Optional[Tuple[int, int, int, int]] = None) -> List[Dict]:
        """
        ตรวจจับหูช้างโดยใช้ edge detection และ shape analysis

        Args:
            elephant_bbox: Bounding box ของช้าง (optional) เพื่อจำกัดพื้นที่ค้นหา

        Returns:
            List of ear regions with their properties
        """
        # ถ้ามี bbox ของช้างให้ crop เฉพาะส่วนนั้น
        if elephant_bbox:
            x, y, w, h = elephant_bbox
            roi = self.image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            roi = self.image.copy()
            offset_x, offset_y = 0, 0

        # Convert to grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150)

        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        ear_candidates = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by area
            min_ear_area = (roi.shape[0] * roi.shape[1]) * 0.02  # At least 2% of ROI
            if area < min_ear_area:
                continue

            # Get bounding rect
            x, y, w, h = cv2.boundingRect(contour)

            # Ear characteristics:
            # - ค่อนข้างกว้าง (aspect ratio)
            # - อยู่ส่วนบนของตัวช้าง
            aspect_ratio = w / float(h) if h > 0 else 0

            # หูช้างมักจะกว้างกว่าสูง
            if 0.5 < aspect_ratio < 3.0:
                # Calculate circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                else:
                    circularity = 0

                ear_candidates.append({
                    'bbox': (x + offset_x, y + offset_y, w, h),
                    'contour': contour,
                    'area': area,
                    'aspect_ratio': aspect_ratio,
                    'circularity': circularity,
                    'y_position': y  # For sorting (ears are usually at top)
                })

        # Sort by area (largest first)
        ear_candidates.sort(key=lambda e: e['area'], reverse=True)

        # Usually we want top 2 ears (left and right)
        return ear_candidates[:2] if len(ear_candidates) >= 2 else ear_candidates

    def detect_tusks(self, elephant_bbox: Optional[Tuple[int, int, int, int]] = None) -> List[Dict]:
        """
        ตรวจจับงาช้างโดยใช้ color detection (งามักเป็นสีขาว/ครีม)

        Args:
            elephant_bbox: Bounding box ของช้าง (optional)

        Returns:
            List of tusk regions
        """
        # ถ้ามี bbox ของช้างให้ crop เฉพาะส่วนนั้น
        if elephant_bbox:
            x, y, w, h = elephant_bbox
            roi = self.image[y:y+h, x:x+w]
            offset_x, offset_y = x, y
        else:
            roi = self.image.copy()
            offset_x, offset_y = 0, 0

        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Detect white/cream colored tusks
        # งาช้างมักเป็นสีขาว ครีม หรือน้ำตาลอ่อน
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 50, 255])

        mask = cv2.inRange(hsv, lower_white, upper_white)

        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        tusk_candidates = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by area
            min_tusk_area = (roi.shape[0] * roi.shape[1]) * 0.005  # At least 0.5% of ROI
            if area < min_tusk_area:
                continue

            # Get bounding rect
            x, y, w, h = cv2.boundingRect(contour)

            # Tusk characteristics:
            # - ค่อนข้างยาว (high aspect ratio)
            # - อยู่ส่วนล่าง-กลางของตัวช้าง
            aspect_ratio = h / float(w) if w > 0 else 0

            # งาช้างมักจะยาวกว่ากว้าง หรือเป็นรูปทรงโค้ง
            if aspect_ratio > 1.5 or (aspect_ratio > 0.5 and area > min_tusk_area * 2):
                # Fit ellipse if possible
                if len(contour) >= 5:
                    ellipse = cv2.fitEllipse(contour)
                    angle = ellipse[2]
                else:
                    angle = 0

                tusk_candidates.append({
                    'bbox': (x + offset_x, y + offset_y, w, h),
                    'contour': contour,
                    'area': area,
                    'aspect_ratio': aspect_ratio,
                    'angle': angle
                })

        # Sort by area
        tusk_candidates.sort(key=lambda t: t['area'], reverse=True)

        # Usually we want top 2 tusks
        return tusk_candidates[:2] if len(tusk_candidates) >= 2 else tusk_candidates

    def detect_all_features(self) -> Dict:
        """
        ตรวจจับทุกส่วนของช้าง (ตัว, หู, งา)

        Returns:
            Dictionary containing all detected features
        """
        # Detect elephant body first
        elephant_bbox = self.detect_elephant_body()

        # Detect ears within elephant region
        ears = self.detect_ears(elephant_bbox)

        # Detect tusks within elephant region
        tusks = self.detect_tusks(elephant_bbox)

        return {
            'elephant_body': elephant_bbox,
            'ears': ears,
            'tusks': tusks
        }

    def visualize_detections(self, features: Dict) -> np.ndarray:
        """
        แสดงผลการตรวจจับทุกส่วน

        Args:
            features: Dictionary from detect_all_features()

        Returns:
            Annotated image
        """
        result = self.original.copy()

        # Draw elephant body
        if features['elephant_body']:
            x, y, w, h = features['elephant_body']
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(result, 'Elephant', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Draw ears
        for i, ear in enumerate(features['ears']):
            x, y, w, h = ear['bbox']
            cv2.rectangle(result, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(result, f'Ear {i+1}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Draw tusks
        for i, tusk in enumerate(features['tusks']):
            x, y, w, h = tusk['bbox']
            cv2.rectangle(result, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(result, f'Tusk {i+1}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return result

    def extract_rois(self, features: Dict) -> Dict[str, List[np.ndarray]]:
        """
        แยก ROI ของแต่ละส่วนออกมา

        Args:
            features: Dictionary from detect_all_features()

        Returns:
            Dictionary containing ROI images
        """
        rois = {
            'elephant': None,
            'ears': [],
            'tusks': []
        }

        # Extract elephant ROI
        if features['elephant_body']:
            x, y, w, h = features['elephant_body']
            rois['elephant'] = self.original[y:y+h, x:x+w]

        # Extract ear ROIs
        for ear in features['ears']:
            x, y, w, h = ear['bbox']
            rois['ears'].append(self.original[y:y+h, x:x+w])

        # Extract tusk ROIs
        for tusk in features['tusks']:
            x, y, w, h = tusk['bbox']
            rois['tusks'].append(self.original[y:y+h, x:x+w])

        return rois


if __name__ == "__main__":
    # Example usage
    image_path = "elephant.jpg"  # เปลี่ยนเป็นไฟล์รูปช้างของคุณ

    try:
        detector = ElephantDetector(image_path)

        print("Detecting elephant features...")
        features = detector.detect_all_features()

        print(f"Elephant body: {features['elephant_body']}")
        print(f"Ears detected: {len(features['ears'])}")
        print(f"Tusks detected: {len(features['tusks'])}")

        # Visualize
        result = detector.visualize_detections(features)
        cv2.imwrite('elephant_detection_result.jpg', result)

        # Extract ROIs
        rois = detector.extract_rois(features)

        # Save ROIs
        if rois['elephant'] is not None:
            cv2.imwrite('roi_elephant_body.jpg', rois['elephant'])

        for i, ear_roi in enumerate(rois['ears']):
            cv2.imwrite(f'roi_ear_{i+1}.jpg', ear_roi)

        for i, tusk_roi in enumerate(rois['tusks']):
            cv2.imwrite(f'roi_tusk_{i+1}.jpg', tusk_roi)

        print("Detection completed! Results saved.")

    except Exception as e:
        print(f"Error: {e}")
