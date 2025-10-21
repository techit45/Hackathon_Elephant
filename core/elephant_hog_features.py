import cv2
import numpy as np
from typing import Dict, List, Tuple
from sklearn.preprocessing import normalize
import pickle


class ElephantHOGExtractor:
    """
    ระบบสกัด HOG features สำหรับการระบุลักษณะเด่นของช้าง
    โดยเฉพาะลักษณะหูที่ใช้ในการระบุตัวช้างแต่ละตัว
    """

    def __init__(
        self,
        win_size: Tuple[int, int] = (128, 128),
        block_size: Tuple[int, int] = (16, 16),
        block_stride: Tuple[int, int] = (8, 8),
        cell_size: Tuple[int, int] = (8, 8),
        nbins: int = 9
    ):
        """
        Initialize HOG descriptor

        Args:
            win_size: ขนาดหน้าต่างสำหรับ HOG (width, height)
            block_size: ขนาดของ block
            block_stride: ระยะการเลื่อน block
            cell_size: ขนาดของ cell
            nbins: จำนวน bins สำหรับ histogram
        """
        self.win_size = win_size
        self.block_size = block_size
        self.block_stride = block_stride
        self.cell_size = cell_size
        self.nbins = nbins

        # Create HOG descriptor
        self.hog = cv2.HOGDescriptor(
            _winSize=win_size,
            _blockSize=block_size,
            _blockStride=block_stride,
            _cellSize=cell_size,
            _nbins=nbins
        )

    def preprocess_roi(self, roi: np.ndarray) -> np.ndarray:
        """
        Preprocess ROI สำหรับการสกัด HOG features

        Args:
            roi: Region of Interest (BGR image)

        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        # Resize to window size
        resized = cv2.resize(gray, self.win_size)

        # Apply histogram equalization for better contrast
        equalized = cv2.equalizeHist(resized)

        # Optional: Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(equalized, (3, 3), 0)

        return blurred

    def extract_hog_features(self, roi: np.ndarray) -> np.ndarray:
        """
        สกัด HOG features จาก ROI

        Args:
            roi: Region of Interest (BGR or grayscale image)

        Returns:
            HOG feature vector
        """
        # Preprocess
        preprocessed = self.preprocess_roi(roi)

        # Extract HOG features
        hog_features = self.hog.compute(preprocessed)

        # Flatten to 1D array
        features = hog_features.flatten()

        # Normalize
        features = normalize(features.reshape(1, -1), norm='l2')[0]

        return features

    def extract_ear_patterns(self, ear_roi: np.ndarray) -> Dict:
        """
        สกัดลักษณะเด่นของหูช้าง (ear patterns)
        รวมทั้ง HOG features และลักษณะทางสถิติ

        Args:
            ear_roi: Ear region of interest

        Returns:
            Dictionary containing ear features
        """
        # Extract HOG features
        hog_features = self.extract_hog_features(ear_roi)

        # Convert to grayscale for additional analysis
        if len(ear_roi.shape) == 3:
            gray = cv2.cvtColor(ear_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = ear_roi.copy()

        # Detect edges (for notches, tears, holes)
        edges = cv2.Canny(gray, 50, 150)

        # Calculate edge statistics
        edge_density = np.sum(edges > 0) / edges.size
        edge_distribution = self._calculate_edge_distribution(edges)

        # Detect corners (for ear shape)
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
        n_corners = len(corners) if corners is not None else 0

        # Calculate moments for shape analysis
        moments = cv2.moments(gray)
        hu_moments = cv2.HuMoments(moments).flatten()

        # Texture analysis using LBP-like features
        texture_features = self._extract_texture_features(gray)

        return {
            'hog_features': hog_features,
            'edge_density': edge_density,
            'edge_distribution': edge_distribution,
            'n_corners': n_corners,
            'hu_moments': hu_moments,
            'texture_features': texture_features,
            'feature_vector': self._combine_features(
                hog_features, edge_density, edge_distribution,
                n_corners, hu_moments, texture_features
            )
        }

    def _calculate_edge_distribution(self, edges: np.ndarray) -> np.ndarray:
        """
        คำนวณการกระจายตัวของ edges ใน 4 quadrants
        เพื่อวิเคราะห์ว่ารอยบากอยู่ตรงไหนของหู

        Args:
            edges: Edge image

        Returns:
            Edge distribution in 4 quadrants
        """
        h, w = edges.shape
        mid_h, mid_w = h // 2, w // 2

        quadrants = [
            edges[0:mid_h, 0:mid_w],          # Top-left
            edges[0:mid_h, mid_w:w],          # Top-right
            edges[mid_h:h, 0:mid_w],          # Bottom-left
            edges[mid_h:h, mid_w:w]           # Bottom-right
        ]

        distribution = np.array([
            np.sum(q > 0) / q.size for q in quadrants
        ])

        return distribution

    def _extract_texture_features(self, gray: np.ndarray) -> np.ndarray:
        """
        สกัด texture features แบบง่าย (simplified LBP)

        Args:
            gray: Grayscale image

        Returns:
            Texture feature vector
        """
        # Resize to standard size for texture analysis
        resized = cv2.resize(gray, (64, 64))

        # Calculate gradient statistics
        grad_x = cv2.Sobel(resized, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(resized, cv2.CV_64F, 0, 1, ksize=3)

        # Texture features: mean and std of gradients
        features = np.array([
            np.mean(grad_x),
            np.std(grad_x),
            np.mean(grad_y),
            np.std(grad_y),
            np.mean(np.abs(grad_x)),
            np.mean(np.abs(grad_y))
        ])

        return features

    def _combine_features(
        self,
        hog_features: np.ndarray,
        edge_density: float,
        edge_distribution: np.ndarray,
        n_corners: int,
        hu_moments: np.ndarray,
        texture_features: np.ndarray
    ) -> np.ndarray:
        """
        รวม features ทั้งหมดเป็น feature vector เดียว

        Returns:
            Combined feature vector
        """
        # Combine all features
        combined = np.concatenate([
            hog_features,
            [edge_density],
            edge_distribution,
            [n_corners / 100.0],  # Normalize
            hu_moments,
            texture_features
        ])

        # Normalize
        combined = normalize(combined.reshape(1, -1), norm='l2')[0]

        return combined

    def visualize_hog(self, roi: np.ndarray) -> np.ndarray:
        """
        แสดงภาพ HOG features สำหรับการ debug

        Args:
            roi: Region of Interest

        Returns:
            HOG visualization image
        """
        preprocessed = self.preprocess_roi(roi)

        # Calculate gradients
        gx = cv2.Sobel(preprocessed, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(preprocessed, cv2.CV_32F, 0, 1, ksize=1)

        # Calculate magnitude and angle
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)

        # Create visualization
        h, w = preprocessed.shape
        cell_h, cell_w = self.cell_size

        # Create empty visualization image
        vis = np.zeros((h, w, 3), dtype=np.uint8)
        vis[:, :] = preprocessed[:, :, np.newaxis]

        # Draw arrows for gradients
        for i in range(0, h - cell_h, cell_h):
            for j in range(0, w - cell_w, cell_w):
                cell_mag = mag[i:i+cell_h, j:j+cell_w]
                cell_ang = ang[i:i+cell_h, j:j+cell_w]

                # Calculate average gradient
                avg_mag = np.mean(cell_mag)
                avg_ang = np.mean(cell_ang)

                # Draw arrow
                if avg_mag > 5:  # Threshold
                    center_x = j + cell_w // 2
                    center_y = i + cell_h // 2
                    angle_rad = np.deg2rad(avg_ang)
                    length = min(avg_mag / 2, cell_w // 2)

                    end_x = int(center_x + length * np.cos(angle_rad))
                    end_y = int(center_y + length * np.sin(angle_rad))

                    cv2.arrowedLine(vis, (center_x, center_y), (end_x, end_y),
                                   (0, 255, 0), 1, tipLength=0.3)

        return vis

    def save_features(self, features: Dict, filepath: str):
        """
        บันทึก features ลงไฟล์

        Args:
            features: Feature dictionary
            filepath: Path to save file
        """
        with open(filepath, 'wb') as f:
            pickle.dump(features, f)

    def load_features(self, filepath: str) -> Dict:
        """
        โหลด features จากไฟล์

        Args:
            filepath: Path to feature file

        Returns:
            Feature dictionary
        """
        with open(filepath, 'rb') as f:
            features = pickle.load(f)
        return features


if __name__ == "__main__":
    # Example usage
    print("HOG Feature Extractor for Elephant Identification")

    # Create extractor
    extractor = ElephantHOGExtractor()

    # Load ear ROI (example)
    ear_roi = cv2.imread("roi_ear_1.jpg")

    if ear_roi is not None:
        print("Extracting ear features...")

        # Extract features
        ear_features = extractor.extract_ear_patterns(ear_roi)

        print(f"HOG feature vector size: {len(ear_features['hog_features'])}")
        print(f"Combined feature vector size: {len(ear_features['feature_vector'])}")
        print(f"Edge density: {ear_features['edge_density']:.4f}")
        print(f"Number of corners: {ear_features['n_corners']}")

        # Visualize HOG
        hog_vis = extractor.visualize_hog(ear_roi)
        cv2.imwrite('hog_visualization.jpg', hog_vis)
        print("HOG visualization saved to hog_visualization.jpg")

        # Save features
        extractor.save_features(ear_features, 'ear_features.pkl')
        print("Features saved to ear_features.pkl")

    else:
        print("Please run elephant_detector.py first to extract ear ROIs")
