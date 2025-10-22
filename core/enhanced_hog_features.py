#!/usr/bin/env python3
"""
Enhanced HOG Features Extractor for Better Accuracy
- CLAHE for contrast enhancement
- Multi-scale feature extraction
- Advanced preprocessing
"""

import cv2
import numpy as np
from typing import Tuple
from sklearn.preprocessing import normalize


class EnhancedHOGExtractor:
    """
    ระบบสกัด HOG features แบบปรับปรุงเพื่อความแม่นยำสูง
    """

    def __init__(
        self,
        win_size: Tuple[int, int] = (128, 128),
        block_size: Tuple[int, int] = (16, 16),
        block_stride: Tuple[int, int] = (8, 8),
        cell_size: Tuple[int, int] = (8, 8),
        nbins: int = 9,
        use_multi_scale: bool = True
    ):
        """
        Initialize Enhanced HOG descriptor

        Args:
            win_size: ขนาดหน้าต่างสำหรับ HOG
            block_size: ขนาดของ block
            block_stride: ระยะการเลื่อน block
            cell_size: ขนาดของ cell
            nbins: จำนวน bins
            use_multi_scale: ใช้ multi-scale features หรือไม่
        """
        self.win_size = win_size
        self.block_size = block_size
        self.block_stride = block_stride
        self.cell_size = cell_size
        self.nbins = nbins
        self.use_multi_scale = use_multi_scale

        # Create HOG descriptor
        self.hog = cv2.HOGDescriptor(
            _winSize=win_size,
            _blockSize=block_size,
            _blockStride=block_stride,
            _cellSize=cell_size,
            _nbins=nbins
        )
        
        # CLAHE
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def enhance_image(self, image: np.ndarray) -> np.ndarray:
        """
        ✨ ปรับปรุงภาพก่อนสกัด features (สำคัญมาก!)

        Args:
            image: Input grayscale image

        Returns:
            Enhanced image
        """
        # 1. CLAHE - เพิ่ม contrast
        enhanced = self.clahe.apply(image)
        
        # 2. Denoise - ลด noise
        denoised = cv2.fastNlMeansDenoising(enhanced, None, h=10, 
                                           templateWindowSize=7, 
                                           searchWindowSize=21)
        
        # 3. Sharpening - ทำให้ขอบชัดขึ้น
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        # 4. Normalize
        normalized = cv2.normalize(sharpened, None, 0, 255, cv2.NORM_MINMAX)
        
        return normalized

    def preprocess_roi(self, roi: np.ndarray) -> np.ndarray:
        """
        Preprocess ROI แบบปรับปรุง

        Args:
            roi: Region of Interest

        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        # Resize
        resized = cv2.resize(gray, self.win_size)

        # ✨ Apply enhanced preprocessing
        enhanced = self.enhance_image(resized)

        return enhanced

    def extract_hog_features(self, roi: np.ndarray) -> np.ndarray:
        """
        สกัด HOG features แบบปรับปรุง

        Args:
            roi: Region of Interest

        Returns:
            HOG feature vector
        """
        # Preprocess
        preprocessed = self.preprocess_roi(roi)

        # Extract HOG
        hog_features = self.hog.compute(preprocessed)

        # Flatten
        features = hog_features.flatten()

        # Normalize
        features = normalize(features.reshape(1, -1), norm='l2')[0]

        return features

    def extract_multi_scale_features(self, roi: np.ndarray) -> np.ndarray:
        """
        ✨ สกัด HOG features หลายขนาด (Multi-Scale)
        เพิ่มความแม่นยำโดยดูภาพจากหลายมุมมอง

        Args:
            roi: Region of Interest

        Returns:
            Combined multi-scale feature vector
        """
        # Convert to grayscale
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()

        features_list = []

        # ขนาดต่างๆ สำหรับ multi-scale
        scales = [
            (96, 96),    # Smaller - จับรายละเอียดเล็ก
            (128, 128),  # Original - ขนาดมาตรฐาน
            (160, 160),  # Larger - จับโครงสร้างใหญ่
        ]

        for size in scales:
            # Resize to scale
            resized = cv2.resize(gray, size)
            
            # Enhance
            enhanced = self.enhance_image(resized)
            
            # Resize back to standard size for HOG
            standard = cv2.resize(enhanced, self.win_size)
            
            # Extract HOG
            hog_features = self.hog.compute(standard)
            features_list.append(hog_features.flatten())

        # Concatenate all scales
        combined = np.concatenate(features_list)

        # Normalize
        combined = normalize(combined.reshape(1, -1), norm='l2')[0]

        return combined

    def extract_ear_patterns(self, ear_roi: np.ndarray) -> dict:
        """
        สกัดลักษณะเด่นของหูช้างแบบครบถ้วน

        Args:
            ear_roi: Ear region of interest

        Returns:
            Dictionary of features
        """
        # Convert to grayscale
        if len(ear_roi.shape) == 3:
            gray = cv2.cvtColor(ear_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = ear_roi.copy()

        # Preprocess
        preprocessed = self.preprocess_roi(ear_roi)

        # Extract HOG features
        if self.use_multi_scale:
            hog_features = self.extract_multi_scale_features(ear_roi)
        else:
            hog_features = self.extract_hog_features(ear_roi)

        # Extract edges
        edges = cv2.Canny(preprocessed, 100, 200)
        edge_density = np.sum(edges > 0) / edges.size

        # Extract corners
        corners = cv2.goodFeaturesToTrack(
            preprocessed,
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=10
        )
        n_corners = len(corners) if corners is not None else 0

        # Calculate texture features
        texture = cv2.Laplacian(preprocessed, cv2.CV_64F).var()

        return {
            'hog_features': hog_features,
            'edge_density': edge_density,
            'n_corners': n_corners,
            'texture_variance': texture,
            'feature_dim': len(hog_features)
        }

    def compare_features(
        self,
        features1: np.ndarray,
        features2: np.ndarray,
        method: str = 'cosine'
    ) -> float:
        """
        เปรียบเทียบ features ระหว่าง 2 รูป

        Args:
            features1: First feature vector
            features2: Second feature vector
            method: 'cosine' or 'euclidean'

        Returns:
            Similarity score (0-1)
        """
        if method == 'cosine':
            # Cosine similarity
            similarity = np.dot(features1, features2) / (
                np.linalg.norm(features1) * np.linalg.norm(features2) + 1e-10
            )
            return float(max(0, min(1, similarity)))

        elif method == 'euclidean':
            # Euclidean distance -> similarity
            distance = np.linalg.norm(features1 - features2)
            max_distance = np.sqrt(len(features1))
            similarity = 1.0 - min(distance / max_distance, 1.0)
            return float(max(0, min(1, similarity)))

        else:
            raise ValueError(f"Unknown method: {method}")
    
    def save_features(self, features: dict, filepath: str):
        """
        บันทึก features ลงไฟล์
        
        Args:
            features: Features dictionary from extract_ear_patterns()
            filepath: Path to save features
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(features['hog_features'], f)
    
    def load_features(self, filepath: str) -> np.ndarray:
        """
        โหลด features จากไฟล์
        
        Args:
            filepath: Path to features file
            
        Returns:
            Feature vector
        """
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)


# ✅ Backward compatibility - ใช้ Enhanced version เป็น default
ElephantHOGExtractor = EnhancedHOGExtractor


if __name__ == "__main__":
    import os
    
    print("=" * 70)
    print("Enhanced HOG Features Extractor")
    print("=" * 70)
    
    # Test
    extractor = EnhancedHOGExtractor(use_multi_scale=True)
    
    # Load test image
    test_image = "data/elephant_database/ELE_0001_ear_1.jpg"
    if os.path.exists(test_image):
        image = cv2.imread(test_image)
        
        print(f"\n📸 Testing with: {test_image}")
        
        # Extract features
        result = extractor.extract_ear_patterns(image)
        
        print(f"\n✅ Feature extraction complete!")
        print(f"   - Feature dimension: {result['feature_dim']}")
        print(f"   - Edge density: {result['edge_density']:.4f}")
        print(f"   - Corners detected: {result['n_corners']}")
        print(f"   - Texture variance: {result['texture_variance']:.2f}")
        
        if extractor.use_multi_scale:
            print(f"\n✨ Multi-scale features enabled!")
            print(f"   - 3x more features for better accuracy")
    
    print("\n" + "=" * 70)
