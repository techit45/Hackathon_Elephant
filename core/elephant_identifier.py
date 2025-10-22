import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import os
from datetime import datetime
# ✨ ใช้ Enhanced HOG Features เท่านั้น
from core.enhanced_hog_features import EnhancedHOGExtractor as ElephantHOGExtractor


class ElephantIdentifier:
    """
    ระบบระบุตัวช้างแต่ละตัวโดยใช้ HOG features และการเปรียบเทียบลักษณะเด่น
    เก็บข้อมูลช้างแต่ละตัวพร้อมชื่อและลักษณะเฉพาะ
    """

    def __init__(self, database_path: str = "elephant_database", use_enhanced: bool = True):
        """
        Initialize Elephant Identifier

        Args:
            database_path: Path to elephant database directory
            use_enhanced: ใช้ Enhanced HOG features (เสมอ - ตัวเลือกนี้เก็บไว้เพื่อ backward compatibility)
        """
        self.database_path = database_path
        
        # ✨ ใช้ Enhanced HOG features เสมอ
        self.feature_extractor = ElephantHOGExtractor(use_multi_scale=True)
        print("✨ Using Enhanced HOG Features (Multi-Scale + CLAHE)")

        # Create database directory if not exists
        os.makedirs(database_path, exist_ok=True)

        # Load existing database
        self.database = self._load_database()

    def _load_database(self) -> Dict:
        """
        โหลดฐานข้อมูลช้างที่มีอยู่

        Returns:
            Database dictionary
        """
        db_file = os.path.join(self.database_path, "elephants.json")

        if os.path.exists(db_file):
            with open(db_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {
                "elephants": [],
                "last_updated": None
            }

    def _save_database(self):
        """บันทึกฐานข้อมูล"""
        db_file = os.path.join(self.database_path, "elephants.json")
        self.database["last_updated"] = datetime.now().isoformat()

        with open(db_file, 'w', encoding='utf-8') as f:
            json.dump(self.database, f, ensure_ascii=False, indent=2)

    def register_elephant(
        self,
        name: str,
        ear_rois: List[np.ndarray],
        metadata: Optional[Dict] = None
    ) -> str:
        """
        ลงทะเบียนช้างตัวใหม่เข้าระบบ

        Args:
            name: ชื่อช้าง
            ear_rois: List of ear ROIs (ควรมี 2 หู: ซ้ายและขวา)
            metadata: ข้อมูลเพิ่มเติม (เพศ, อายุ, ลักษณะพิเศษ, etc.)

        Returns:
            Elephant ID
        """
        # Generate unique ID
        elephant_id = f"ELE_{len(self.database['elephants']):04d}"

        # Extract features from each ear
        ear_features = []
        for i, ear_roi in enumerate(ear_rois):
            features = self.feature_extractor.extract_ear_patterns(ear_roi)

            # Save ear ROI image
            ear_img_path = os.path.join(
                self.database_path,
                f"{elephant_id}_ear_{i+1}.jpg"
            )
            cv2.imwrite(ear_img_path, ear_roi)

            # Save features
            features_path = os.path.join(
                self.database_path,
                f"{elephant_id}_ear_{i+1}_features.pkl"
            )
            self.feature_extractor.save_features(features, features_path)

            ear_features.append({
                'ear_number': i + 1,
                'image_path': ear_img_path,
                'features_path': features_path,
                'edge_density': float(features['edge_density']),
                'n_corners': int(features['n_corners'])
            })

        # Create elephant record
        elephant_record = {
            'id': elephant_id,
            'name': name,
            'registered_date': datetime.now().isoformat(),
            'ear_features': ear_features,
            'metadata': metadata or {}
        }

        # Add to database
        self.database['elephants'].append(elephant_record)
        self._save_database()

        print(f"✓ ลงทะเบียนช้าง '{name}' สำเร็จ (ID: {elephant_id})")

        return elephant_id

    def identify_elephant(
        self,
        ear_rois: List[np.ndarray],
        threshold: float = 0.85,
        return_top_match_only: bool = False
    ) -> Dict:
        """
        ระบุตัวช้างจาก ear ROIs โดยเปรียบเทียบกับฐานข้อมูล
        (ปรับปรุงเพื่อรองรับการแข่งขัน - M4: Unknown Elephant Detection)

        Args:
            ear_rois: List of ear ROIs to identify
            threshold: ความคล้ายคลึงขั้นต่ำ (0-1)
            return_top_match_only: คืนเฉพาะผลลัพธ์อันดับ 1

        Returns:
            Dict containing:
                - success: bool
                - is_unknown: bool (True ถ้าเป็นช้างที่ไม่รู้จัก)
                - elephant_name: str
                - elephant_id: str or None
                - confidence: float (0-100)
                - all_matches: List[Dict] (ถ้า return_top_match_only=False)
        """
        if not self.database['elephants']:
            return {
                'success': False,
                'is_unknown': True,
                'elephant_name': 'Unknown (Empty Database)',
                'elephant_id': None,
                'confidence': 0.0,
                'all_matches': [],
                'message': 'ฐานข้อมูลยังไม่มีช้างที่ลงทะเบียน'
            }

        # Extract features from input ears
        input_features = []
        for ear_roi in ear_rois:
            features = self.feature_extractor.extract_ear_patterns(ear_roi)
            # รองรับทั้ง Enhanced HOG ('hog_features') และ Standard HOG ('feature_vector')
            if 'hog_features' in features:
                input_features.append(features['hog_features'])
            elif 'feature_vector' in features:
                input_features.append(features['feature_vector'])
            else:
                raise ValueError("No valid features found in extracted data")

        # Compare with all elephants in database
        matches = []

        for elephant in self.database['elephants']:
            # Calculate similarity with this elephant
            similarities = []

            for ear_feature_info in elephant['ear_features']:
                # Load stored features
                # แก้ path ให้เป็น absolute path
                features_path = ear_feature_info['features_path']
                if not os.path.isabs(features_path):
                    features_path = os.path.join(self.database_path, os.path.basename(features_path))

                stored_features = self.feature_extractor.load_features(features_path)

                # Compare with each input ear
                # รองรับทั้ง Enhanced HOG และ Standard HOG
                if 'hog_features' in stored_features:
                    stored_feature_vector = stored_features['hog_features']
                elif 'feature_vector' in stored_features:
                    stored_feature_vector = stored_features['feature_vector']
                else:
                    # ถ้าเป็น array โดยตรง (จาก pickle)
                    stored_feature_vector = stored_features
                
                for input_feature in input_features:
                    similarity = self._calculate_similarity(
                        input_feature,
                        stored_feature_vector
                    )
                    similarities.append(similarity)

            # Use maximum similarity across all ear combinations
            max_similarity = max(similarities) if similarities else 0

            matches.append({
                'id': elephant['id'],
                'name': elephant['name'],
                'similarity': float(max_similarity),
                'metadata': elephant.get('metadata', {}),
                'registered_date': elephant['registered_date']
            })

        # Sort by similarity (highest first)
        matches.sort(key=lambda x: x['similarity'], reverse=True)

        # ตรวจสอบว่าเป็น Unknown Elephant หรือไม่ (M4)
        if not matches or matches[0]['similarity'] < threshold:
            return {
                'success': True,
                'is_unknown': True,
                'elephant_name': 'Unknown Elephant',
                'elephant_id': None,
                'confidence': matches[0]['similarity'] * 100 if matches else 0.0,
                'all_matches': matches if not return_top_match_only else [],
                'message': f'ช้างนี้ไม่มีในฐานข้อมูล (ความมั่นใจสูงสุด: {matches[0]["similarity"]*100:.1f}%)' if matches else 'ไม่พบข้อมูลที่ตรงกัน'
            }

        # พบช้างที่ตรงกัน
        best_match = matches[0]
        return {
            'success': True,
            'is_unknown': False,
            'elephant_name': best_match['name'],
            'elephant_id': best_match['id'],
            'confidence': best_match['similarity'] * 100,
            'all_matches': matches if not return_top_match_only else [best_match],
            'metadata': best_match.get('metadata', {}),
            'message': f'พบช้าง: {best_match["name"]} (ความมั่นใจ: {best_match["similarity"]*100:.1f}%)'
        }

    def _calculate_similarity(
        self,
        features1: np.ndarray,
        features2: np.ndarray
    ) -> float:
        """
        คำนวณความคล้ายคลึงระหว่าง feature vectors

        Args:
            features1: First feature vector
            features2: Second feature vector

        Returns:
            Similarity score (0-1)
        """
        # Cosine similarity
        dot_product = np.dot(features1, features2)
        norm1 = np.linalg.norm(features1)
        norm2 = np.linalg.norm(features2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        cosine_sim = dot_product / (norm1 * norm2)

        # Normalize to [0, 1]
        similarity = (cosine_sim + 1) / 2

        return float(similarity)

    def get_elephant_info(self, elephant_id: str) -> Optional[Dict]:
        """
        ดึงข้อมูลช้างจาก ID

        Args:
            elephant_id: Elephant ID

        Returns:
            Elephant information or None
        """
        for elephant in self.database['elephants']:
            if elephant['id'] == elephant_id:
                return elephant
        return None

    def update_elephant_metadata(
        self,
        elephant_id: str,
        metadata: Dict
    ) -> bool:
        """
        อัพเดทข้อมูลเพิ่มเติมของช้าง

        Args:
            elephant_id: Elephant ID
            metadata: New metadata

        Returns:
            Success status
        """
        for elephant in self.database['elephants']:
            if elephant['id'] == elephant_id:
                elephant['metadata'].update(metadata)
                self._save_database()
                return True
        return False

    def list_elephants(self) -> List[Dict]:
        """
        แสดงรายการช้างทั้งหมดในฐานข้อมูล

        Returns:
            List of elephants
        """
        return [
            {
                'id': e['id'],
                'name': e['name'],
                'registered_date': e['registered_date'],
                'n_ear_features': len(e['ear_features']),
                'metadata': e.get('metadata', {})
            }
            for e in self.database['elephants']
        ]

    def compare_elephants(
        self,
        elephant_id1: str,
        elephant_id2: str
    ) -> Dict:
        """
        เปรียบเทียบช้าง 2 ตัว

        Args:
            elephant_id1: First elephant ID
            elephant_id2: Second elephant ID

        Returns:
            Comparison results
        """
        e1 = self.get_elephant_info(elephant_id1)
        e2 = self.get_elephant_info(elephant_id2)

        if not e1 or not e2:
            return {'error': 'Elephant not found'}

        # Load features
        features1_list = []
        for ear_info in e1['ear_features']:
            features = self.feature_extractor.load_features(ear_info['features_path'])
            # รองรับทั้ง Enhanced HOG และ Standard HOG
            if 'hog_features' in features:
                features1_list.append(features['hog_features'])
            elif 'feature_vector' in features:
                features1_list.append(features['feature_vector'])
            else:
                features1_list.append(features)

        features2_list = []
        for ear_info in e2['ear_features']:
            features = self.feature_extractor.load_features(ear_info['features_path'])
            # รองรับทั้ง Enhanced HOG และ Standard HOG
            if 'hog_features' in features:
                features2_list.append(features['hog_features'])
            elif 'feature_vector' in features:
                features2_list.append(features['feature_vector'])
            else:
                features2_list.append(features)

        # Calculate similarities
        similarities = []
        for f1 in features1_list:
            for f2 in features2_list:
                sim = self._calculate_similarity(f1, f2)
                similarities.append(sim)

        return {
            'elephant1': {'id': e1['id'], 'name': e1['name']},
            'elephant2': {'id': e2['id'], 'name': e2['name']},
            'max_similarity': float(max(similarities)),
            'avg_similarity': float(np.mean(similarities)),
            'min_similarity': float(min(similarities))
        }

    def visualize_match(
        self,
        query_ear: np.ndarray,
        match_result: Dict
    ) -> np.ndarray:
        """
        แสดงภาพเปรียบเทียบระหว่างหูที่ query กับหูที่ match

        Args:
            query_ear: Query ear ROI
            match_result: Match result from identify_elephant()

        Returns:
            Visualization image
        """
        # Get matched elephant info
        elephant_info = self.get_elephant_info(match_result['id'])

        if not elephant_info:
            return query_ear

        # Load first ear image from matched elephant
        matched_ear_path = elephant_info['ear_features'][0]['image_path']
        matched_ear = cv2.imread(matched_ear_path)

        # Resize to same height
        h = max(query_ear.shape[0], matched_ear.shape[0])
        query_resized = cv2.resize(query_ear, (int(query_ear.shape[1] * h / query_ear.shape[0]), h))
        matched_resized = cv2.resize(matched_ear, (int(matched_ear.shape[1] * h / matched_ear.shape[0]), h))

        # Concatenate side by side
        vis = np.hstack([query_resized, matched_resized])

        # Add labels
        cv2.putText(vis, "Query", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(vis, f"{match_result['name']}", (query_resized.shape[1] + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(vis, f"Similarity: {match_result['similarity']:.2%}",
                   (10, vis.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        return vis


if __name__ == "__main__":
    # Example usage
    print("=== Elephant Identification System ===\n")

    identifier = ElephantIdentifier()

    # List existing elephants
    elephants = identifier.list_elephants()
    print(f"จำนวนช้างในฐานข้อมูล: {len(elephants)}")

    if elephants:
        print("\nรายการช้าง:")
        for e in elephants:
            print(f"  - {e['name']} (ID: {e['id']})")

    print("\nExample: ลงทะเบียนช้างใหม่")
    print("  identifier.register_elephant(")
    print("      name='พลาย',")
    print("      ear_rois=[left_ear_roi, right_ear_roi],")
    print("      metadata={'age': 15, 'sex': 'male', 'location': 'Lampang'}")
    print("  )")

    print("\nExample: ระบุตัวช้าง")
    print("  matches = identifier.identify_elephant(ear_rois=[ear_roi])")
    print("  if matches:")
    print("      print(f\"พบช้างที่ตรงกัน: {matches[0]['name']}\")")
