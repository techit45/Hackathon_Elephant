#!/usr/bin/env python3
"""
ระบบตรวจจับและระบุช้างด้วย YOLO + HOG Features
- ใช้ YOLOv8 ตรวจจับช้างและแยกส่วนต่างๆ
- ใช้ HOG Features สำหรับจำแนกลายหู
- แม่นยำกว่า ViTPose สำหรับช้าง
"""

import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
from ultralytics import YOLO


class ElephantYOLODetector:
    """
    ตรวจจับช้างด้วย YOLOv8
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cpu',
        conf_threshold: float = 0.5
    ):
        """
        Initialize YOLO Detector

        Args:
            model_path: Path to YOLO model (ถ้าไม่ระบุจะใช้ default)
            device: 'cpu', 'cuda', or 'mps'
            conf_threshold: Confidence threshold
        """
        self.device = device
        self.conf_threshold = conf_threshold

        # โหลด YOLO model
        if model_path is None:
            # ใช้ YOLOv8x (ใหญ่ที่สุด แม่นที่สุด)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

            # ลองหาใน models/ ก่อน
            models_dir = os.path.join(project_root, 'models')
            yolo_options = ['yolov8x.pt', 'yolov8l.pt', 'yolov8m.pt']

            for yolo_file in yolo_options:
                yolo_path = os.path.join(models_dir, yolo_file)
                if os.path.exists(yolo_path):
                    model_path = yolo_path
                    break

            # ถ้าไม่เจอ ลองหาใน backup/easy_ViTPose/models/
            if model_path is None:
                vitpose_models_dir = os.path.join(project_root, 'backup', 'easy_ViTPose', 'models')
                for yolo_file in yolo_options:
                    yolo_path = os.path.join(vitpose_models_dir, yolo_file)
                    if os.path.exists(yolo_path):
                        model_path = yolo_path
                        break

            if model_path is None:
                raise FileNotFoundError("ไม่พบ YOLO model")

        print(f"📦 Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        print(f"✓ YOLO initialized on {device}")

    def detect_elephants(
        self,
        image_path: str
    ) -> Dict:
        """
        ตรวจจับช้างในรูปภาพ

        Args:
            image_path: Path to image

        Returns:
            Detection results
        """
        # อ่านรูปภาพ
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        # ตรวจจับด้วย YOLO (class 20 = elephant)
        results = self.model.predict(
            image,
            classes=[20],  # ตรวจจับเฉพาะช้าง
            conf=self.conf_threshold,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes

            for box in boxes:
                # ดึงข้อมูล bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                if cls == 20 and conf >= self.conf_threshold:  # ช้าง
                    detections.append({
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': conf,
                        'class': 'elephant'
                    })

        print(f"✓ พบช้าง: {len(detections)} ตัว")

        return {
            'image_path': image_path,
            'num_elephants': len(detections),
            'detections': detections,
            'image_shape': image.shape
        }

    def extract_ear_regions(
        self,
        image_path: str,
        detections: List[Dict],
        ear_margin: float = 0.3
    ) -> List[np.ndarray]:
        """
        แยกหูช้างจาก bounding box

        Args:
            image_path: Path to image
            detections: Detection results
            ear_margin: Margin สำหรับแยกหู (% ของ bbox)

        Returns:
            List of ear ROIs
        """
        image = cv2.imread(image_path)
        ear_rois = []

        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            bbox_width = x2 - x1
            bbox_height = y2 - y1

            # หูช้างอยู่ด้านบนของ bbox ประมาณ 1/3 บน
            # และกว้างประมาณ 40% ของ bbox แต่ละข้าง

            # หูซ้าย (จากมุมมองของเรา = ขวาของช้าง)
            left_ear_x1 = int(x1)
            left_ear_x2 = int(x1 + bbox_width * 0.4)
            left_ear_y1 = int(y1)
            left_ear_y2 = int(y1 + bbox_height * 0.5)

            # หูขวา (จากมุมมองของเรา = ซ้ายของช้าง)
            right_ear_x1 = int(x2 - bbox_width * 0.4)
            right_ear_x2 = int(x2)
            right_ear_y1 = int(y1)
            right_ear_y2 = int(y1 + bbox_height * 0.5)

            # ตัดหูออกมา
            left_ear = image[left_ear_y1:left_ear_y2, left_ear_x1:left_ear_x2]
            right_ear = image[right_ear_y1:right_ear_y2, right_ear_x1:right_ear_x2]

            if left_ear.size > 100:  # ตรวจสอบว่าไม่ใช่รูปว่าง
                ear_rois.append(left_ear)

            if right_ear.size > 100:
                ear_rois.append(right_ear)

        print(f"✓ พบหู: {len(ear_rois)} หู")

        return ear_rois

    def visualize_detections(
        self,
        image_path: str,
        detections: List[Dict],
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        แสดงผลการตรวจจับ

        Args:
            image_path: Path to image
            detections: Detection results
            save_path: Path to save

        Returns:
            Annotated image
        """
        image = cv2.imread(image_path)

        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = map(int, detection['bbox'])
            conf = detection['confidence']

            # วาด bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # ข้อความ
            label = f"Elephant {i+1}: {conf:.2%}"
            cv2.putText(
                image,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        if save_path:
            cv2.imwrite(save_path, image)
            print(f"💾 บันทึก: {save_path}")

        return image


class ElephantYOLOIdentifier:
    """
    ระบุช้างด้วย YOLO + HOG Features
    ✨ รองรับ Enhanced HOG Features
    """

    def __init__(
        self,
        database_path: str = "elephant_database",
        device: str = 'cpu',
        conf_threshold: float = 0.5,
        similarity_threshold: float = 0.85,
        use_enhanced: bool = True
    ):
        """
        Initialize

        Args:
            database_path: Path to elephant database
            device: Device for YOLO
            conf_threshold: YOLO confidence threshold
            similarity_threshold: Default similarity threshold
            use_enhanced: ✨ ใช้ Enhanced HOG Features
        """
        from core.elephant_identifier import ElephantIdentifier

        self.database_path = database_path
        self.identifier = ElephantIdentifier(database_path=database_path, use_enhanced=use_enhanced)
        self.detector = ElephantYOLODetector(device=device, conf_threshold=conf_threshold)
        self.similarity_threshold = similarity_threshold
        
        # ✨ สำหรับ Add Elephant Dialog
        self.hog_extractor = self.identifier.feature_extractor
    
    def load_database(self):
        """✨ โหลดฐานข้อมูลใหม่ (สำหรับหลังเพิ่มช้างใหม่)"""
        self.identifier.database = self.identifier._load_database()

    def identify_with_yolo(
        self,
        image_path: str,
        threshold: float = None
    ) -> Dict:
        """
        ระบุช้างโดยใช้ YOLO + HOG Features
        (อัปเดตเพื่อรองรับการแข่งขัน - M4: Unknown Detection)

        Args:
            image_path: Path to image
            threshold: Similarity threshold (ใช้ default ถ้าไม่ระบุ)

        Returns:
            Identification result (รูปแบบใหม่รองรับ Unknown)
        """
        if threshold is None:
            threshold = self.similarity_threshold

        print("\n" + "=" * 70)
        print(f"🐘 ระบุช้างด้วย YOLO + HOG: {os.path.basename(image_path)}")
        print("=" * 70)

        # Step 1: ตรวจจับช้างด้วย YOLO
        print("\n🎯 กำลังตรวจจับช้าง...")
        detect_result = self.detector.detect_elephants(image_path)

        if detect_result['num_elephants'] == 0:
            print("❌ ไม่พบช้างในภาพ")
            return {
                'success': False,
                'is_unknown': False,
                'elephant_name': None,
                'elephant_id': None,
                'confidence': 0.0,
                'error': 'No elephant detected',
                'detection_result': detect_result
            }

        # Step 2: แยกหูจาก bounding box
        print("\n👂 กำลังแยกหูจาก bounding box...")
        ear_rois = self.detector.extract_ear_regions(
            image_path,
            detect_result['detections']
        )

        if len(ear_rois) == 0:
            print("❌ ไม่พบหูช้าง")
            return {
                'success': False,
                'is_unknown': False,
                'elephant_name': None,
                'elephant_id': None,
                'confidence': 0.0,
                'error': 'No ears detected',
                'detection_result': detect_result
            }

        # Step 3: ระบุตัวช้าง (ใช้ API ใหม่)
        print(f"\n🔍 กำลังระบุตัวช้าง (threshold: {threshold:.0%})...")
        identify_result = self.identifier.identify_elephant(
            ear_rois=ear_rois,
            threshold=threshold,
            return_top_match_only=False
        )

        # Step 4: แสดงผลลัพธ์
        if identify_result['is_unknown']:
            print(f"\n❓ {identify_result['message']}")
        else:
            print(f"\n✅ {identify_result['message']}")

            # แสดงรายละเอียด
            all_matches = identify_result.get('all_matches', [])
            if all_matches:
                print(f"\n📊 ผลการจับคู่ทั้งหมด: {len(all_matches)} ตัว\n")
                for i, match in enumerate(all_matches[:3], 1):  # แสดงแค่ 3 อันดับแรก
                    print(f"อันดับ {i}:")
                    print(f"  🐘 ชื่อ: {match['name']}")
                    print(f"  🆔 ID: {match['id']}")
                    print(f"  📊 ความคล้ายคลึง: {match['similarity']:.2%}")
                    print()

        # Visualize detections
        vis_image = self.detector.visualize_detections(
            image_path,
            detect_result['detections'],
            save_path=f"yolo_result_{os.path.basename(image_path)}"
        )

        # เพิ่มข้อมูลเพิ่มเติม
        identify_result['detection_result'] = detect_result
        identify_result['num_ears'] = len(ear_rois)
        identify_result['image_path'] = image_path

        return identify_result

    def identify_elephant(self, image_path: str) -> Dict:
        """
        ระบุตัวช้าง (สำหรับ evaluate_competition.py)

        Args:
            image_path: Path to image

        Returns:
            Result dictionary
        """
        return self.identify_with_yolo(image_path, threshold=self.similarity_threshold)


if __name__ == "__main__":
    print("=" * 70)
    print("Elephant Detection with YOLOv8")
    print("=" * 70)

    # ตัวอย่างการใช้งาน
    detector = ElephantYOLODetector()
    result = detector.detect_elephants("path/to/elephant.jpg")
    print(f"Detected {result['num_elephants']} elephants")
