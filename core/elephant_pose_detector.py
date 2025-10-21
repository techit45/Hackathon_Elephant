#!/usr/bin/env python3
"""
Elephant Pose Estimation using ViTPose
- ตรวจจับ keypoints บนตัวช้าง
- ระบุตำแหน่งหู, งา, หัว, ตัว, ขา
- ใช้ร่วมกับระบบระบุช้าง
"""

import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
import json

# Note: ต้องติดตั้ง easy_ViTPose ก่อน
# git clone https://github.com/JunkyByte/easy_ViTPose.git
# cd easy_ViTPose
# pip install -e .
# pip install -r requirements.txt

try:
    from vit_pose import VitInference
    VITPOSE_AVAILABLE = True
except ImportError:
    VITPOSE_AVAILABLE = False
    print("⚠️  ViTPose ไม่พร้อมใช้งาน - ให้ติดตั้งตาม README_VITPOSE.md")


class ElephantPoseDetector:
    """
    ตรวจจับ pose และ keypoints ของช้างด้วย ViTPose
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        yolo_path: Optional[str] = None,
        device: str = 'cpu'
    ):
        """
        Initialize Elephant Pose Detector

        Args:
            model_path: Path to ViTPose model (ถ้าไม่ระบุจะใช้ default)
            yolo_path: Path to YOLO model (ถ้าไม่ระบุจะใช้ default)
            device: 'cpu', 'cuda', or 'mps'
        """
        if not VITPOSE_AVAILABLE:
            raise ImportError(
                "ViTPose not installed. Please install easy_ViTPose first.\n"
                "See README_VITPOSE.md for instructions."
            )

        self.device = device

        # Initialize ViTPose
        # model_path และ yolo_path จะถูก download อัตโนมัติถ้าไม่ระบุ
        self.model = VitInference(
            model=model_path or 'vitpose-b',  # Options: vitpose-s, vitpose-b, vitpose-l, vitpose-h
            yolo=yolo_path or 'yolov8x',
            model_name='animal',  # สำหรับสัตว์
            device=device
        )

        print(f"✓ ViTPose initialized on {device}")

    def detect_pose(
        self,
        image_path: str,
        conf_threshold: float = 0.5
    ) -> Dict:
        """
        ตรวจจับ pose จากรูปภาพ

        Args:
            image_path: Path to image
            conf_threshold: Confidence threshold

        Returns:
            Detection results with keypoints
        """
        # อ่านรูปภาพ
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        # ตรวจจับ keypoints
        keypoints = self.model.inference(image)

        # กรอง detections ตาม confidence
        filtered_results = []

        for detection in keypoints:
            # detection มี: bbox, keypoints, scores
            if detection['bbox_score'] >= conf_threshold:
                filtered_results.append(detection)

        return {
            'image_path': image_path,
            'num_elephants': len(filtered_results),
            'detections': filtered_results,
            'image_shape': image.shape
        }

    def get_ear_regions_from_pose(
        self,
        image_path: str,
        keypoints_result: Dict,
        margin: int = 50
    ) -> List[np.ndarray]:
        """
        ใช้ pose keypoints เพื่อระบุตำแหน่งหูที่แม่นยำกว่า

        Args:
            image_path: Path to image
            keypoints_result: Result from detect_pose()
            margin: Margin around keypoints

        Returns:
            List of ear ROIs
        """
        image = cv2.imread(image_path)
        ear_rois = []

        for detection in keypoints_result['detections']:
            keypoints = detection['keypoints']  # Shape: (num_keypoints, 3) [x, y, confidence]

            # ViTPose animal keypoints สำหรับช้าง (ตาม AP-10K dataset):
            # จุดสำคัญ: 0=หัว, 1-2=หู, 3-4=ตา, 5-6=จมูก, etc.
            # ต้องตรวจสอบ keypoint mapping ที่แน่นอนจาก model

            # สมมติว่า keypoints 1 และ 2 เป็นหูซ้าย-ขวา
            ear_keypoint_indices = [1, 2]  # อาจต้องปรับตาม model

            for idx in ear_keypoint_indices:
                if idx < len(keypoints):
                    x, y, conf = keypoints[idx]

                    if conf > 0.3:  # มั่นใจพอ
                        # สร้าง bounding box รอบหู
                        x1 = max(0, int(x - margin))
                        y1 = max(0, int(y - margin))
                        x2 = min(image.shape[1], int(x + margin))
                        y2 = min(image.shape[0], int(y + margin))

                        ear_roi = image[y1:y2, x1:x2]

                        if ear_roi.size > 0:
                            ear_rois.append(ear_roi)

        return ear_rois

    def visualize_pose(
        self,
        image_path: str,
        keypoints_result: Dict,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        แสดงผล pose keypoints บนภาพ

        Args:
            image_path: Path to image
            keypoints_result: Result from detect_pose()
            save_path: Path to save visualization

        Returns:
            Visualization image
        """
        image = cv2.imread('output/temp/temp_frames/Igor/ไอโกะ_000002.jpg')

        # วาด keypoints และ skeleton
        for detection in keypoints_result['detections']:
            # วาด bounding box
            bbox = detection['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # วาด keypoints
            keypoints = detection['keypoints']

            for i, (x, y, conf) in enumerate(keypoints):
                if conf > 0.3:  # แสดงเฉพาะ keypoints ที่มั่นใจ
                    # สีต่างกันตามประเภท keypoint
                    if i in [1, 2]:  # หู
                        color = (255, 0, 0)  # น้ำเงิน
                        radius = 8
                    elif i == 0:  # หัว
                        color = (0, 255, 0)  # เขียว
                        radius = 10
                    else:
                        color = (0, 0, 255)  # แดง
                        radius = 5

                    cv2.circle(image, (int(x), int(y)), radius, color, -1)
                    cv2.putText(
                        image,
                        str(i),
                        (int(x) + 5, int(y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1
                    )

            # วาด skeleton (เชื่อม keypoints)
            # กำหนด connections ตาม animal skeleton
            # ตัวอย่าง: [หัว-หูซ้าย, หัว-หูขวา, ...]
            connections = [
                (0, 1), (0, 2),  # หัว-หู
                # เพิ่ม connections อื่นๆ ตาม skeleton
            ]

            for p1, p2 in connections:
                if p1 < len(keypoints) and p2 < len(keypoints):
                    x1, y1, c1 = keypoints[p1]
                    x2, y2, c2 = keypoints[p2]

                    if c1 > 0.3 and c2 > 0.3:
                        cv2.line(
                            image,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            (255, 255, 0),
                            2
                        )

        if save_path:
            cv2.imwrite(save_path, image)
            print(f"💾 บันทึก: {save_path}")

        return image

    def get_elephant_features_from_pose(
        self,
        keypoints_result: Dict
    ) -> Dict:
        """
        สกัดลักษณะเด่นของช้างจาก pose keypoints

        Args:
            keypoints_result: Result from detect_pose()

        Returns:
            Feature dictionary
        """
        features_list = []

        for detection in keypoints_result['detections']:
            keypoints = detection['keypoints']

            # คำนวณลักษณะต่างๆ
            features = {
                'bbox': detection['bbox'],
                'bbox_score': detection['bbox_score'],
                'num_visible_keypoints': sum(1 for kp in keypoints if kp[2] > 0.3),
                'keypoints_confidence_avg': np.mean([kp[2] for kp in keypoints]),
            }

            # คำนวณระยะห่างระหว่างจุดสำคัญ
            if len(keypoints) >= 3:
                # ระยะห่างหู (ถ้ามี)
                if keypoints[1][2] > 0.3 and keypoints[2][2] > 0.3:
                    ear_distance = np.linalg.norm(
                        keypoints[1][:2] - keypoints[2][:2]
                    )
                    features['ear_distance'] = ear_distance

                # ขนาดของหัว (ประมาณ)
                head_keypoints = [kp[:2] for kp in keypoints[:7] if kp[2] > 0.3]
                if len(head_keypoints) >= 2:
                    head_keypoints = np.array(head_keypoints)
                    head_width = np.max(head_keypoints[:, 0]) - np.min(head_keypoints[:, 0])
                    head_height = np.max(head_keypoints[:, 1]) - np.min(head_keypoints[:, 1])
                    features['head_width'] = head_width
                    features['head_height'] = head_height
                    features['head_aspect_ratio'] = head_width / head_height if head_height > 0 else 0

            features_list.append(features)

        return {
            'num_elephants': len(features_list),
            'features': features_list
        }


class ElephantPoseIdentifier:
    """
    ผสาน Pose Detection + HOG Features สำหรับระบุช้าง
    """

    def __init__(
        self,
        database_path: str = "elephant_database",
        device: str = 'cpu'
    ):
        """
        Initialize

        Args:
            database_path: Path to elephant database
            device: Device for ViTPose
        """
        from elephant_identifier import ElephantIdentifier

        self.identifier = ElephantIdentifier(database_path=database_path)
        self.pose_detector = ElephantPoseDetector(device=device)

    def identify_with_pose(
        self,
        image_path: str,
        threshold: float = 0.70
    ) -> Dict:
        """
        ระบุช้างโดยใช้ Pose Detection + HOG Features

        Args:
            image_path: Path to image
            threshold: Similarity threshold

        Returns:
            Identification result
        """
        print("\n" + "=" * 70)
        print(f"🐘 ระบุช้างด้วย Pose Estimation: {os.path.basename(image_path)}")
        print("=" * 70)

        # Step 1: ตรวจจับ pose
        print("\n🎯 กำลังตรวจจับ pose...")
        pose_result = self.pose_detector.detect_pose(image_path)

        print(f"✓ พบช้าง: {pose_result['num_elephants']} ตัว")

        if pose_result['num_elephants'] == 0:
            print("❌ ไม่พบช้างในภาพ")
            return {'success': False, 'error': 'No elephant detected'}

        # Step 2: แยกหูจาก pose keypoints
        print("\n👂 กำลังแยกหูจาก pose keypoints...")
        ear_rois = self.pose_detector.get_ear_regions_from_pose(
            image_path,
            pose_result
        )

        print(f"✓ พบหู: {len(ear_rois)} หู")

        if len(ear_rois) == 0:
            print("❌ ไม่พบหูช้าง")
            return {'success': False, 'error': 'No ears detected'}

        # Step 3: ระบุตัวช้าง
        print(f"\n🔍 กำลังระบุตัวช้าง (threshold: {threshold:.0%})...")
        matches = self.identifier.identify_elephant(
            ear_rois=ear_rois,
            threshold=threshold
        )

        # Step 4: แสดงผลลัพธ์
        if matches:
            print(f"\n✅ พบช้างที่ตรงกัน: {len(matches)} ตัว\n")

            for i, match in enumerate(matches, 1):
                print(f"อันดับ {i}:")
                print(f"  🐘 ชื่อ: {match['name']}")
                print(f"  🆔 ID: {match['id']}")
                print(f"  📊 ความคล้ายคลึง: {match['similarity']:.2%}")
                print()

            # Visualize
            vis_image = self.pose_detector.visualize_pose(
                image_path,
                pose_result,
                save_path=f"pose_result_{os.path.basename(image_path)}"
            )

            return {
                'success': True,
                'image_path': image_path,
                'matches': matches,
                'pose_result': pose_result,
                'num_ears': len(ear_rois)
            }

        else:
            print("❌ ไม่พบช้างที่ตรงกันในฐานข้อมูล")
            return {
                'success': False,
                'error': 'No match found',
                'pose_result': pose_result
            }


if __name__ == "__main__":
    print("=" * 70)
    print("Elephant Pose Estimation with ViTPose")
    print("=" * 70)

    if not VITPOSE_AVAILABLE:
        print("\n⚠️  ViTPose ยังไม่ได้ติดตั้ง")
        print("\nขั้นตอนการติดตั้ง:")
        print("1. git clone https://github.com/JunkyByte/easy_ViTPose.git")
        print("2. cd easy_ViTPose")
        print("3. pip install -e .")
        print("4. pip install -r requirements.txt")
        print("\nดูรายละเอียดเพิ่มเติมใน README_VITPOSE.md")
    else:
        print("\n✓ ViTPose พร้อมใช้งาน")

        # ตัวอย่างการใช้งาน
        print("\nตัวอย่างการใช้งาน:")
        print("=" * 70)

        print("\n1. ตรวจจับ pose:")
        print("   detector = ElephantPoseDetector()")
        print("   result = detector.detect_pose('elephant.jpg')")
        print("   detector.visualize_pose('elephant.jpg', result, 'output.jpg')")

        print("\n2. ระบุช้างด้วย pose:")
        print("   identifier = ElephantPoseIdentifier()")
        print("   result = identifier.identify_with_pose('elephant.jpg')")
