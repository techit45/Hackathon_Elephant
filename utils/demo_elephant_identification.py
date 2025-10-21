#!/usr/bin/env python3
"""
Demo: Elephant Identification System
ตัวอย่างการใช้งานระบบระบุตัวช้างด้วย HOG features และ ear pattern analysis
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.elephant_detector import ElephantDetector
from core.elephant_hog_features import ElephantHOGExtractor
from core.elephant_identifier import ElephantIdentifier


def demo_detection(image_path: str):
    """
    Demo 1: ตรวจจับส่วนต่างๆ ของช้าง
    """
    print("=" * 60)
    print("DEMO 1: ตรวจจับส่วนต่างๆ ของช้าง")
    print("=" * 60)

    # สร้าง detector
    detector = ElephantDetector(image_path)

    # ตรวจจับทุกส่วน
    print("\n🔍 กำลังตรวจจับช้าง...")
    features = detector.detect_all_features()

    # แสดงผลลัพธ์
    print("\n📊 ผลการตรวจจับ:")
    if features['elephant_body']:
        x, y, w, h = features['elephant_body']
        print(f"  ✓ พบตัวช้าง: ขนาด {w}x{h} pixels")
    else:
        print("  ✗ ไม่พบตัวช้าง")

    print(f"  ✓ พบหู: {len(features['ears'])} หู")
    for i, ear in enumerate(features['ears']):
        print(f"    - หูที่ {i+1}: ขนาด {ear['bbox'][2]}x{ear['bbox'][3]} pixels")

    print(f"  ✓ พบงา: {len(features['tusks'])} งา")
    for i, tusk in enumerate(features['tusks']):
        print(f"    - งาที่ {i+1}: ขนาด {tusk['bbox'][2]}x{tusk['bbox'][3]} pixels")

    # แสดงภาพผลลัพธ์
    result = detector.visualize_detections(features)
    cv2.imwrite('output_1_detection.jpg', result)
    print("\n💾 บันทึก: output_1_detection.jpg")

    # แยก ROIs
    rois = detector.extract_rois(features)

    # บันทึก ROIs
    if rois['elephant'] is not None:
        cv2.imwrite('output_1_elephant_body.jpg', rois['elephant'])
        print("💾 บันทึก: output_1_elephant_body.jpg")

    for i, ear_roi in enumerate(rois['ears']):
        cv2.imwrite(f'output_1_ear_{i+1}.jpg', ear_roi)
        print(f"💾 บันทึก: output_1_ear_{i+1}.jpg")

    return rois


def demo_feature_extraction(ear_rois: list):
    """
    Demo 2: สกัด HOG features จากหูช้าง
    """
    print("\n" + "=" * 60)
    print("DEMO 2: สกัด HOG Features จากหูช้าง")
    print("=" * 60)

    if not ear_rois:
        print("\n⚠️  ไม่มี ear ROIs สำหรับการวิเคราะห์")
        return []

    # สร้าง feature extractor
    extractor = ElephantHOGExtractor()

    ear_features_list = []

    for i, ear_roi in enumerate(ear_rois):
        print(f"\n🔬 กำลังวิเคราะห์หูที่ {i+1}...")

        # สกัด features
        features = extractor.extract_ear_patterns(ear_roi)

        print(f"  ✓ HOG feature vector: {len(features['hog_features'])} มิติ")
        print(f"  ✓ Combined feature vector: {len(features['feature_vector'])} มิติ")
        print(f"  ✓ Edge density: {features['edge_density']:.4f}")
        print(f"  ✓ Number of corners: {features['n_corners']}")
        print(f"  ✓ Hu moments: {features['hu_moments'].shape}")

        # แสดง HOG visualization
        hog_vis = extractor.visualize_hog(ear_roi)
        cv2.imwrite(f'output_2_hog_ear_{i+1}.jpg', hog_vis)
        print(f"  💾 บันทึก HOG visualization: output_2_hog_ear_{i+1}.jpg")

        ear_features_list.append(features)

    return ear_features_list


def demo_registration():
    """
    Demo 3: ลงทะเบียนช้างเข้าระบบ
    """
    print("\n" + "=" * 60)
    print("DEMO 3: ลงทะเบียนช้างเข้าระบบ")
    print("=" * 60)

    identifier = ElephantIdentifier(database_path="elephant_database")

    # ตรวจสอบว่ามี ear ROIs หรือไม่
    ear_files = []
    for i in range(1, 10):  # ลองหาไฟล์ ear_1.jpg ถึง ear_9.jpg
        filename = f'output_1_ear_{i}.jpg'
        import os
        if os.path.exists(filename):
            ear_files.append(filename)

    if not ear_files:
        print("\n⚠️  ไม่พบ ear ROIs")
        print("   กรุณารัน demo_detection() ก่อน")
        return None

    print(f"\n📁 พบ ear ROIs: {len(ear_files)} ไฟล์")

    # โหลด ear ROIs
    ear_rois = []
    for filename in ear_files[:2]:  # ใช้แค่ 2 หูแรก
        ear_roi = cv2.imread(filename)
        if ear_roi is not None:
            ear_rois.append(ear_roi)
            print(f"  ✓ โหลด: {filename}")

    if not ear_rois:
        print("\n⚠️  ไม่สามารถโหลด ear ROIs ได้")
        return None

    # ลงทะเบียนช้าง (ตัวอย่าง)
    print("\n📝 ลงทะเบียนช้างใหม่...")
    elephant_id = identifier.register_elephant(
        name="ช้างทดสอบ_001",
        ear_rois=ear_rois,
        metadata={
            'location': 'Lampang',
            'estimated_age': 'Unknown',
            'sex': 'Unknown',
            'notes': 'Registered from demo image'
        }
    )

    print(f"\n✓ ลงทะเบียนสำเร็จ!")
    print(f"  ID: {elephant_id}")

    return identifier


def demo_identification(identifier: ElephantIdentifier):
    """
    Demo 4: ระบุตัวช้างจากรูปภาพใหม่
    """
    print("\n" + "=" * 60)
    print("DEMO 4: ระบุตัวช้างจากรูปภาพ")
    print("=" * 60)

    if identifier is None:
        print("\n⚠️  ไม่มี identifier")
        return

    # โหลด ear ROIs สำหรับการทดสอบ
    import os
    ear_files = [f for f in os.listdir('.') if f.startswith('output_1_ear_') and f.endswith('.jpg')]

    if not ear_files:
        print("\n⚠️  ไม่พบ ear ROIs สำหรับทดสอบ")
        return

    print(f"\n🔍 กำลังระบุตัวช้างจาก {len(ear_files)} ear ROIs...")

    # โหลด ear ROI แรก
    test_ear = cv2.imread(ear_files[0])

    if test_ear is None:
        print("\n⚠️  ไม่สามารถโหลดรูปภาพได้")
        return

    # ระบุตัวช้าง
    matches = identifier.identify_elephant(
        ear_rois=[test_ear],
        threshold=0.7  # ปรับ threshold ตามความเหมาะสม
    )

    print("\n📊 ผลการระบุ:")
    if matches:
        print(f"  ✓ พบช้างที่ตรงกัน: {len(matches)} ตัว\n")
        for i, match in enumerate(matches[:3], 1):  # แสดง top 3
            print(f"  {i}. {match['name']} (ID: {match['id']})")
            print(f"     ความคล้ายคลึง: {match['similarity']:.2%}")
            print(f"     ลงทะเบียน: {match['registered_date'][:10]}")
            if match.get('metadata'):
                print(f"     ข้อมูล: {match['metadata']}")
            print()

            # แสดงภาพเปรียบเทียบ
            if i == 1:  # แสดงแค่ match แรก
                vis = identifier.visualize_match(test_ear, match)
                cv2.imwrite('output_4_match_visualization.jpg', vis)
                print("  💾 บันทึกภาพเปรียบเทียบ: output_4_match_visualization.jpg\n")
    else:
        print("  ✗ ไม่พบช้างที่ตรงกันในฐานข้อมูล")


def demo_database_info(identifier: ElephantIdentifier):
    """
    Demo 5: แสดงข้อมูลในฐานข้อมูล
    """
    print("\n" + "=" * 60)
    print("DEMO 5: ข้อมูลฐานข้อมูลช้าง")
    print("=" * 60)

    elephants = identifier.list_elephants()

    print(f"\n📚 จำนวนช้างทั้งหมดในระบบ: {len(elephants)} ตัว")

    if elephants:
        print("\n📋 รายการช้าง:")
        for i, elephant in enumerate(elephants, 1):
            print(f"\n  {i}. {elephant['name']} (ID: {elephant['id']})")
            print(f"     ลงทะเบียนเมื่อ: {elephant['registered_date'][:10]}")
            print(f"     จำนวน ear features: {elephant['n_ear_features']}")
            if elephant.get('metadata'):
                print(f"     ข้อมูลเพิ่มเติม:")
                for key, value in elephant['metadata'].items():
                    print(f"       - {key}: {value}")


def main():
    """
    Main demo function
    """
    print("\n" + "🐘" * 30)
    print("ระบบระบุตัวช้างด้วย HOG Features และ Ear Pattern Analysis")
    print("Elephant Identification System - DEMO")
    print("🐘" * 30)

    # ตั้งค่า
    IMAGE_PATH = "/var/folders/7f/7bd647vn0ks12cm4k6qkwylm0000gn/T/TemporaryItems/NSIRD_screencaptureui_SdHjkG/ภาพถ่ายหน้าจอ 2568-10-21 เวลา 08.11.35.png"

    # ตรวจสอบว่ามีไฟล์หรือไม่
    import os
    if not os.path.exists(IMAGE_PATH):
        print(f"\n⚠️  ไม่พบไฟล์: {IMAGE_PATH}")
        print("\nกรุณาเปลี่ยนค่า IMAGE_PATH ใน demo_elephant_identification.py")
        print("หรือใส่ไฟล์รูปช้างชื่อ 'elephant.jpg' ในโฟลเดอร์นี้")
        return

    try:
        # Demo 1: ตรวจจับช้าง
        rois = demo_detection(IMAGE_PATH)

        # Demo 2: สกัด features
        if rois and rois['ears']:
            ear_features = demo_feature_extraction(rois['ears'])

        # Demo 3: ลงทะเบียนช้าง
        identifier = demo_registration()

        # Demo 4: ระบุตัวช้าง
        if identifier:
            demo_identification(identifier)

            # Demo 5: แสดงข้อมูลฐานข้อมูล
            demo_database_info(identifier)

        # สรุป
        print("\n" + "=" * 60)
        print("✅ DEMO เสร็จสมบูรณ์!")
        print("=" * 60)
        print("\n📁 ไฟล์ที่สร้างขึ้น:")
        output_files = [f for f in os.listdir('.') if f.startswith('output_')]
        for f in sorted(output_files):
            print(f"  - {f}")

        print("\n📚 ฐานข้อมูล:")
        print("  - elephant_database/")

        print("\n💡 ขั้นตอนต่อไป:")
        print("  1. เพิ่มรูปช้างตัวอื่นๆ เข้าระบบ")
        print("  2. ทดสอบการระบุด้วยรูปภาพใหม่")
        print("  3. ปรับแต่งพารามิเตอร์สำหรับความแม่นยำที่ดีขึ้น")

    except Exception as e:
        print(f"\n❌ เกิดข้อผิดพลาด: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
