#!/usr/bin/env python3
"""
Script สำหรับลงทะเบียนช้างจาก dataset อัตโนมัติ
"""

import os
import glob
from core.elephant_yolo_detector import ElephantYOLOIdentifier

def register_elephants_from_dataset():
    """ลงทะเบียนช้างทั้งหมดจาก dataset"""

    print("=" * 70)
    print("🐘 ลงทะเบียนช้างจาก Dataset")
    print("=" * 70)

    # โหลดระบบ
    identifier = ElephantYOLOIdentifier(
        database_path='data/elephant_database',
        device='cpu',
        use_enhanced=True
    )

    # ช้างที่จะลงทะเบียน
    elephants = {
        'aiko': {'name': 'ไอโกะ', 'folder': 'dataset/train/aiko'},
        'namfon': {'name': 'น้ำฝน', 'folder': 'dataset/train/namfon'},
        'rasami': {'name': 'รัศมี', 'folder': 'dataset/train/rasami'}
    }

    for elephant_key, elephant_info in elephants.items():
        name = elephant_info['name']
        folder = elephant_info['folder']

        print(f"\n{'=' * 70}")
        print(f"📋 กำลังลงทะเบียน: {name}")
        print(f"{'=' * 70}")

        if not os.path.exists(folder):
            print(f"❌ ไม่พบโฟลเดอร์: {folder}")
            continue

        # หารูปทั้งหมด
        images = glob.glob(os.path.join(folder, '*.jpg'))
        images.extend(glob.glob(os.path.join(folder, '*.png')))

        if not images:
            print(f"❌ ไม่พบรูปใน {folder}")
            continue

        # เลือกรูปที่มีคุณภาพดี (10 รูปแรก)
        selected_images = sorted(images)[:10]

        print(f"📸 พบรูป: {len(images)} รูป")
        print(f"✅ เลือก: {len(selected_images)} รูป")

        # แยกหูจากรูปทั้งหมด
        all_ear_rois = []

        for i, img_path in enumerate(selected_images, 1):
            print(f"\n  [{i}/{len(selected_images)}] กำลังประมวลผล: {os.path.basename(img_path)}")

            try:
                # ตรวจจับช้าง
                detect_result = identifier.detector.detect_elephants(img_path)

                if detect_result['num_elephants'] == 0:
                    print(f"    ⚠️  ไม่พบช้าง - ข้าม")
                    continue

                # แยกหู
                ear_rois = identifier.detector.extract_ear_regions(
                    img_path,
                    detect_result['detections']
                )

                if len(ear_rois) > 0:
                    all_ear_rois.extend(ear_rois)
                    print(f"    ✓ พบหู {len(ear_rois)} หู (รวม: {len(all_ear_rois)} หู)")
                else:
                    print(f"    ⚠️  ไม่พบหู - ข้าม")

            except Exception as e:
                print(f"    ❌ ข้อผิดพลาด: {str(e)}")
                continue

        # ลงทะเบียน
        if len(all_ear_rois) >= 2:  # ต้องมีอย่างน้อย 2 หู
            print(f"\n💾 กำลังบันทึกช้าง '{name}' ({len(all_ear_rois)} หู)...")

            try:
                elephant_id = identifier.identifier.register_elephant(
                    name=name,
                    ear_rois=all_ear_rois,
                    metadata={
                        'source': 'dataset',
                        'num_images': len(selected_images),
                        'num_ears': len(all_ear_rois)
                    }
                )
                print(f"✅ ลงทะเบียนสำเร็จ! ID: {elephant_id}")

            except Exception as e:
                print(f"❌ ไม่สามารถลงทะเบียน: {str(e)}")
        else:
            print(f"\n❌ ไม่สามารถลงทะเบียน: พบหูเพียง {len(all_ear_rois)} หู (ต้องการอย่างน้อย 2 หู)")

    # สรุปผล
    print(f"\n{'=' * 70}")
    print("📊 สรุปผลการลงทะเบียน")
    print(f"{'=' * 70}")

    elephants_in_db = identifier.identifier.list_elephants()
    print(f"\n✅ จำนวนช้างในฐานข้อมูล: {len(elephants_in_db)} ตัว\n")

    for elephant in elephants_in_db:
        print(f"  🐘 {elephant['name']}")
        print(f"     ID: {elephant['id']}")
        print(f"     หู: {elephant['n_ear_features']} หู")
        print()

    print("=" * 70)
    print("🎉 เสร็จสิ้น! พร้อมใช้งานระบบแล้ว")
    print("=" * 70)


if __name__ == '__main__':
    register_elephants_from_dataset()
