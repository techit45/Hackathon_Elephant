#!/usr/bin/env python3
"""
ระบบประมวลผลวิดีโอช้างและสร้างฐานข้อมูล
- แยก frames จากวิดีโอแต่ละตัว
- ตรวจจับช้างและหู
- ลงทะเบียนเข้าฐานข้อมูล
"""

import cv2
import os
import numpy as np
from typing import List, Dict, Tuple
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.extract_frames_from_video import VideoFrameExtractor
from core.elephant_detector import ElephantDetector
from core.elephant_identifier import ElephantIdentifier


class ElephantVideoProcessor:
    """
    ระบบประมวลผลวิดีโอช้างทั้งหมด
    """

    def __init__(self, database_path: str = "elephant_database"):
        """
        Initialize processor

        Args:
            database_path: Path to elephant database
        """
        self.database_path = database_path
        self.identifier = ElephantIdentifier(database_path=database_path)

    def process_video(
        self,
        video_path: str,
        elephant_name: str,
        metadata: Dict = None,
        extraction_method: str = "time_interval",
        interval_seconds: float = 2.0,
        max_frames: int = 50
    ) -> Dict:
        """
        ประมวลผลวิดีโอช้าง 1 ตัว

        Args:
            video_path: Path to video file
            elephant_name: ชื่อช้าง
            metadata: ข้อมูลเพิ่มเติม
            extraction_method: วิธีการแยก frames ('time_interval', 'scene_change', 'every_n')
            interval_seconds: ช่วงเวลาแยก frames (วินาที)
            max_frames: จำนวน frames สูงสุดที่จะแยก

        Returns:
            ผลลัพธ์การประมวลผล
        """
        print("\n" + "=" * 70)
        print(f"🐘 ประมวลผลช้าง: {elephant_name}")
        print("=" * 70)

        # สร้างโฟลเดอร์สำหรับช้างตัวนี้
        elephant_dir = os.path.join("temp_frames", elephant_name.replace(" ", "_"))
        os.makedirs(elephant_dir, exist_ok=True)

        # Step 1: แยก frames จากวิดีโอ
        print(f"\n📹 กำลังแยก frames จาก: {video_path}")
        try:
            extractor = VideoFrameExtractor(video_path)

            if extraction_method == "time_interval":
                extractor.extract_by_time_interval(
                    interval_seconds=interval_seconds,
                    output_dir=elephant_dir,
                    prefix=f"{elephant_name.replace(' ', '_')}"
                )
            elif extraction_method == "scene_change":
                extractor.extract_with_scene_change(
                    threshold=30.0,
                    min_interval_frames=int(extractor.fps * interval_seconds),
                    output_dir=elephant_dir,
                    prefix=f"{elephant_name.replace(' ', '_')}"
                )
            else:  # every_n
                n_frames = int(extractor.fps * interval_seconds)
                extractor.extract_every_n_frames(
                    n=n_frames,
                    output_dir=elephant_dir,
                    prefix=f"{elephant_name.replace(' ', '_')}"
                )

        except Exception as e:
            print(f"❌ ไม่สามารถแยก frames ได้: {e}")
            return {"success": False, "error": str(e)}

        # Step 2: หา frames ที่มีช้างและมีคุณภาพดี
        print(f"\n🔍 กำลังวิเคราะห์ frames...")
        frame_files = sorted([
            os.path.join(elephant_dir, f)
            for f in os.listdir(elephant_dir)
            if f.endswith(('.jpg', '.png'))
        ])

        if not frame_files:
            print(f"❌ ไม่พบ frames ที่แยกได้")
            return {"success": False, "error": "No frames extracted"}

        # จำกัดจำนวน frames
        if len(frame_files) > max_frames:
            # สุ่มเลือก frames
            import random
            frame_files = random.sample(frame_files, max_frames)
            frame_files.sort()

        print(f"  พบ {len(frame_files)} frames")

        # Step 3: ตรวจจับช้างและหูในแต่ละ frame
        good_ears = []
        processed_count = 0

        for frame_path in frame_files:
            try:
                detector = ElephantDetector(frame_path)
                features = detector.detect_all_features()

                # ตรวจสอบว่าพบช้างและหูหรือไม่
                if features['elephant_body'] and len(features['ears']) > 0:
                    rois = detector.extract_rois(features)

                    # เก็บหูที่พบ
                    for i, ear_roi in enumerate(rois['ears']):
                        # ตรวจสอบคุณภาพของหู (ไม่เบลอมาก, ขนาดเพียงพอ)
                        if self._is_good_ear(ear_roi):
                            good_ears.append({
                                'roi': ear_roi,
                                'frame_path': frame_path,
                                'ear_number': i + 1
                            })

                processed_count += 1

                if processed_count % 10 == 0:
                    print(f"  ประมวลผลแล้ว: {processed_count}/{len(frame_files)} frames")

            except Exception as e:
                # Skip frames ที่มีปัญหา
                continue

        print(f"\n✓ พบหูที่มีคุณภาพดี: {len(good_ears)} หู")

        if len(good_ears) == 0:
            print(f"❌ ไม่พบหูช้างที่มีคุณภาพดีพอ")
            return {
                "success": False,
                "error": "No good quality ears found"
            }

        # Step 4: เลือกหูที่ดีที่สุดสำหรับลงทะเบียน
        # เลือกหลายๆ หูเพื่อเพิ่มความแม่นยำ
        num_ears_to_register = min(10, len(good_ears))
        selected_ears = self._select_best_ears(good_ears, num_ears_to_register)

        print(f"\n📝 เลือกหูสำหรับลงทะเบียน: {len(selected_ears)} หู")

        # บันทึกรูปหูที่เลือก
        ear_save_dir = os.path.join(elephant_dir, "selected_ears")
        os.makedirs(ear_save_dir, exist_ok=True)

        selected_ear_rois = []
        for i, ear_info in enumerate(selected_ears):
            ear_path = os.path.join(ear_save_dir, f"ear_{i+1}.jpg")
            cv2.imwrite(ear_path, ear_info['roi'])
            selected_ear_rois.append(ear_info['roi'])
            print(f"  💾 {ear_path}")

        # Step 5: ลงทะเบียนช้างเข้าฐานข้อมูล
        print(f"\n📋 กำลังลงทะเบียนช้าง: {elephant_name}")

        try:
            elephant_id = self.identifier.register_elephant(
                name=elephant_name,
                ear_rois=selected_ear_rois[:2],  # ใช้ 2 หูที่ดีที่สุด
                metadata=metadata or {
                    'video_source': video_path,
                    'total_frames_processed': processed_count,
                    'good_ears_found': len(good_ears),
                    'registered_ears': len(selected_ear_rois)
                }
            )

            print(f"\n✅ ลงทะเบียนสำเร็จ!")
            print(f"  ID: {elephant_id}")
            print(f"  ชื่อ: {elephant_name}")

            return {
                "success": True,
                "elephant_id": elephant_id,
                "name": elephant_name,
                "frames_processed": processed_count,
                "good_ears_found": len(good_ears),
                "registered_ears": len(selected_ear_rois),
                "ear_save_dir": ear_save_dir
            }

        except Exception as e:
            print(f"❌ ไม่สามารถลงทะเบียนได้: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def _is_good_ear(self, ear_roi: np.ndarray) -> bool:
        """
        ตรวจสอบคุณภาพของหู

        Args:
            ear_roi: Ear region of interest

        Returns:
            True ถ้าหูมีคุณภาพดี
        """
        # ตรวจสอบขนาด
        h, w = ear_roi.shape[:2]
        if h < 50 or w < 50:
            return False

        # ตรวจสอบความคมชัด (Laplacian variance)
        gray = cv2.cvtColor(ear_roi, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # ถ้า variance ต่ำ = เบลอ
        if laplacian_var < 100:
            return False

        # ตรวจสอบความสว่าง
        mean_brightness = np.mean(gray)
        if mean_brightness < 30 or mean_brightness > 225:
            return False

        return True

    def _select_best_ears(
        self,
        ears: List[Dict],
        num_select: int = 10
    ) -> List[Dict]:
        """
        เลือกหูที่ดีที่สุด

        Args:
            ears: List of ear dictionaries
            num_select: จำนวนหูที่ต้องการ

        Returns:
            Selected ears
        """
        # คำนวณคะแนนสำหรับแต่ละหู
        scored_ears = []

        for ear_info in ears:
            ear_roi = ear_info['roi']

            # คำนวณความคมชัด
            gray = cv2.cvtColor(ear_roi, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

            # คำนวณขนาด
            size_score = ear_roi.shape[0] * ear_roi.shape[1]

            # คำนวณ contrast
            contrast = gray.std()

            # รวมคะแนน
            score = sharpness * 0.5 + (size_score / 10000) * 0.3 + contrast * 0.2

            scored_ears.append({
                **ear_info,
                'score': score
            })

        # เรียงตามคะแนน
        scored_ears.sort(key=lambda x: x['score'], reverse=True)

        # เลือก top N
        return scored_ears[:num_select]

    def process_all_videos(
        self,
        video_configs: List[Dict],
        extraction_method: str = "time_interval",
        interval_seconds: float = 2.0
    ) -> List[Dict]:
        """
        ประมวลผลวิดีโอทั้งหมด

        Args:
            video_configs: List of video configurations
                [
                    {
                        'path': 'path/to/video.mp4',
                        'name': 'ชื่อช้าง',
                        'metadata': {...}
                    },
                    ...
                ]
            extraction_method: วิธีการแยก frames
            interval_seconds: ช่วงเวลาแยก frames

        Returns:
            List of processing results
        """
        print("\n" + "🐘" * 35)
        print("ระบบประมวลผลวิดีโอช้างทั้งหมด")
        print("🐘" * 35)

        results = []

        for i, config in enumerate(video_configs, 1):
            print(f"\n[{i}/{len(video_configs)}] กำลังประมวลผล: {config['name']}")

            result = self.process_video(
                video_path=config['path'],
                elephant_name=config['name'],
                metadata=config.get('metadata'),
                extraction_method=extraction_method,
                interval_seconds=interval_seconds
            )

            results.append(result)

            # พัก 1 วินาทีระหว่างวิดีโอ
            import time
            time.sleep(1)

        # สรุปผลลัพธ์
        print("\n" + "=" * 70)
        print("📊 สรุปผลการประมวลผล")
        print("=" * 70)

        success_count = sum(1 for r in results if r.get('success'))
        print(f"\nประมวลผลสำเร็จ: {success_count}/{len(results)} ตัว\n")

        for result in results:
            if result.get('success'):
                print(f"✅ {result['name']}")
                print(f"   ID: {result['elephant_id']}")
                print(f"   Frames: {result['frames_processed']}")
                print(f"   Ears: {result['good_ears_found']}")
            else:
                name = result.get('name', 'Unknown')
                error = result.get('error', 'Unknown error')
                print(f"❌ {name}")
                print(f"   Error: {error}")
            print()

        # แสดงฐานข้อมูล
        print("=" * 70)
        print("📚 ฐานข้อมูลช้างปัจจุบัน")
        print("=" * 70)

        elephants = self.identifier.list_elephants()
        print(f"\nจำนวนช้างทั้งหมด: {len(elephants)} ตัว\n")

        for elephant in elephants:
            print(f"🐘 {elephant['name']} (ID: {elephant['id']})")
            if elephant.get('metadata'):
                for key, value in elephant['metadata'].items():
                    print(f"   {key}: {value}")
            print()

        return results


def main():
    """
    Main function
    """
    print("\n" + "🐘" * 35)
    print("ระบบประมวลผลวิดีโอช้างและสร้างฐานข้อมูล")
    print("🐘" * 35)

    # กำหนดค่าวิดีโอช้างแต่ละตัว
    video_configs = [
        {
            'path': 'น้ำฝน.mp4',  # แก้ไข path ตามจริง
            'name': 'น้ำฝน',
            'metadata': {
                'sex': 'female',
                'location': 'Unknown',
                'notes': 'Processed from video'
            }
        },
        {
            'path': 'รัศมี.mp4',  # แก้ไข path ตามจริง
            'name': 'รัศมี',
            'metadata': {
                'sex': 'female',
                'location': 'Unknown',
                'notes': 'Processed from video'
            }
        },
        {
            'path': 'ไอโกะ.mp4',  # แก้ไข path ตามจริง
            'name': 'ไอโกะ',
            'metadata': {
                'sex': 'Unknown',
                'location': 'Unknown',
                'notes': 'Processed from video'
            }
        }
    ]

    # ตรวจสอบว่ามีไฟล์วิดีโอหรือไม่
    print("\n🔍 ตรวจสอบไฟล์วิดีโอ...")
    missing_files = []
    for config in video_configs:
        if os.path.exists(config['path']):
            print(f"  ✓ {config['path']}")
        else:
            print(f"  ✗ {config['path']} - ไม่พบไฟล์")
            missing_files.append(config['path'])

    if missing_files:
        print("\n⚠️  กรุณาวางไฟล์วิดีโอในโฟลเดอร์เดียวกับโค้ด:")
        for f in missing_files:
            print(f"  - {f}")
        print("\nหรือแก้ไข 'path' ใน video_configs ให้ตรงกับตำแหน่งจริง")
        return

    # ถามการตั้งค่า
    print("\n" + "=" * 70)
    print("⚙️  การตั้งค่า")
    print("=" * 70)

    print("\nวิธีการแยก frames:")
    print("1. Time Interval - แยกทุกๆ N วินาที (แนะนำ)")
    print("2. Scene Change - แยกเมื่อฉากเปลี่ยน")
    print("3. Every N Frames - แยกทุกๆ N frames")

    method_choice = input("\nเลือก (1-3) [1]: ").strip() or "1"

    methods = {
        "1": "time_interval",
        "2": "scene_change",
        "3": "every_n"
    }
    extraction_method = methods.get(method_choice, "time_interval")

    interval = input("ช่วงเวลาระหว่างการแยก frames (วินาที) [2.0]: ").strip() or "2.0"
    interval_seconds = float(interval)

    # สร้าง processor
    processor = ElephantVideoProcessor(database_path="elephant_database")

    # ประมวลผลทุกวิดีโอ
    results = processor.process_all_videos(
        video_configs=video_configs,
        extraction_method=extraction_method,
        interval_seconds=interval_seconds
    )

    print("\n✅ เสร็จสมบูรณ์!")
    print("\nไฟล์ที่สร้าง:")
    print("  - elephant_database/ - ฐานข้อมูลช้าง")
    print("  - temp_frames/ - frames ที่แยกจากวิดีโอ")


if __name__ == "__main__":
    main()
