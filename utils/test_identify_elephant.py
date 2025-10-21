#!/usr/bin/env python3
"""
ทดสอบระบบระบุตัวช้าง
- รับรูปภาพหรือวิดีโอ
- ตรวจจับและแยกหูช้าง
- ระบุว่าเป็นช้างตัวไหนในฐานข้อมูล
"""

import cv2
import os
import numpy as np
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.elephant_detector import ElephantDetector
from core.elephant_identifier import ElephantIdentifier


class ElephantTester:
    """
    ระบบทดสอบการระบุช้าง
    """

    def __init__(self, database_path: str = "elephant_database"):
        """
        Initialize tester

        Args:
            database_path: Path to elephant database
        """
        self.identifier = ElephantIdentifier(database_path=database_path)

        # แสดงช้างที่มีในฐานข้อมูล
        elephants = self.identifier.list_elephants()
        print("\n" + "=" * 70)
        print("📚 ช้างในฐานข้อมูล")
        print("=" * 70)
        print(f"\nจำนวนช้างทั้งหมด: {len(elephants)} ตัว\n")

        for i, elephant in enumerate(elephants, 1):
            print(f"{i}. {elephant['name']} (ID: {elephant['id']})")
            if elephant.get('metadata'):
                sex = elephant['metadata'].get('sex', 'Unknown')
                location = elephant['metadata'].get('location', 'Unknown')
                print(f"   เพศ: {sex}, สถานที่: {location}")
        print()

    def test_single_image(
        self,
        image_path: str,
        threshold: float = 0.70,
        show_visualization: bool = True,
        save_result: bool = True
    ) -> Optional[Dict]:
        """
        ทดสอบระบุช้างจากรูปภาพ 1 รูป

        Args:
            image_path: Path to test image
            threshold: ความคล้ายคลึงขั้นต่ำ (0-1)
            show_visualization: แสดงภาพผลลัพธ์
            save_result: บันทึกผลลัพธ์

        Returns:
            ผลการระบุ
        """
        print("\n" + "=" * 70)
        print(f"🔍 ทดสอบระบุช้างจาก: {os.path.basename(image_path)}")
        print("=" * 70)

        if not os.path.exists(image_path):
            print(f"❌ ไม่พบไฟล์: {image_path}")
            return None

        try:
            # Step 1: ตรวจจับช้างและหู
            print("\n📸 กำลังตรวจจับช้างและหู...")
            detector = ElephantDetector(image_path)
            features = detector.detect_all_features()

            if not features['elephant_body']:
                print("❌ ไม่พบช้างในภาพ")
                return None

            if len(features['ears']) == 0:
                print("❌ ไม่พบหูช้างในภาพ")
                return None

            print(f"✓ พบช้าง: {len(features['ears'])} หู")

            # แยก ROIs
            rois = detector.extract_rois(features)

            # Step 2: ระบุตัวช้าง
            print(f"\n🔎 กำลังระบุตัวช้าง (threshold: {threshold:.0%})...")
            matches = self.identifier.identify_elephant(
                ear_rois=rois['ears'],
                threshold=threshold
            )

            # Step 3: แสดงผลลัพธ์
            if matches:
                print(f"\n✅ พบช้างที่ตรงกัน: {len(matches)} ตัว\n")

                for i, match in enumerate(matches, 1):
                    print(f"อันดับ {i}:")
                    print(f"  🐘 ชื่อ: {match['name']}")
                    print(f"  🆔 ID: {match['id']}")
                    print(f"  📊 ความคล้ายคลึง: {match['similarity']:.2%}")

                    if match.get('metadata'):
                        metadata = match['metadata']
                        if metadata.get('sex'):
                            print(f"  ⚧  เพศ: {metadata['sex']}")
                        if metadata.get('location'):
                            print(f"  📍 สถานที่: {metadata['location']}")
                    print()

                best_match = matches[0]

                # Visualize
                if show_visualization or save_result:
                    vis_image = self._create_result_visualization(
                        detector,
                        features,
                        rois,
                        matches
                    )

                    if save_result:
                        output_path = f"test_result_{os.path.basename(image_path)}"
                        cv2.imwrite(output_path, vis_image)
                        print(f"💾 บันทึกผลลัพธ์: {output_path}")

                    if show_visualization:
                        self._show_image(vis_image, "Elephant Identification Result")

                return {
                    'success': True,
                    'image_path': image_path,
                    'matches': matches,
                    'best_match': best_match,
                    'num_ears_detected': len(rois['ears'])
                }

            else:
                print("❌ ไม่พบช้างที่ตรงกันในฐานข้อมูล")
                print(f"   ลอง:")
                print(f"   - ลด threshold (ปัจจุบัน: {threshold:.2%})")
                print(f"   - ใช้รูปที่ชัดเจนกว่า")
                print(f"   - ตรวจสอบว่าช้างตัวนี้มีในฐานข้อมูลหรือไม่")

                return {
                    'success': False,
                    'image_path': image_path,
                    'matches': [],
                    'num_ears_detected': len(rois['ears'])
                }

        except Exception as e:
            print(f"❌ เกิดข้อผิดพลาด: {e}")
            import traceback
            traceback.print_exc()
            return None

    def test_multiple_images(
        self,
        image_paths: List[str],
        threshold: float = 0.70
    ) -> List[Dict]:
        """
        ทดสอบระบุช้างจากหลายรูป

        Args:
            image_paths: List of image paths
            threshold: ความคล้ายคลึงขั้นต่ำ

        Returns:
            List of results
        """
        print("\n" + "🐘" * 35)
        print(f"ทดสอบระบุช้างจากหลายรูป ({len(image_paths)} รูป)")
        print("🐘" * 35)

        results = []

        for i, image_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}]")
            result = self.test_single_image(
                image_path=image_path,
                threshold=threshold,
                show_visualization=False,
                save_result=True
            )
            results.append(result)

        # สรุปผลลัพธ์
        self._print_summary(results)

        return results

    def test_from_video(
        self,
        video_path: str,
        num_samples: int = 10,
        threshold: float = 0.70
    ) -> Dict:
        """
        ทดสอบระบุช้างจากวิดีโอ

        Args:
            video_path: Path to video
            num_samples: จำนวน frames ที่จะสุ่มทดสอบ
            threshold: ความคล้ายคลึงขั้นต่ำ

        Returns:
            ผลการทดสอบ
        """
        print("\n" + "=" * 70)
        print(f"🎬 ทดสอบระบุช้างจากวิดีโอ: {os.path.basename(video_path)}")
        print("=" * 70)

        if not os.path.exists(video_path):
            print(f"❌ ไม่พบไฟล์: {video_path}")
            return None

        # แยก frames จากวิดีโอ
        from extract_frames_from_video import VideoFrameExtractor

        temp_dir = "temp_test_frames"
        os.makedirs(temp_dir, exist_ok=True)

        print(f"\n📹 กำลังแยก {num_samples} frames จากวิดีโอ...")

        try:
            from utils.extract_frames_from_video import VideoFrameExtractor
            extractor = VideoFrameExtractor(video_path)

            # คำนวณ interval
            interval = max(1, extractor.total_frames // num_samples)

            extractor.extract_every_n_frames(
                n=interval,
                output_dir=temp_dir,
                prefix="test"
            )

            # หา frames ที่แยกได้
            frame_files = sorted([
                os.path.join(temp_dir, f)
                for f in os.listdir(temp_dir)
                if f.endswith('.jpg')
            ])

            if not frame_files:
                print("❌ ไม่สามารถแยก frames ได้")
                return None

            # จำกัดจำนวน
            frame_files = frame_files[:num_samples]

            print(f"✓ แยกได้ {len(frame_files)} frames")

            # ทดสอบแต่ละ frame
            print(f"\n🔍 กำลังทดสอบระบุช้างจากแต่ละ frame...")

            all_matches = {}  # {elephant_id: [similarities]}
            successful_tests = 0

            for i, frame_path in enumerate(frame_files, 1):
                print(f"\n[{i}/{len(frame_files)}] {os.path.basename(frame_path)}")

                result = self.test_single_image(
                    image_path=frame_path,
                    threshold=threshold,
                    show_visualization=False,
                    save_result=False
                )

                if result and result.get('success'):
                    successful_tests += 1

                    for match in result['matches']:
                        elephant_id = match['id']
                        similarity = match['similarity']

                        if elephant_id not in all_matches:
                            all_matches[elephant_id] = []
                        all_matches[elephant_id].append(similarity)

            # สรุปผลลัพธ์
            print("\n" + "=" * 70)
            print("📊 สรุปผลการทดสอบจากวิดีโอ")
            print("=" * 70)

            print(f"\nFrames ที่ทดสอบ: {len(frame_files)}")
            print(f"ระบุช้างสำเร็จ: {successful_tests} frames")

            if all_matches:
                print(f"\n🐘 ช้างที่พบในวิดีโอ:\n")

                # เรียงตามจำนวนครั้งที่พบ
                sorted_matches = sorted(
                    all_matches.items(),
                    key=lambda x: len(x[1]),
                    reverse=True
                )

                for elephant_id, similarities in sorted_matches:
                    elephant_info = self.identifier.get_elephant_info(elephant_id)
                    name = elephant_info['name'] if elephant_info else elephant_id

                    avg_similarity = np.mean(similarities)
                    max_similarity = np.max(similarities)
                    count = len(similarities)
                    percentage = (count / len(frame_files)) * 100

                    print(f"  {name} (ID: {elephant_id})")
                    print(f"    พบ: {count}/{len(frame_files)} frames ({percentage:.1f}%)")
                    print(f"    ความคล้ายคลึงเฉลี่ย: {avg_similarity:.2%}")
                    print(f"    ความคล้ายคลึงสูงสุด: {max_similarity:.2%}")
                    print()

                # ตัดสินใจว่าเป็นช้างตัวไหน
                best_match_id = sorted_matches[0][0]
                best_match_count = len(sorted_matches[0][1])

                if best_match_count >= len(frame_files) * 0.3:  # พบอย่างน้อย 30%
                    elephant_info = self.identifier.get_elephant_info(best_match_id)
                    print(f"✅ สรุป: วิดีโอนี้น่าจะเป็นช้าง '{elephant_info['name']}'")
                else:
                    print("⚠️  สรุป: ไม่สามารถระบุช้างได้อย่างแน่ชัด")

            else:
                print("\n❌ ไม่พบช้างที่ตรงกันในฐานข้อมูล")

            return {
                'video_path': video_path,
                'frames_tested': len(frame_files),
                'successful_tests': successful_tests,
                'matches': all_matches
            }

        except Exception as e:
            print(f"❌ เกิดข้อผิดพลาด: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _create_result_visualization(
        self,
        detector: ElephantDetector,
        features: Dict,
        rois: Dict,
        matches: List[Dict]
    ) -> np.ndarray:
        """
        สร้างภาพแสดงผลลัพธ์

        Args:
            detector: ElephantDetector instance
            features: Detection features
            rois: ROIs
            matches: Match results

        Returns:
            Visualization image
        """
        # แสดงภาพต้นฉบับพร้อม detection boxes
        result = detector.visualize_detections(features)

        # เพิ่มข้อความผลลัพธ์
        best_match = matches[0]

        # พื้นหลังสำหรับข้อความ
        h, w = result.shape[:2]
        overlay = result.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 120), (0, 0, 0), -1)
        result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)

        # ข้อความ
        y_pos = 40
        cv2.putText(result, f"Identified: {best_match['name']}",
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        y_pos += 40
        cv2.putText(result, f"ID: {best_match['id']}",
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        y_pos += 35
        cv2.putText(result, f"Similarity: {best_match['similarity']:.1%}",
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        return result

    def _show_image(self, image: np.ndarray, title: str = "Image"):
        """แสดงภาพด้วย matplotlib"""
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(title, fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    def _print_summary(self, results: List[Dict]):
        """พิมพ์สรุปผลลัพธ์"""
        print("\n" + "=" * 70)
        print("📊 สรุปผลการทดสอบ")
        print("=" * 70)

        total = len(results)
        successful = sum(1 for r in results if r and r.get('success'))

        print(f"\nทดสอบทั้งหมด: {total} รูป")
        print(f"ระบุช้างสำเร็จ: {successful} รูป ({successful/total*100:.1f}%)")
        print(f"ระบุไม่สำเร็จ: {total-successful} รูป\n")

        # นับว่าระบุเป็นช้างตัวไหนบ้าง
        elephant_counts = {}
        for result in results:
            if result and result.get('success'):
                best_match = result['best_match']
                name = best_match['name']
                if name not in elephant_counts:
                    elephant_counts[name] = 0
                elephant_counts[name] += 1

        if elephant_counts:
            print("ช้างที่ระบุได้:")
            for name, count in sorted(elephant_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"  - {name}: {count} รูป")


def main():
    """
    Main function
    """
    print("\n" + "🐘" * 35)
    print("ระบบทดสอบการระบุตัวช้าง")
    print("🐘" * 35)

    # สร้าง tester
    tester = ElephantTester(database_path="elephant_database")

    print("\n" + "=" * 70)
    print("⚙️  เลือกโหมดการทดสอบ")
    print("=" * 70)
    print("1. ทดสอบจากรูปภาพ 1 รูป")
    print("2. ทดสอบจากหลายรูป")
    print("3. ทดสอบจากวิดีโอ")
    print("4. ทดสอบด้วย frames ที่มีอยู่แล้ว")

    choice = input("\nเลือก (1-4): ").strip()

    if choice == "1":
        image_path = input("ใส่ path ของรูปภาพ: ").strip()
        threshold = input("Threshold (0.0-1.0) [0.70]: ").strip() or "0.70"

        tester.test_single_image(
            image_path=image_path,
            threshold=float(threshold),
            show_visualization=True,
            save_result=True
        )

    elif choice == "2":
        print("\nใส่ path ของรูปภาพ (แต่ละบรรทัด, enter เปล่าเพื่อเริ่ม):")
        image_paths = []
        while True:
            path = input("  ").strip()
            if not path:
                break
            image_paths.append(path)

        if image_paths:
            threshold = input("Threshold (0.0-1.0) [0.70]: ").strip() or "0.70"
            tester.test_multiple_images(image_paths, threshold=float(threshold))

    elif choice == "3":
        video_path = input("ใส่ path ของวิดีโอ: ").strip()
        num_samples = input("จำนวน frames ที่จะทดสอบ [10]: ").strip() or "10"
        threshold = input("Threshold (0.0-1.0) [0.70]: ").strip() or "0.70"

        tester.test_from_video(
            video_path=video_path,
            num_samples=int(num_samples),
            threshold=float(threshold)
        )

    elif choice == "4":
        print("\n📁 ทดสอบด้วย frames ที่มีอยู่แล้ว")
        print("\nเลือกช้าง:")
        print("1. น้ำฝน")
        print("2. รัศมี")
        print("3. ไอโกะ")

        elephant_choice = input("\nเลือก (1-3): ").strip()
        elephant_names = {"1": "น้ำฝน", "2": "รัศมี", "3": "ไอโกะ"}
        elephant_name = elephant_names.get(elephant_choice)

        if elephant_name:
            frames_dir = f"temp_frames/{elephant_name}"
            if os.path.exists(frames_dir):
                # สุ่มเลือก 5 frames
                all_frames = [
                    os.path.join(frames_dir, f)
                    for f in os.listdir(frames_dir)
                    if f.endswith('.jpg')
                ]

                import random
                test_frames = random.sample(all_frames, min(5, len(all_frames)))

                print(f"\nทดสอบด้วย {len(test_frames)} frames จาก {elephant_name}")
                tester.test_multiple_images(test_frames, threshold=0.70)
            else:
                print(f"❌ ไม่พบโฟลเดอร์: {frames_dir}")

    print("\n✅ เสร็จสมบูรณ์!")


if __name__ == "__main__":
    main()
