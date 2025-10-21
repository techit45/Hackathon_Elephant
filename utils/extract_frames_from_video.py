#!/usr/bin/env python3
"""
Video Frame Extractor
แยกภาพออกจาก Video แบบต่างๆ
- แยกทุก N frames
- แยกตาม FPS ที่กำหนด
- แยกเฉพาะเมื่อมีการเปลี่ยนแปลงของภาพ
- แยกเฉพาะช่วงเวลาที่กำหนด
"""

import cv2
import os
import numpy as np
from typing import Optional, Tuple
from datetime import timedelta


class VideoFrameExtractor:
    """
    ระบบแยกภาพจาก Video
    """

    def __init__(self, video_path: str):
        """
        Initialize Video Frame Extractor

        Args:
            video_path: Path to video file
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # ข้อมูล video
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0

        print(f"📹 Video Information:")
        print(f"  Resolution: {self.width}x{self.height}")
        print(f"  FPS: {self.fps:.2f}")
        print(f"  Total Frames: {self.total_frames}")
        print(f"  Duration: {timedelta(seconds=int(self.duration))}")

    def __del__(self):
        """Release video capture"""
        if hasattr(self, 'cap'):
            self.cap.release()

    def extract_every_n_frames(
        self,
        n: int = 30,
        output_dir: str = "frames",
        prefix: str = "frame"
    ) -> int:
        """
        แยกภาพทุก N frames

        Args:
            n: แยกทุกๆ N frames (เช่น 30 = ทุก 1 วินาที ถ้า FPS=30)
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        os.makedirs(output_dir, exist_ok=True)

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to start
        frame_count = 0
        saved_count = 0

        print(f"\n🎬 แยกภาพทุก {n} frames...")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if frame_count % n == 0:
                filename = os.path.join(output_dir, f"{prefix}_{saved_count:06d}.jpg")
                cv2.imwrite(filename, frame)
                saved_count += 1

                if saved_count % 10 == 0:
                    print(f"  Saved: {saved_count} frames")

            frame_count += 1

        print(f"✓ แยกภาพเสร็จสิ้น: {saved_count} ภาพ")
        return saved_count

    def extract_by_fps(
        self,
        target_fps: float = 1.0,
        output_dir: str = "frames",
        prefix: str = "frame"
    ) -> int:
        """
        แยกภาพตาม FPS ที่กำหนด

        Args:
            target_fps: FPS ที่ต้องการ (เช่น 1.0 = 1 ภาพต่อวินาที)
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        os.makedirs(output_dir, exist_ok=True)

        # คำนวณว่าต้องแยกทุกๆ กี่ frames
        frame_interval = int(self.fps / target_fps)
        if frame_interval < 1:
            frame_interval = 1

        print(f"\n🎬 แยกภาพที่ {target_fps} FPS (ทุก {frame_interval} frames)...")

        return self.extract_every_n_frames(frame_interval, output_dir, prefix)

    def extract_by_time_interval(
        self,
        interval_seconds: float = 1.0,
        output_dir: str = "frames",
        prefix: str = "frame"
    ) -> int:
        """
        แยกภาพทุกๆ N วินาที

        Args:
            interval_seconds: ช่วงเวลา (วินาที)
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        frame_interval = int(self.fps * interval_seconds)
        if frame_interval < 1:
            frame_interval = 1

        print(f"\n🎬 แยกภาพทุก {interval_seconds} วินาที...")

        return self.extract_every_n_frames(frame_interval, output_dir, prefix)

    def extract_time_range(
        self,
        start_time: float = 0.0,
        end_time: Optional[float] = None,
        interval_seconds: float = 1.0,
        output_dir: str = "frames",
        prefix: str = "frame"
    ) -> int:
        """
        แยกภาพในช่วงเวลาที่กำหนด

        Args:
            start_time: เวลาเริ่มต้น (วินาที)
            end_time: เวลาสิ้นสุด (วินาที), None = จนจบ video
            interval_seconds: ช่วงเวลาระหว่างภาพ (วินาที)
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        os.makedirs(output_dir, exist_ok=True)

        if end_time is None:
            end_time = self.duration

        # Convert to frame numbers
        start_frame = int(start_time * self.fps)
        end_frame = int(end_time * self.fps)
        frame_interval = int(interval_seconds * self.fps)

        if frame_interval < 1:
            frame_interval = 1

        print(f"\n🎬 แยกภาพจาก {start_time}s ถึง {end_time}s (ทุก {interval_seconds}s)...")

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_count = start_frame
        saved_count = 0

        while frame_count <= end_frame:
            ret, frame = self.cap.read()
            if not ret:
                break

            if (frame_count - start_frame) % frame_interval == 0:
                timestamp = frame_count / self.fps
                filename = os.path.join(
                    output_dir,
                    f"{prefix}_{saved_count:06d}_t{timestamp:.2f}s.jpg"
                )
                cv2.imwrite(filename, frame)
                saved_count += 1

                if saved_count % 10 == 0:
                    print(f"  Saved: {saved_count} frames")

            frame_count += 1

        print(f"✓ แยกภาพเสร็จสิ้น: {saved_count} ภาพ")
        return saved_count

    def extract_with_scene_change(
        self,
        threshold: float = 30.0,
        min_interval_frames: int = 10,
        output_dir: str = "frames",
        prefix: str = "frame"
    ) -> int:
        """
        แยกภาพเมื่อมีการเปลี่ยนแปลงของฉาก (Scene Change Detection)

        Args:
            threshold: ความแตกต่างขั้นต่ำที่ถือว่าเป็น scene change (0-100)
            min_interval_frames: จำนวน frames ขั้นต่ำระหว่างการบันทึก
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        os.makedirs(output_dir, exist_ok=True)

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        print(f"\n🎬 แยกภาพตาม Scene Change (threshold={threshold})...")

        ret, prev_frame = self.cap.read()
        if not ret:
            return 0

        # บันทึก frame แรก
        filename = os.path.join(output_dir, f"{prefix}_000000.jpg")
        cv2.imwrite(filename, prev_frame)
        saved_count = 1

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        frame_count = 1
        frames_since_last_save = 0

        while True:
            ret, curr_frame = self.cap.read()
            if not ret:
                break

            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

            # คำนวณความแตกต่างระหว่าง frames
            diff = cv2.absdiff(prev_gray, curr_gray)
            mean_diff = np.mean(diff)

            # ถ้าความแตกต่างมากกว่า threshold และผ่านช่วง interval
            if mean_diff > threshold and frames_since_last_save >= min_interval_frames:
                timestamp = frame_count / self.fps
                filename = os.path.join(
                    output_dir,
                    f"{prefix}_{saved_count:06d}_diff{mean_diff:.1f}.jpg"
                )
                cv2.imwrite(filename, curr_frame)
                saved_count += 1
                frames_since_last_save = 0

                if saved_count % 10 == 0:
                    print(f"  Saved: {saved_count} frames (diff={mean_diff:.1f})")

            prev_gray = curr_gray
            frame_count += 1
            frames_since_last_save += 1

        print(f"✓ แยกภาพเสร็จสิ้น: {saved_count} ภาพ")
        return saved_count

    def extract_with_motion_detection(
        self,
        threshold: float = 25.0,
        min_motion_area: int = 500,
        output_dir: str = "frames",
        prefix: str = "frame"
    ) -> int:
        """
        แยกภาพเมื่อตรวจพบการเคลื่อนไหว (Motion Detection)

        Args:
            threshold: threshold สำหรับ motion detection
            min_motion_area: พื้นที่ขั้นต่ำของการเคลื่อนไหว (pixels)
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        os.makedirs(output_dir, exist_ok=True)

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        print(f"\n🎬 แยกภาพตาม Motion Detection...")

        # Background subtractor
        back_sub = cv2.createBackgroundSubtractorMOG2(detectShadows=False)

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Apply background subtraction
            fg_mask = back_sub.apply(frame)

            # Threshold
            _, thresh = cv2.threshold(fg_mask, threshold, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Check if motion detected
            motion_detected = False
            for contour in contours:
                if cv2.contourArea(contour) > min_motion_area:
                    motion_detected = True
                    break

            if motion_detected:
                timestamp = frame_count / self.fps
                filename = os.path.join(
                    output_dir,
                    f"{prefix}_{saved_count:06d}_t{timestamp:.2f}s.jpg"
                )
                cv2.imwrite(filename, frame)
                saved_count += 1

                if saved_count % 10 == 0:
                    print(f"  Saved: {saved_count} frames")

            frame_count += 1

        print(f"✓ แยกภาพเสร็จสิ้น: {saved_count} ภาพ")
        return saved_count

    def extract_keyframes_only(
        self,
        output_dir: str = "frames",
        prefix: str = "keyframe"
    ) -> int:
        """
        แยกเฉพาะ keyframes (I-frames) ของ video
        เหมาะสำหรับ video ที่ compress แล้ว

        Args:
            output_dir: โฟลเดอร์สำหรับเก็บภาพ
            prefix: คำนำหน้าชื่อไฟล์

        Returns:
            จำนวนภาพที่แยกได้
        """
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n🎬 แยกเฉพาะ Keyframes...")

        # Note: OpenCV ไม่มี API ตรงๆ สำหรับ keyframes
        # ใช้วิธี scene change แทน
        return self.extract_with_scene_change(
            threshold=25.0,
            min_interval_frames=30,
            output_dir=output_dir,
            prefix=prefix
        )

    def create_thumbnail_grid(
        self,
        grid_size: Tuple[int, int] = (4, 4),
        output_file: str = "thumbnail_grid.jpg"
    ):
        """
        สร้างตารางภาพรวม (thumbnail grid) จาก video

        Args:
            grid_size: ขนาดตาราง (rows, cols)
            output_file: ชื่อไฟล์ output
        """
        rows, cols = grid_size
        total_thumbs = rows * cols

        # คำนวณ frame positions
        frame_positions = np.linspace(0, self.total_frames - 1, total_thumbs, dtype=int)

        print(f"\n🖼️  สร้างตาราง {rows}x{cols} = {total_thumbs} ภาพ...")

        # ขนาด thumbnail
        thumb_width = self.width // 4
        thumb_height = self.height // 4

        # สร้าง canvas
        canvas_width = thumb_width * cols
        canvas_height = thumb_height * rows
        canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        for idx, frame_pos in enumerate(frame_positions):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
            ret, frame = self.cap.read()

            if not ret:
                continue

            # Resize to thumbnail
            thumb = cv2.resize(frame, (thumb_width, thumb_height))

            # Calculate position in grid
            row = idx // cols
            col = idx % cols

            # Place in canvas
            y = row * thumb_height
            x = col * thumb_width
            canvas[y:y+thumb_height, x:x+thumb_width] = thumb

            # Add timestamp
            timestamp = frame_pos / self.fps
            cv2.putText(
                canvas,
                f"{timestamp:.1f}s",
                (x + 5, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

        cv2.imwrite(output_file, canvas)
        print(f"✓ บันทึก: {output_file}")


def main():
    """
    Main function - ตัวอย่างการใช้งาน
    """
    print("=" * 60)
    print("Video Frame Extractor")
    print("=" * 60)

    # ใส่ path ของ video
    VIDEO_PATH = "video.mp4"  # เปลี่ยนเป็น path ของคุณ

    # ตรวจสอบว่ามีไฟล์หรือไม่
    if not os.path.exists(VIDEO_PATH):
        print(f"\n⚠️  ไม่พบไฟล์: {VIDEO_PATH}")
        print("\nโปรดแก้ไขค่า VIDEO_PATH ในโค้ด")
        print("\nตัวอย่างการใช้งาน:")
        print("  extractor = VideoFrameExtractor('path/to/video.mp4')")
        print("  extractor.extract_every_n_frames(n=30, output_dir='frames')")
        return

    try:
        # สร้าง extractor
        extractor = VideoFrameExtractor(VIDEO_PATH)

        print("\n" + "=" * 60)
        print("เลือกโหมดการแยกภาพ:")
        print("=" * 60)
        print("1. แยกทุก N frames")
        print("2. แยกตาม FPS")
        print("3. แยกทุก N วินาที")
        print("4. แยกตามช่วงเวลา")
        print("5. แยกตาม Scene Change")
        print("6. แยกตาม Motion Detection")
        print("7. สร้าง Thumbnail Grid")
        print("8. ทำทั้งหมด (Demo)")

        choice = input("\nเลือก (1-8): ").strip()

        if choice == "1":
            n = int(input("แยกทุกๆ กี่ frames? (เช่น 30): "))
            extractor.extract_every_n_frames(n=n, output_dir="frames_every_n")

        elif choice == "2":
            fps = float(input("FPS ที่ต้องการ? (เช่น 1.0): "))
            extractor.extract_by_fps(target_fps=fps, output_dir="frames_by_fps")

        elif choice == "3":
            seconds = float(input("แยกทุกๆ กี่วินาที? (เช่น 1.0): "))
            extractor.extract_by_time_interval(interval_seconds=seconds, output_dir="frames_by_time")

        elif choice == "4":
            start = float(input("เริ่มต้นที่ (วินาที): "))
            end = float(input("สิ้นสุดที่ (วินาที): "))
            interval = float(input("แยกทุกๆ (วินาที): "))
            extractor.extract_time_range(
                start_time=start,
                end_time=end,
                interval_seconds=interval,
                output_dir="frames_range"
            )

        elif choice == "5":
            threshold = float(input("Threshold (0-100, แนะนำ 30): ") or "30")
            extractor.extract_with_scene_change(threshold=threshold, output_dir="frames_scene")

        elif choice == "6":
            extractor.extract_with_motion_detection(output_dir="frames_motion")

        elif choice == "7":
            rows = int(input("จำนวนแถว (เช่น 4): ") or "4")
            cols = int(input("จำนวนคอลัมน์ (เช่น 4): ") or "4")
            extractor.create_thumbnail_grid(grid_size=(rows, cols))

        elif choice == "8":
            print("\n🎬 Demo Mode: ทำทุกอย่าง")
            extractor.extract_every_n_frames(n=30, output_dir="demo_frames_every30")
            extractor.extract_by_fps(target_fps=1.0, output_dir="demo_frames_1fps")
            extractor.extract_with_scene_change(threshold=30, output_dir="demo_frames_scene")
            extractor.create_thumbnail_grid(grid_size=(4, 4), output_file="demo_thumbnail.jpg")

        else:
            print("❌ ตัวเลือกไม่ถูกต้อง")

        print("\n✅ เสร็จสมบูรณ์!")

    except Exception as e:
        print(f"\n❌ เกิดข้อผิดพลาด: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
