#!/usr/bin/env python3
"""
สคริปต์สำหรับจัดระเบียบและทำความสะอาดโปรเจค
- ลบไฟล์ชั่วคราวและไฟล์ทดสอบ
- ย้ายไฟล์ไปโฟลเดอร์ที่เหมาะสม
- จัดโครงสร้างโปรเจค
"""

import os
import shutil
from pathlib import Path


def cleanup_project():
    """ทำความสะอาดและจัดระเบียบโปรเจค"""

    print("🧹 เริ่มทำความสะอาดโปรเจค...\n")

    # สร้างโครงสร้างโฟลเดอร์
    folders = {
        'core': 'โมดูลหลักของระบบ',
        'utils': 'ไฟล์เสริมและเครื่องมือ',
        'data': 'ข้อมูลและฐานข้อมูล',
        'data/videos': 'วิดีโอต้นฉบับ',
        'data/test_images': 'รูปภาพสำหรับทดสอบ',
        'output': 'ผลลัพธ์การประมวลผล',
        'output/temp': 'ไฟล์ชั่วคราว',
        'docs': 'เอกสารและคู่มือ',
    }

    print("📁 สร้างโครงสร้างโฟลเดอร์...")
    for folder, description in folders.items():
        Path(folder).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {folder}/ - {description}")

    # ไฟล์ที่ต้องลบ (ไฟล์ชั่วคราวและทดสอบ)
    files_to_delete = [
        'shelf_roi_detector.py',  # ไฟล์ demo เก่า (ไม่เกี่ยวกับช้าง)
        'shelf_detection_results.png',
        'shelves_detected.png',
        'elephant.jpg',  # ไฟล์ทดสอบ
        'elephant_detection_result.jpg',  # ผลลัพธ์ทดสอบ
        'roi_ear_1.jpg',
        'roi_elephant_body.jpg',
        'roi_tusk_1.jpg',
        'roi_tusk_2.jpg',
        'output_1_detection.jpg',
        'output_1_ear_1.jpg',
        'output_1_elephant_body.jpg',
        'output_2_hog_ear_1.jpg',
        'output_4_match_visualization.jpg',
    ]

    print("\n🗑️  ลบไฟล์ที่ไม่จำเป็น...")
    deleted_count = 0
    for file in files_to_delete:
        if os.path.exists(file):
            try:
                os.remove(file)
                print(f"  ✓ ลบ: {file}")
                deleted_count += 1
            except Exception as e:
                print(f"  ✗ ไม่สามารถลบ {file}: {e}")

    # ย้ายไฟล์ไปตำแหน่งที่เหมาะสม
    file_moves = {
        # Core modules
        'elephant_detector.py': 'core/',
        'elephant_hog_features.py': 'core/',
        'elephant_identifier.py': 'core/',
        'elephant_pose_detector.py': 'core/',

        # Utils
        'extract_frames_from_video.py': 'utils/',
        'process_elephant_videos.py': 'utils/',
        'test_identify_elephant.py': 'utils/',
        'demo_elephant_identification.py': 'utils/',

        # Data
        'elephant_database': 'data/',
        'temp_frames': 'output/temp/',

        # Videos
        'น้ำฝน.MP4': 'data/videos/',
        'รัศมี.MP4': 'data/videos/',
        'ไอโกะ.MP4': 'data/videos/',

        # Test results
        'test_result_รัศมี_000007.jpg': 'output/',

        # Docs
        'README.md': 'docs/',
        'README_ELEPHANT.md': 'docs/',
        'README_VITPOSE.md': 'docs/',
    }

    print("\n📦 ย้ายไฟล์ไปตำแหน่งที่เหมาะสม...")
    moved_count = 0
    for src, dst_dir in file_moves.items():
        if os.path.exists(src):
            try:
                # ถ้าเป็นโฟลเดอร์
                if os.path.isdir(src):
                    dst = os.path.join(dst_dir, os.path.basename(src))
                    if os.path.exists(dst):
                        shutil.rmtree(dst)
                    shutil.move(src, dst)
                else:
                    # ถ้าเป็นไฟล์
                    dst = os.path.join(dst_dir, os.path.basename(src))
                    shutil.move(src, dst)

                print(f"  ✓ ย้าย: {src} → {dst_dir}")
                moved_count += 1
            except Exception as e:
                print(f"  ✗ ไม่สามารถย้าย {src}: {e}")

    # ลบ __pycache__
    print("\n🧹 ลบ cache files...")
    for root, dirs, files in os.walk('.'):
        if '__pycache__' in dirs:
            cache_dir = os.path.join(root, '__pycache__')
            try:
                shutil.rmtree(cache_dir)
                print(f"  ✓ ลบ: {cache_dir}")
            except Exception as e:
                print(f"  ✗ ไม่สามารถลบ {cache_dir}: {e}")

    # สร้างไฟล์ __init__.py สำหรับ core modules
    print("\n📝 สร้าง __init__.py สำหรับ Python modules...")
    init_file = 'core/__init__.py'
    with open(init_file, 'w') as f:
        f.write('"""Core modules for Elephant Identification System"""\n')
    print(f"  ✓ สร้าง: {init_file}")

    # สร้าง .gitignore
    print("\n📝 สร้าง .gitignore...")
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.venv/
*.egg-info/
dist/
build/

# IDEs
.vscode/
.idea/
*.swp
*.swo
.DS_Store
.claude/

# Data files
*.mp4
*.MP4
*.mov
*.MOV
*.avi
*.AVI
data/videos/*.mp4
data/videos/*.MP4

# Output files
output/temp/*
!output/temp/.gitkeep
*.pkl
*.pth
*.onnx

# Large images
*.jpg
*.png
*.jpeg
!docs/*.png
!docs/*.jpg

# Databases
data/elephant_database/*.jpg
data/elephant_database/*.pkl

# Logs
*.log
"""

    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    print("  ✓ สร้าง: .gitignore")

    # สร้าง README.md ใหม่ที่ root
    print("\n📝 สร้าง README.md ใหม่...")
    readme_content = """# 🐘 Elephant Identification System

ระบบระบุตัวช้างด้วย Computer Vision และ Machine Learning

## 📋 คุณสมบัติ

- ✅ ตรวจจับและแยกส่วนช้าง (ตัว, หู, งา)
- ✅ สกัด HOG Features และลักษณะเด่นของหู
- ✅ ระบุช้างแต่ละตัวด้วย Cosine Similarity
- ✅ รองรับ Pose Estimation ด้วย ViTPose (Optional)
- ✅ ประมวลผลวิดีโอและแยก frames อัตโนมัติ
- ✅ ฐานข้อมูลช้างพร้อมข้อมูลเพิ่มเติม

## 🚀 Quick Start

### 1. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

### 2. ประมวลผลวิดีโอช้าง

```bash
python utils/process_elephant_videos.py
```

### 3. ทดสอบระบุช้าง

```bash
python utils/test_identify_elephant.py
```

## 📁 โครงสร้างโปรเจค

```
Elephent/
├── core/                    # โมดูลหลัก
│   ├── elephant_detector.py
│   ├── elephant_hog_features.py
│   ├── elephant_identifier.py
│   └── elephant_pose_detector.py
├── utils/                   # เครื่องมือเสริม
│   ├── extract_frames_from_video.py
│   ├── process_elephant_videos.py
│   ├── test_identify_elephant.py
│   └── demo_elephant_identification.py
├── data/                    # ข้อมูล
│   ├── videos/             # วิดีโอต้นฉบับ
│   ├── elephant_database/  # ฐานข้อมูลช้าง
│   └── test_images/        # รูปภาพทดสอบ
├── output/                  # ผลลัพธ์
│   └── temp/               # ไฟล์ชั่วคราว
├── docs/                    # เอกสาร
│   ├── README_ELEPHANT.md
│   └── README_VITPOSE.md
└── requirements.txt

```

## 📚 เอกสาร

- [คู่มือการใช้งานระบบช้าง](docs/README_ELEPHANT.md)
- [คู่มือ ViTPose](docs/README_VITPOSE.md)

## 🎯 ตัวอย่างการใช้งาน

### ลงทะเบียนช้าง

```python
from core.elephant_identifier import ElephantIdentifier
import cv2

identifier = ElephantIdentifier()

left_ear = cv2.imread("ear_left.jpg")
right_ear = cv2.imread("ear_right.jpg")

elephant_id = identifier.register_elephant(
    name="พลาย",
    ear_rois=[left_ear, right_ear],
    metadata={'age': 15, 'sex': 'male'}
)
```

### ระบุช้าง

```python
test_ear = cv2.imread("unknown_ear.jpg")
matches = identifier.identify_elephant(ear_rois=[test_ear])

if matches:
    print(f"ช้างตัวนี้คือ: {matches[0]['name']}")
```

## 🔬 เทคโนโลยี

- **OpenCV**: Image processing
- **HOG**: Feature extraction
- **Cosine Similarity**: Matching
- **ViTPose**: Pose estimation (Optional)

## 📄 License

สร้างเพื่อการศึกษาและอนุรักษ์ช้าง

---

**สร้างด้วย ❤️ เพื่อช้างไทย**
"""

    with open('README.md', 'w', encoding='utf-8') as f:
        f.write(readme_content)
    print("  ✓ สร้าง: README.md")

    # สร้าง .gitkeep ในโฟลเดอร์ว่าง
    print("\n📝 สร้าง .gitkeep ในโฟลเดอร์ว่าง...")
    gitkeep_folders = [
        'output/temp',
        'data/test_images',
    ]

    for folder in gitkeep_folders:
        gitkeep_path = os.path.join(folder, '.gitkeep')
        Path(gitkeep_path).touch()
        print(f"  ✓ สร้าง: {gitkeep_path}")

    # สรุปผลลัพธ์
    print("\n" + "=" * 70)
    print("✅ ทำความสะอาดเสร็จสิ้น!")
    print("=" * 70)
    print(f"\n📊 สรุป:")
    print(f"  - ลบไฟล์: {deleted_count} ไฟล์")
    print(f"  - ย้ายไฟล์: {moved_count} ไฟล์/โฟลเดอร์")
    print(f"  - สร้างโฟลเดอร์: {len(folders)} โฟลเดอร์")

    print("\n📁 โครงสร้างใหม่:")
    print("  ├── core/          - โมดูลหลัก")
    print("  ├── utils/         - เครื่องมือเสริม")
    print("  ├── data/          - ข้อมูลและฐานข้อมูล")
    print("  ├── output/        - ผลลัพธ์")
    print("  └── docs/          - เอกสาร")

    print("\n💡 ขั้นตอนต่อไป:")
    print("  1. ตรวจสอบไฟล์ในโฟลเดอร์ต่างๆ")
    print("  2. อัพเดท import paths ในโค้ด (ถ้าจำเป็น)")
    print("  3. ทดสอบระบบอีกครั้ง")


if __name__ == "__main__":
    import sys

    print("\n" + "🐘" * 35)
    print("Elephant Project Cleanup Script")
    print("🐘" * 35)

    print("\n⚠️  สคริปต์นี้จะ:")
    print("  - ลบไฟล์ชั่วคราวและไฟล์ทดสอบ")
    print("  - ย้ายไฟล์ไปโฟลเดอร์ที่เหมาะสม")
    print("  - จัดโครงสร้างโปรเจคใหม่")

    # Auto run without confirmation
    cleanup_project()
