# 🐘 Elephant Identification System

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
elephant/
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

## 🌐 Web Application

### เริ่มต้นใช้งานเว็บแอป

```bash
# สร้าง virtual environment
python3 -m venv venv
source venv/bin/activate

# ติดตั้ง dependencies
pip install -r requirements.txt

# รันเว็บแอป
python webapp/app.py
```

เข้าใช้งานที่: **http://localhost:8000**

### คุณสมบัติเว็บแอป

- 🔍 **ระบุตัวช้าง**: อัพโหลดรูปภาพเพื่อระบุว่าเป็นช้างตัวไหน
- 📝 **ลงทะเบียนช้าง**: เพิ่มช้างตัวใหม่เข้าสู่ระบบ
- 📚 **ฐานข้อมูลช้าง**: ดูรายชื่อช้างทั้งหมด
- 🧪 **ทดสอบระบบ**: ประเมินความแม่นยำแบบ batch พร้อมให้คะแนนตาม M1-M4

### คะแนนการประเมินผล (Max 500 คะแนน)

- **M1**: ระบุช้างถูกต้อง (10 × 30 = 300 คะแนน)
- **M2**: ความแม่นยำโดยรวม (100 คะแนน)
- **M3**: เวลาประมวลผล (10 × 5 = 50 คะแนน)
- **M4**: ตรวจจับช้างที่ไม่รู้จัก (50 คะแนน)

## 📚 เอกสาร

- [คู่มือการใช้งานระบบช้าง](docs/README_ELEPHANT.md)
- [คู่มือ ViTPose](docs/README_VITPOSE.md)
- [คู่มือเว็บแอปพลิเคชัน](docs/README_WEBAPP.md)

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
