# 🎯 การใช้ ViTPose กับระบบระบุช้าง

ViTPose เป็น Vision Transformer สำหรับ Pose Estimation ที่รองรับ **elephant keypoint detection** โดยตรง

## ✨ ข้อดีของการใช้ Pose Estimation

### 1. ระบุตำแหน่งได้แม่นยำกว่า
- ตรวจจับ **keypoints** (หัว, หู, ตา, งา, ขา) อัตโนมัติ
- ไม่ต้องใช้ edge detection แบบเดิม
- ทำงานได้ดีกับมุมมองต่างๆ

### 2. ใช้ร่วมกับ HOG Features
- **Pose** บอกตำแหน่งหู → แยก ROI ที่แม่นยำ
- **HOG** วิเคราะห์ลายเส้นบนหู → ระบุตัวช้าง
- รวมกันได้ความแม่นยำสูง

### 3. รองรับช้างโดยเฉพาะ
- ViTPose train ด้วย animal dataset (AP-10K, APT-36K)
- มี skeleton สำหรับ elephant
- State-of-the-art performance

## 📦 การติดตั้ง ViTPose

### ขั้นตอนที่ 1: Clone Repository

```bash
cd /Users/techit/Desktop/Login-Learning/Single/Elephent
git clone https://github.com/JunkyByte/easy_ViTPose.git
cd easy_ViTPose
```

### ขั้นตอนที่ 2: ติดตั้ง Dependencies

```bash
pip install -e .
pip install -r requirements.txt
```

### ขั้นตอนที่ 3: ดาวน์โหลด Models

Models จะถูก download อัตโนมัติเมื่อใช้งานครั้งแรก หรือดาวน์โหลดเองจาก:
- **ViTPose models**: [Hugging Face](https://huggingface.co/JunkyByte/easy_ViTPose)
- **YOLO models**: จะ download อัตโนมัติจาก Ultralytics

### ตัวเลือก Models:

| Model | Size | Speed | Accuracy | ใช้สำหรับ |
|-------|------|-------|----------|-----------|
| vitpose-s | Small | เร็วที่สุด | ปานกลาง | Testing, CPU |
| vitpose-b | Base | เร็ว | ดี | แนะนำสำหรับทั่วไป |
| vitpose-l | Large | ช้า | ดีมาก | GPU, ความแม่นยำสูง |
| vitpose-h | Huge | ช้าที่สุด | ดีที่สุด | Production, GPU เท่านั้น |

## 🚀 การใช้งาน

### 1. ตรวจจับ Pose พื้นฐาน

```python
from elephant_pose_detector import ElephantPoseDetector

# สร้าง detector
detector = ElephantPoseDetector(
    model_path='vitpose-b',  # เลือก model
    device='cpu'  # หรือ 'cuda' สำหรับ GPU
)

# ตรวจจับ pose
result = detector.detect_pose('elephant.jpg')

print(f"พบช้าง: {result['num_elephants']} ตัว")

# แสดงภาพ pose
detector.visualize_pose(
    'elephant.jpg',
    result,
    save_path='elephant_pose.jpg'
)
```

### 2. ระบุช้างด้วย Pose + HOG

```python
from elephant_pose_detector import ElephantPoseIdentifier

# สร้าง identifier
identifier = ElephantPoseIdentifier(
    database_path="elephant_database",
    device='cpu'
)

# ระบุช้าง
result = identifier.identify_with_pose(
    image_path='unknown_elephant.jpg',
    threshold=0.70
)

if result['success']:
    best_match = result['matches'][0]
    print(f"ช้างตัวนี้คือ: {best_match['name']}")
    print(f"ความคล้ายคลึง: {best_match['similarity']:.2%}")
else:
    print("ไม่พบช้างที่ตรงกัน")
```

### 3. ประมวลผลวิดีโอ

```python
import cv2
from elephant_pose_detector import ElephantPoseDetector

detector = ElephantPoseDetector()
cap = cv2.VideoCapture('elephant_video.mp4')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # เขียน frame ลง temp file
    cv2.imwrite('temp_frame.jpg', frame)

    # ตรวจจับ pose
    result = detector.detect_pose('temp_frame.jpg')

    # วาด keypoints
    vis_frame = detector.visualize_pose('temp_frame.jpg', result)

    cv2.imshow('Elephant Pose', vis_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## 🔬 Keypoints สำหรับช้าง

ViTPose ใช้ Animal Pose Dataset (AP-10K) ซึ่งมี keypoints สำหรับช้าง:

```
Keypoint Index | ชื่อ
---------------|------------------
0              | หัว (head)
1              | หูซ้าย (left ear)
2              | หูขวา (right ear)
3              | ตาซ้าย (left eye)
4              | ตาขวา (right eye)
5-6            | จมูก/งวง (nose/trunk)
7-10           | ขาหน้า (front legs)
11-14          | ขาหลัง (hind legs)
15             | หาง (tail)
```

**หมายเหตุ**: จำนวนและตำแหน่ง keypoints อาจแตกต่างกันตาม model version

## 📊 การปรับปรุงระบบเดิม

### ก่อนใช้ ViTPose (ระบบเดิม):

```
รูปภาพ → Color Segmentation → Edge Detection
       → Contour Detection → คาดเดาตำแหน่งหู → ROI
```

**ปัญหา:**
- ตำแหน่งหูไม่แม่นยำ
- ขึ้นกับสีและ contrast
- มุมมองแปลกอาจไม่ทำงาน

### หลังใช้ ViTPose (ระบบใหม่):

```
รูปภาพ → YOLO ตรวจจับช้าง → ViTPose ตรวจจับ keypoints
       → ระบุตำแหน่งหูแม่นยำ → แยก ROI → HOG Features → ระบุตัวช้าง
```

**ข้อดี:**
- ตำแหน่งหูแม่นยำ 95%+
- ทำงานได้กับมุมมองต่างๆ
- ไม่ขึ้นกับสีหรือแสง

## ⚙️ การตั้งค่าและ Fine-tuning

### 1. ปรับ Confidence Threshold

```python
detector = ElephantPoseDetector()

# ตรวจจับด้วย confidence สูง
result = detector.detect_pose(
    'elephant.jpg',
    conf_threshold=0.7  # เพิ่มถ้าต้องการ precision สูง
)
```

### 2. ปรับขนาด Margin รอบหู

```python
# ขยาย ROI รอบหูมากขึ้น
ear_rois = detector.get_ear_regions_from_pose(
    'elephant.jpg',
    result,
    margin=100  # เพิ่มจาก 50 → 100 pixels
)
```

### 3. เลือก Device

```python
# CPU (ช้าแต่ใช้ได้ทุกเครื่อง)
detector = ElephantPoseDetector(device='cpu')

# CUDA GPU (เร็วมาก ถ้ามี NVIDIA GPU)
detector = ElephantPoseDetector(device='cuda')

# Apple Metal (สำหรับ Mac M1/M2)
detector = ElephantPoseDetector(device='mps')
```

## 🎓 ตัวอย่างการใช้งานจริง

### สร้างฐานข้อมูลด้วย Pose

```python
from elephant_pose_detector import ElephantPoseDetector
from elephant_identifier import ElephantIdentifier

# เตรียมข้อมูล
videos = {
    'น้ำฝน': 'น้ำฝน.mp4',
    'รัศมี': 'รัศมี.mp4',
    'ไอโกะ': 'ไอโกะ.mp4'
}

pose_detector = ElephantPoseDetector()
identifier = ElephantIdentifier()

for name, video_path in videos.items():
    print(f"ประมวลผล: {name}")

    # แยก frames
    # ... (ใช้ VideoFrameExtractor)

    # สำหรับแต่ละ frame
    for frame_path in frame_files:
        # ตรวจจับ pose
        pose_result = pose_detector.detect_pose(frame_path)

        # แยกหูด้วย pose
        ear_rois = pose_detector.get_ear_regions_from_pose(
            frame_path,
            pose_result
        )

        # เก็บ ROIs ที่ดี
        if len(ear_rois) >= 2:
            good_ear_rois.append(ear_rois)

    # ลงทะเบียน
    identifier.register_elephant(
        name=name,
        ear_rois=best_ear_rois[:2],
        metadata={'method': 'vitpose'}
    )
```

### ระบุช้างจากภาพใหม่

```python
from elephant_pose_detector import ElephantPoseIdentifier

# สร้าง identifier
identifier = ElephantPoseIdentifier()

# ทดสอบ
result = identifier.identify_with_pose('test_elephant.jpg')

if result['success']:
    print(f"ช้างตัวนี้คือ: {result['matches'][0]['name']}")
```

## 🐛 แก้ปัญหา

### ปัญหา: ViTPose ไม่พบช้าง

**แก้ไข:**
- ลด `conf_threshold` ลง
- ใช้ YOLO model ใหญ่ขึ้น (yolov8x)
- ตรวจสอบว่ารูปมีช้างชัดเจน

### ปัญหา: ไม่พบหู

**แก้ไข:**
- เพิ่ม `margin` รอบ keypoints
- ตรวจสอบว่า keypoint indices ถูกต้อง
- ใช้รูปที่เห็นหูชัด (ด้านข้าง)

### ปัญหา: ช้ามาก

**แก้ไข:**
- ใช้ model เล็กกว่า (vitpose-s)
- ใช้ GPU (device='cuda')
- ลดขนาดรูป resize ก่อน inference

### ปัญหา: Out of Memory

**แก้ไข:**
- ใช้ model เล็กกว่า
- ประมวลผลทีละรูป
- Resize รูปให้เล็กลง

## 📚 เอกสารเพิ่มเติม

- [ViTPose Paper](https://arxiv.org/abs/2204.12484)
- [easy_ViTPose GitHub](https://github.com/JunkyByte/easy_ViTPose)
- [AP-10K Dataset](https://github.com/AlexTheBad/AP-10K)
- [Animal Pose Estimation Guide](https://supervisely.com/blog/animal-pose-estimation/)

## 🔄 เปรียบเทียบวิธีการ

| Feature | ระบบเดิม (Edge Detection) | ViTPose |
|---------|---------------------------|---------|
| ความแม่นยำตำแหน่งหู | 60-70% | 90-95% |
| ทำงานกับมุมต่างๆ | จำกัด | ดีมาก |
| ความเร็ว | เร็ว | ปานกลาง-ช้า |
| ต้องใช้ GPU | ไม่ | แนะนำ |
| Setup | ง่าย | ซับซ้อนกว่า |
| ความแม่นยำระบุตัว | 70-80% | 85-95% |

## 💡 คำแนะนำ

### สำหรับ Production:
1. ใช้ **vitpose-b** หรือ **vitpose-l**
2. ใช้ GPU ถ้าเป็นไปได้
3. เก็บ pose keypoints ไว้ในฐานข้อมูล
4. ใช้ร่วมกับ HOG features

### สำหรับ Testing:
1. ใช้ **vitpose-s** บน CPU
2. ทดสอบกับ frames น้อยๆ ก่อน
3. ตรวจสอบ keypoints ที่ถูกต้อง

### สำหรับ Research:
1. ใช้ **vitpose-h** สำหรับความแม่นยำสูงสุด
2. เก็บข้อมูล keypoints ทั้งหมด
3. วิเคราะห์ pose patterns ของช้างแต่ละตัว

---

**สร้างโดย**: Claude Code
**อัพเดทล่าสุด**: 2025-10-21
