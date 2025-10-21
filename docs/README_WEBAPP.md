# 🌐 คู่มือการใช้งานเว็บแอปพลิเคชัน

## การติดตั้งและรันเว็บแอป

### 1. สร้าง Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # สำหรับ macOS/Linux
# หรือ
venv\Scripts\activate  # สำหรับ Windows
```

### 2. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

### 3. รันเว็บแอป

```bash
python webapp/app.py
```

เว็บแอปจะรันที่: **http://localhost:8000**

API Documentation: **http://localhost:8000/docs**

## คุณสมบัติของเว็บแอป

### 🔍 ระบุตัวช้าง (Identify)
- อัพโหลดรูปภาพช้าง
- ระบบจะตรวจจับหูช้างและระบุว่าเป็นช้างตัวไหนในฐานข้อมูล
- แสดงผลความเชื่อมั่น (confidence score)
- แสดงภาพผลลัพธ์พร้อมกรอบหูที่ตรวจพบ

### 📝 ลงทะเบียนช้าง (Register)
- กรอกข้อมูลช้าง: ชื่อ, เพศ, อายุ, สถานที่, หมายเหตุ
- อัพโหลดรูปภาพช้าง (ต้องมีหูอย่างน้อย 2 ข้าง)
- ระบบจะสกัด HOG features จากหูและบันทึกลงฐานข้อมูล

### 📚 ฐานข้อมูลช้าง (Database)
- แสดงรายชื่อช้างทั้งหมดในระบบ
- ดูข้อมูลรายละเอียดของแต่ละตัว
- วันที่ลงทะเบียน

### 🧪 ทดสอบระบบ (Batch Testing)
- อัพโหลดรูปภาพหลายรูปพร้อมกัน
- ชื่อไฟล์รูปควรเป็น: `ชื่อช้าง_01.jpg`
- ระบบจะประเมินผลและให้คะแนนตาม 4 เกณฑ์:

#### เกณฑ์การให้คะแนน (Max 500 คะแนน)

**M1: Correct Identifications (300 คะแนน)**
- ระบุช้างถูกต้อง 1 ตัว = 30 คะแนน
- ระบุช้างได้ถูก 10 ตัว = 300 คะแนน

**M2: Accuracy (100 คะแนน)**
- ความแม่นยำโดยรวม (%)
- 100% = 100 คะแนน

**M3: Processing Time (50 คะแนน)**
- ประมวลผลได้ภายใน 2 วินาที/ภาพ = 5 คะแนน/ภาพ
- 10 ภาพ × 5 = 50 คะแนน

**M4: Unknown Detection (50 คะแนน)**
- สามารถตรวจจับช้างที่ไม่มีในฐานข้อมูลได้ = 50 คะแนน
- ไม่สามารถตรวจจับได้ = 0 คะแนน

## API Endpoints

### GET `/api/elephants`
ดึงรายชื่อช้างทั้งหมดในฐานข้อมูล

**Response:**
```json
{
  "success": true,
  "count": 4,
  "elephants": [...]
}
```

### GET `/api/elephants/{elephant_id}`
ดึงข้อมูลช้างตัวใดตัวหนึ่ง

**Response:**
```json
{
  "success": true,
  "elephant": {
    "id": "...",
    "name": "น้ำฝน",
    "metadata": {...}
  }
}
```

### POST `/api/identify`
ระบุตัวช้างจากภาพ

**Request:**
- `file`: ไฟล์รูปภาพ (multipart/form-data)

**Response:**
```json
{
  "success": true,
  "matches": [
    {
      "name": "น้ำฝน",
      "similarity": 0.85,
      "elephant_id": "..."
    }
  ],
  "num_ears_detected": 2,
  "processing_time": 1.5,
  "result_image": "/uploads/result_xxx.jpg"
}
```

### POST `/api/register`
ลงทะเบียนช้างใหม่

**Request (multipart/form-data):**
- `name`: ชื่อช้าง (required)
- `sex`: เพศ (optional)
- `age`: อายุ (optional)
- `location`: สถานที่ (optional)
- `notes`: หมายเหตุ (optional)
- `files`: ไฟล์รูปภาพหลายรูป (required, อย่างน้อย 2 หู)

**Response:**
```json
{
  "success": true,
  "elephant_id": "...",
  "name": "น้ำฝน",
  "message": "ลงทะเบียนช้าง 'น้ำฝน' สำเร็จ"
}
```

### POST `/api/test/batch`
ทดสอบระบบแบบ batch

**Request:**
- `files`: ไฟล์รูปภาพหลายรูป (ชื่อไฟล์: ชื่อช้าง_xx.jpg)

**Response:**
```json
{
  "success": true,
  "total_tests": 10,
  "correct_identifications": 8,
  "accuracy": 80.0,
  "avg_processing_time": 1.8,
  "results": [...],
  "scores": {
    "M1": {"score": 240, "max": 300},
    "M2": {"score": 80, "max": 100},
    "M3": {"score": 45, "max": 50},
    "M4": {"score": 50, "max": 50},
    "Total": {"score": 415, "max": 500}
  }
}
```

### GET `/api/stats`
ดึงสถิติระบบ

**Response:**
```json
{
  "total_elephants": 4,
  "last_updated": "2025-10-21T...",
  "database_path": "data/elephant_database"
}
```

## โครงสร้างโปรเจค

```
webapp/
├── app.py                 # FastAPI backend
├── templates/
│   └── index.html        # Frontend UI
├── static/               # Static files (CSS, JS, images)
└── uploads/              # Uploaded images
```

## การพัฒนาต่อ

### เพิ่ม Features ใหม่
1. เพิ่ม endpoint ใหม่ใน `webapp/app.py`
2. อัพเดท frontend ใน `webapp/templates/index.html`

### การปรับแต่งพารามิเตอร์
- **Similarity Threshold**: แก้ไขใน `/api/identify` endpoint (ปัจจุบัน: 0.70)
- **Processing Time Target**: แก้ไขใน `/api/test/batch` (ปัจจุบัน: 2.0 วินาที)

## การแก้ปัญหา

### ติดตั้ง Dependencies ไม่ได้
```bash
# ใช้ virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### ไม่พบโมดูล core.*
ตรวจสอบว่ารันคำสั่งจาก root directory ของโปรเจค:
```bash
cd /path/to/Elephent
python webapp/app.py
```

### Port 8000 ถูกใช้งานอยู่
เปลี่ยน port ใน `webapp/app.py`:
```python
uvicorn.run("webapp.app:app", host="0.0.0.0", port=8080, reload=True)
```

---

**สร้างเพื่อการศึกษาและอนุรักษ์ช้าง 🐘**
