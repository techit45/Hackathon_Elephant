# 🐘 Elephant Identification System

ระบบระบุตัวตนช้างด้วย AI โดยใช้ **YOLO + Enhanced HOG Features** สำหรับการแข่งขัน **AI HACKATHON 2025**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## ✨ Features

- 🎯 **ตรวจจับช้างอัตโนมัติ** ด้วย YOLOv8
- 👂 **ระบุตัวตนจากลายหู** ด้วย Enhanced HOG Features
- ❓ **Unknown Elephant Detection** - ตรวจจับช้างที่ไม่อยู่ในระบบ
- 🖥️ **GUI ใช้งานง่าย** - รองรับภาษาไทย
- 🔧 **ปรับค่า Threshold ได้** - แบบ real-time
- 📊 **Accuracy: 66-78%** (ขึ้นอยู่กับข้อมูล)

---

## 🚀 Quick Start

### Windows

```bash
# 1. ติดตั้ง
setup.bat

# 2. รัน
run.bat
```

### macOS / Linux

```bash
# 1. ติดตั้ง
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt

# 2. รัน
python run.py
```

---

## 📋 Requirements

- **Python:** 3.8 ขึ้นไป
- **RAM:** อย่างน้อย 4 GB
- **Disk:** อย่างน้อย 2 GB ว่าง
- **OS:** Windows 10/11, macOS 10.15+, Ubuntu 20.04+

---

## 📦 Installation

### 1. Clone Repository

```bash
git clone https://github.com/techit45/Hackathon_Elephant.git
cd Hackathon_Elephant
```

### 2. Install Dependencies

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Download YOLO Model

โมเดล YOLOv8x จะดาวน์โหลดอัตโนมัติเมื่อรันครั้งแรก

---

## 🎮 Usage

### 1. เปิดโปรแกรม

```bash
python run.py
```

### 2. ใช้งาน GUI

#### ระบุตัวช้าง:
1. คลิก **"เลือกรูปภาพ"**
2. เลือกรูปช้าง (.jpg, .png)
3. คลิก **"ระบุตัวช้าง"**
4. ดูผลลัพธ์ทางขวา

#### เพิ่มช้างใหม่:
1. คลิก **"เพิ่มช้างใหม่"**
2. ใส่ชื่อช้าง
3. เลือกรูปหู (5-10 รูปแนะนำ)
4. คลิก **"บันทึก"**

#### ปรับ Threshold:
- **85% (แนะนำ):** สมดุลระหว่างความแม่นยำและ Unknown detection
- **80-90%:** ช่วง threshold ที่ดี
- **>90%:** เข้มงวด อาจตรวจจับ Unknown บ่อย
- **<80%:** ผ่อนปรน อาจระบุผิดช้างอื่น

---

## 📁 Project Structure

```
Hackathon_Elephant/
├── run.py                        # 🚀 เริ่มโปรแกรม
├── elephant_gui.py               # GUI หลัก
├── add_elephant_dialog.py        # Dialog เพิ่มช้าง
├── requirements.txt              # Dependencies
├── setup.bat / setup.sh          # Setup scripts
├── run.bat                       # Run script (Windows)
│
├── core/                         # โค้ดหลัก
│   ├── elephant_yolo_detector.py     # YOLO Detection + Identifier
│   ├── elephant_identifier.py        # HOG-based Identification
│   └── enhanced_hog_features.py      # Enhanced HOG Extractor
│
├── models/                       # โมเดล YOLO
│   └── yolov8x.pt                # (download on first run)
│
├── data/                         # ข้อมูล
│   └── elephant_database/        # ฐานข้อมูลช้าง (สร้างตอนใช้งาน)
│
└── dataset/                      # Dataset (optional)
    ├── train/                    # ข้อมูล training
    └── val/                      # ข้อมูล validation
```

---

## 🔧 Advanced Usage

### ลงทะเบียนช้างจาก Dataset

```bash
python register_from_dataset.py
```

### ทดสอบหา Threshold ที่ดีที่สุด

```bash
python test_best_threshold.py
```

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Detection Speed | 1-2 วินาที/รูป |
| Accuracy (HOG) | 66-78% |
| Unknown Detection | ✅ รองรับ |

---

## 🛠️ Troubleshooting

### ❌ tkinter not found (Linux)

```bash
# Ubuntu/Debian
sudo apt-get install python3-tk

# Fedora
sudo dnf install python3-tkinter
```

### ❌ ความแม่นยำต่ำ

**วิธีแก้:**
1. เพิ่มรูปช้างคุณภาพดี (10+ รูป/ช้าง)
2. ลองปรับ threshold (80-90%)

---

## 🎯 For Competition

### M1-M4 Requirements (500 points)

- ✅ M1: Elephant Detection (YOLO)
- ✅ M2: Elephant Identification (HOG Features)
- ✅ M3: GUI Application
- ✅ M4: Unknown Elephant Detection

### Bonus Features

- ✅ Multi-elephant support
- ✅ Real-time threshold adjustment
- ✅ Confidence score display
- ✅ Add elephant via GUI
- ✅ Cross-platform support

---

## 📄 License

This project is licensed under the MIT License.

---

## 🏆 Credits

**AI HACKATHON 2025** - Elephant Identification Challenge

Made with ❤️ for elephant conservation

---

## 🔗 Links

- [Technical Documentation](HACKATHON_README.md)
- [GitHub Repository](https://github.com/techit45/Hackathon_Elephant)
