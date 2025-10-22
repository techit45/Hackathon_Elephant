#!/bin/bash

# Script สำหรับสร้าง Package สำหรับ Deploy
# Usage: ./create_deploy_package.sh [yolo|vitpose|basic]

set -e

SYSTEM_TYPE="${1:-yolo}"
SOURCE_DIR="."
SYSTEM_TYPE_UPPER=$(echo "$SYSTEM_TYPE" | tr '[:lower:]' '[:upper:]')
DEPLOY_DIR="Elephant_System_${SYSTEM_TYPE_UPPER}"

echo "=========================================="
echo "🐘 สร้าง Elephant System Package"
echo "=========================================="
echo "ประเภท: $SYSTEM_TYPE"
echo ""

# ลบโฟลเดอร์เก่า (ถ้ามี)
if [ -d "$DEPLOY_DIR" ]; then
    echo "🗑️  ลบโฟลเดอร์เก่า..."
    rm -rf "$DEPLOY_DIR"
fi

# สร้างโฟลเดอร์ใหม่
echo "📁 สร้างโฟลเดอร์..."
mkdir -p "$DEPLOY_DIR"

# ===== คัดลอกไฟล์หลัก (ทุกระบบ) =====
echo "📦 คัดลอกไฟล์หลัก..."

# Core files
mkdir -p "$DEPLOY_DIR/core"
cp core/__init__.py "$DEPLOY_DIR/core/"
cp core/elephant_hog_features.py "$DEPLOY_DIR/core/"
cp core/elephant_identifier.py "$DEPLOY_DIR/core/"

# Data
mkdir -p "$DEPLOY_DIR/data/elephant_database"
cp data/elephant_database/elephants.json "$DEPLOY_DIR/data/elephant_database/" 2>/dev/null || echo "⚠️  ไม่พบ elephants.json"
cp data/elephant_database/*.jpg "$DEPLOY_DIR/data/elephant_database/" 2>/dev/null || echo "⚠️  ไม่พบไฟล์ .jpg"
cp data/elephant_database/*.pkl "$DEPLOY_DIR/data/elephant_database/" 2>/dev/null || echo "⚠️  ไม่พบไฟล์ .pkl"

# Requirements
cp requirements.txt "$DEPLOY_DIR/"

# README
cp README.md "$DEPLOY_DIR/" 2>/dev/null || echo "ℹ️  ไม่พบ README.md"
cp DEPLOYMENT_GUIDE.md "$DEPLOY_DIR/" 2>/dev/null || echo "ℹ️  ไม่พบ DEPLOYMENT_GUIDE.md"

# ===== คัดลอกตามประเภทระบบ =====
case "$SYSTEM_TYPE" in
    "basic")
        echo "📦 ระบบพื้นฐาน (HOG only)..."
        # ไม่ต้องเพิ่มอะไร
        ;;
    
    "yolo")
        echo "📦 ระบบ YOLO + HOG..."
        
        # YOLO detector
        cp core/elephant_yolo_detector.py "$DEPLOY_DIR/core/"
        
        # GUI
        cp elephant_gui.py "$DEPLOY_DIR/"
        
        # Database.json สำหรับ YOLO
        if [ -f "data/elephant_database/database.json" ]; then
            cp data/elephant_database/database.json "$DEPLOY_DIR/data/elephant_database/"
        else
            echo "⚠️  ไม่พบ database.json - จะต้องสร้างฐานข้อมูลใหม่"
        fi
        
        # คัดลอกโฟลเดอร์ช้างแต่ละตัว (ถ้ามี)
        if [ -d "data/elephant_database/ELE_0001" ]; then
            cp -r data/elephant_database/ELE_* "$DEPLOY_DIR/data/elephant_database/" 2>/dev/null || true
        fi
        
        # Models
        mkdir -p "$DEPLOY_DIR/models"
        if [ -f "models/yolov8m.pt" ]; then
            echo "📥 คัดลอก YOLO model..."
            cp models/yolov8m.pt "$DEPLOY_DIR/models/"
        else
            echo "⚠️  ไม่พบ YOLO model - จะต้องดาวน์โหลดภายหลัง"
            echo "# Download YOLO model" > "$DEPLOY_DIR/models/DOWNLOAD_MODEL.txt"
            echo "curl -L -o yolov8m.pt https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt" >> "$DEPLOY_DIR/models/DOWNLOAD_MODEL.txt"
        fi
        ;;
    
    "vitpose")
        echo "📦 ระบบ ViTPose + HOG..."
        
        # ViTPose files
        cp core/elephant_pose_detector.py "$DEPLOY_DIR/core/"
        cp demo_vitpose_identification.py "$DEPLOY_DIR/" 2>/dev/null || echo "⚠️  ไม่พบ demo_vitpose_identification.py"
        
        # easy_ViTPose
        if [ -d "easy_ViTPose" ]; then
            echo "📦 คัดลอก easy_ViTPose..."
            mkdir -p "$DEPLOY_DIR/easy_ViTPose"
            cp -r easy_ViTPose/easy_ViTPose "$DEPLOY_DIR/easy_ViTPose/"
            cp easy_ViTPose/requirements_py313.txt "$DEPLOY_DIR/easy_ViTPose/" 2>/dev/null || cp easy_ViTPose/requirements.txt "$DEPLOY_DIR/easy_ViTPose/" 2>/dev/null || true
            
            # Models
            mkdir -p "$DEPLOY_DIR/easy_ViTPose/models"
            
            # ViTPose model
            if [ -f "easy_ViTPose/models/vitpose-l-ap10k.pth" ]; then
                echo "📥 คัดลอก ViTPose model (นี่อาจใช้เวลาสักครู่)..."
                cp easy_ViTPose/models/vitpose-l-ap10k.pth "$DEPLOY_DIR/easy_ViTPose/models/"
            else
                echo "⚠️  ไม่พบ ViTPose model - จะต้องดาวน์โหลดภายหลัง"
                echo "# Download ViTPose model" > "$DEPLOY_DIR/easy_ViTPose/models/DOWNLOAD_MODELS.txt"
                echo "curl -L -o vitpose-l-ap10k.pth https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/torch/ap10k/vitpose-l-ap10k.pth" >> "$DEPLOY_DIR/easy_ViTPose/models/DOWNLOAD_MODELS.txt"
            fi
            
            # YOLO model
            if [ -f "easy_ViTPose/models/yolov8m.pt" ]; then
                echo "📥 คัดลอก YOLO model..."
                cp easy_ViTPose/models/yolov8m.pt "$DEPLOY_DIR/easy_ViTPose/models/"
            else
                echo "curl -L -o yolov8m.pt https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt" >> "$DEPLOY_DIR/easy_ViTPose/models/DOWNLOAD_MODELS.txt"
            fi
        else
            echo "❌ ไม่พบ easy_ViTPose - ระบบ ViTPose จะไม่สามารถใช้งานได้"
        fi
        ;;
    
    *)
        echo "❌ ประเภทระบบไม่ถูกต้อง: $SYSTEM_TYPE"
        echo "ใช้งาน: ./create_deploy_package.sh [basic|yolo|vitpose]"
        exit 1
        ;;
esac

# ===== ทำความสะอาด =====
echo "🧹 ทำความสะอาด..."
find "$DEPLOY_DIR" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$DEPLOY_DIR" -name "*.pyc" -delete 2>/dev/null || true
find "$DEPLOY_DIR" -name ".DS_Store" -delete 2>/dev/null || true

# ===== สร้างไฟล์ INSTALL =====
echo "📝 สร้างไฟล์ INSTALL.md..."
cat > "$DEPLOY_DIR/INSTALL.md" << 'EOF'
# 🚀 วิธีติดตั้งระบบระบุช้าง

## ขั้นตอนที่ 1: ติดตั้ง Python

ตรวจสอบ Python version (ต้อง >= 3.9):
```bash
python3 --version
```

## ขั้นตอนที่ 2: สร้าง Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# หรือ .venv\Scripts\activate  # Windows
```

## ขั้นตอนที่ 3: ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

## ขั้นตอนที่ 4: ดาวน์โหลด Models (ถ้าจำเป็น)

ตรวจสอบว่ามีไฟล์ `DOWNLOAD_MODEL.txt` หรือ `DOWNLOAD_MODELS.txt` หรือไม่

ถ้ามี ให้รันคำสั่งในไฟล์นั้น:
```bash
cd models/  # หรือ easy_ViTPose/models/
# ดูคำสั่งใน DOWNLOAD_MODEL.txt และรัน
```

## ขั้นตอนที่ 5: รันโปรแกรม

**สำหรับ GUI:**
```bash
python elephant_gui.py
```

**สำหรับ Command Line (ViTPose):**
```bash
python demo_vitpose_identification.py รูปภาพช้าง.jpg
```

## Troubleshooting

### ปัญหา: "No module named 'core'"
- ตรวจสอบว่าอยู่ในโฟลเดอร์ที่ถูกต้อง
- ตรวจสอบว่ามีโฟลเดอร์ `core/` อยู่

### ปัญหา: "Database not found"
- ตรวจสอบว่ามีโฟลเดอร์ `data/elephant_database/`
- ตรวจสอบว่ามีไฟล์ `elephants.json` หรือ `database.json`

### ปัญหา: Model not found
- ดาวน์โหลด models ตามขั้นตอนที่ 4

## สนับสนุน

หากพบปัญหา กรุณาติดต่อทีมพัฒนา
EOF

# ===== สรุปผลลัพธ์ =====
echo ""
echo "=========================================="
echo "✅ สร้าง Package เสร็จสิ้น!"
echo "=========================================="
echo "โฟลเดอร์: $DEPLOY_DIR"
echo ""

# นับจำนวนไฟล์
file_count=$(find "$DEPLOY_DIR" -type f | wc -l | tr -d ' ')
echo "📊 สถิติ:"
echo "  - จำนวนไฟล์: $file_count"

# คำนวณขนาด
du -sh "$DEPLOY_DIR"

echo ""
echo "📦 สร้าง ZIP file..."
zip -r "${DEPLOY_DIR}.zip" "$DEPLOY_DIR" > /dev/null
echo "✅ สร้าง ${DEPLOY_DIR}.zip เรียบร้อย"

echo ""
echo "🎉 เสร็จสมบูรณ์!"
echo ""
echo "📋 ขั้นตอนถัดไป:"
echo "1. แตก ZIP: unzip ${DEPLOY_DIR}.zip"
echo "2. เข้าโฟลเดอร์: cd $DEPLOY_DIR"
echo "3. ดูคำแนะนำ: cat INSTALL.md"
echo "4. ติดตั้งและรัน!"
echo ""
