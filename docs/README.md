# Shelf ROI Detector - OpenCV Image Processing

โปรแกรมตรวจจับและแยก ROI (Region of Interest) ของชั้นวางของจากรูปภาพโดยใช้ OpenCV

## คุณสมบัติ

- ✅ ตรวจจับชั้นวางของอัตโนมัติด้วย 2 วิธี:
  - **Hough Line Transform**: ตรวจจับเส้นแนวนอนของชั้น
  - **Contour Detection**: ตรวจจับรูปทรงสี่เหลี่ยมของชั้น
- ✅ แยก ROI ของแต่ละชั้นออกเป็นไฟล์แยก
- ✅ แสดงผลการตรวจจับด้วย Matplotlib
- ✅ บันทึกผลลัพธ์เป็นรูปภาพพร้อม annotation

## ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

หรือติดตั้งแยก:
```bash
pip install opencv-python numpy matplotlib
```

## วิธีใช้งาน

### 1. ใช้งานแบบพื้นฐาน

```python
from shelf_roi_detector import ShelfROIDetector

# สร้าง detector object
detector = ShelfROIDetector("path/to/your/shelf_image.jpg")

# ตรวจจับชั้นด้วย Hough Line method
shelf_regions, edges = detector.extract_shelf_rois(method='hough')

# แสดงผลลัพธ์
detector.visualize_results(shelf_regions, edges)

# บันทึก ROI แต่ละชั้น
detector.save_shelf_rois(shelf_regions)
```

### 2. รันโปรแกรมโดยตรง

แก้ไขชื่อไฟล์ในโค้ด:
```python
image_path = "shelf_image.jpg"  # เปลี่ยนเป็นไฟล์รูปภาพของคุณ
```

จากนั้นรัน:
```bash
python shelf_roi_detector.py
```

### 3. ทดลองกับรูปช้าง

```python
detector = ShelfROIDetector("/var/folders/7f/7bd647vn0ks12cm4k6qkwylm0000gn/T/TemporaryItems/NSIRD_screencaptureui_SdHjkG/ภาพถ่ายหน้าจอ 2568-10-21 เวลา 08.11.35.png")
shelf_regions, edges = detector.extract_shelf_rois(method='contour')
detector.visualize_results(shelf_regions, edges)
```

## วิธีการตรวจจับ

### Method 1: Hough Line Transform (แนะนำสำหรับชั้นที่มีเส้นขอบชัดเจน)
- ตรวจจับเส้นแนวนอนของชั้น
- จัดกลุ่มเส้นที่อยู่ใกล้กัน
- แยก ROI ตามระยะห่างระหว่างเส้น

### Method 2: Contour Detection (แนะนำสำหรับชั้นที่เป็นรูปสี่เหลี่ยม)
- หา contours ในภาพ
- กรองเฉพาะรูปสี่เหลี่ยมที่มีสัดส่วนแนวนอน
- แยก ROI ตาม bounding box

## ผลลัพธ์ที่ได้

1. **shelf_detection_results.png**: รูปภาพแสดงขั้นตอนการตรวจจับทั้งหมด
2. **shelves_detected.png**: รูปภาพต้นฉบับพร้อม annotation
3. **shelf_rois/**: โฟลเดอร์ที่เก็บ ROI ของแต่ละชั้น
   - shelf_1.png
   - shelf_2.png
   - shelf_3.png
   - ...

## การปรับแต่งพารามิเตอร์

### Edge Detection
```python
edges = cv2.Canny(blurred, 50, 150)  # ปรับ threshold ได้ที่นี่
```

### Hough Line Detection
```python
lines = cv2.HoughLinesP(
    edges,
    threshold=100,        # ความเข้มของเส้น
    minLineLength=100,    # ความยาวเส้นขั้นต่ำ
    maxLineGap=50        # ช่องว่างระหว่างเส้น
)
```

### Contour Filtering
```python
if area > (self.width * self.height * 0.01):  # ขนาดพื้นที่ขั้นต่ำ
    if aspect_ratio > 2:                      # อัตราส่วนกว้าง:สูง
```

## ตัวอย่างการใช้งานขั้นสูง

```python
# ใช้ทั้ง 2 วิธีและเลือกผลลัพธ์ที่ดีที่สุด
detector = ShelfROIDetector("shelf_image.jpg")

# ลองวิธีที่ 1
shelves_hough, _ = detector.extract_shelf_rois(method='hough')
print(f"Hough method found: {len(shelves_hough)} shelves")

# ลองวิธีที่ 2
shelves_contour, _ = detector.extract_shelf_rois(method='contour')
print(f"Contour method found: {len(shelves_contour)} shelves")

# เลือกวิธีที่ให้ผลลัพธ์ดีกว่า
best_shelves = shelves_hough if len(shelves_hough) > 0 else shelves_contour

# บันทึกผลลัพธ์
detector.save_shelf_rois(best_shelves, output_dir='best_rois')
```

## หมายเหตุ

- โค้ดนี้เหมาะสำหรับรูปภาพที่มีชั้นวางของแนวนอนชัดเจน
- หากผลลัพธ์ไม่ดี ลองปรับพารามิเตอร์ต่างๆ
- สำหรับภาพที่มีความซับซ้อนสูง อาจต้องเพิ่มขั้นตอน preprocessing
