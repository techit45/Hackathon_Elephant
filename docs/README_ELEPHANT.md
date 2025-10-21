# 🐘 ระบบระบุตัวช้างด้วย HOG Features และ Ear Pattern Analysis

ระบบระบุตัวช้างแต่ละตัวโดยใช้การวิเคราะห์ลักษณะเด่นของหูช้าง (Ear Patterns) ร่วมกับ HOG (Histogram of Oriented Gradients) features สำหรับการจดจำและจำแนกช้างแต่ละตัว

## 🎯 คุณสมบัติ

### 1. การตรวจจับช้างและแยกส่วนต่างๆ
- ✅ ตรวจจับตัวช้างด้วย Color Segmentation และ Contour Detection
- ✅ แยกหูช้าง (ซ้าย-ขวา) ด้วย Edge Detection และ Shape Analysis
- ✅ ตรวจจับงาช้างด้วย Color Detection
- ✅ แยก ROI ของแต่ละส่วนออกเป็นไฟล์แยก

### 2. การสกัดลักษณะเด่น (Feature Extraction)
- ✅ HOG Features สำหรับวิเคราะห์รูปร่างและโครงสร้างของหู
- ✅ Edge Analysis สำหรับตรวจจับรอยบาก, รอยฉีก, รูบนหู
- ✅ Corner Detection สำหรับวิเคราะห์รูปร่างหู
- ✅ Hu Moments สำหรับวิเคราะห์ลักษณะทางเรขาคณิต
- ✅ Texture Features สำหรับวิเคราะห์พื้นผิว

### 3. การระบุตัวช้าง (Identification)
- ✅ ลงทะเบียนช้างเข้าระบบพร้อมชื่อและข้อมูลเพิ่มเติม
- ✅ จับคู่และระบุตัวช้างด้วย Feature Similarity (Cosine Similarity)
- ✅ ฐานข้อมูลช้างแบบ JSON
- ✅ แสดงภาพเปรียบเทียบระหว่างช้างที่ query กับฐานข้อมูล

## 📋 ไฟล์ในโปรเจค

```
Elephent/
├── elephant_detector.py              # ตรวจจับและแยกส่วนช้าง
├── elephant_hog_features.py          # สกัด HOG features
├── elephant_identifier.py            # ระบบระบุตัวช้างและฐานข้อมูล
├── demo_elephant_identification.py   # Demo แสดงการใช้งานทั้งระบบ
├── requirements.txt                  # Dependencies
└── README_ELEPHANT.md               # คู่มือนี้
```

## 🔧 ติดตั้ง

### 1. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

หรือติดตั้งแยก:
```bash
pip install opencv-python numpy matplotlib scikit-learn
```

### 2. ตรวจสอบการติดตั้ง

```bash
python -c "import cv2, numpy, sklearn; print('✓ All dependencies installed!')"
```

## 🚀 วิธีใช้งาน

### วิธีที่ 1: รัน Demo แบบเต็ม (แนะนำ)

```bash
python demo_elephant_identification.py
```

Demo จะทำงาน 5 ขั้นตอน:
1. ตรวจจับส่วนต่างๆ ของช้าง (ตัว, หู, งา)
2. สกัด HOG features จากหูช้าง
3. ลงทะเบียนช้างเข้าระบบ
4. ทดสอบระบุตัวช้าง
5. แสดงข้อมูลในฐานข้อมูล

### วิธีที่ 2: ใช้งานแต่ละโมดูลแยก

#### A. ตรวจจับและแยกส่วนช้าง

```python
from elephant_detector import ElephantDetector

# โหลดรูปช้าง
detector = ElephantDetector("elephant_image.jpg")

# ตรวจจับทุกส่วน
features = detector.detect_all_features()

# แสดงผลลัพธ์
result_img = detector.visualize_detections(features)
cv2.imwrite('detection_result.jpg', result_img)

# แยก ROIs
rois = detector.extract_rois(features)

# บันทึกหูช้าง
for i, ear_roi in enumerate(rois['ears']):
    cv2.imwrite(f'ear_{i+1}.jpg', ear_roi)
```

#### B. สกัด HOG Features

```python
from elephant_hog_features import ElephantHOGExtractor
import cv2

# สร้าง extractor
extractor = ElephantHOGExtractor()

# โหลดหูช้าง
ear_roi = cv2.imread("ear_1.jpg")

# สกัด features
ear_features = extractor.extract_ear_patterns(ear_roi)

print(f"HOG features: {len(ear_features['hog_features'])} dimensions")
print(f"Edge density: {ear_features['edge_density']:.4f}")
print(f"Corners detected: {ear_features['n_corners']}")

# แสดง HOG visualization
hog_vis = extractor.visualize_hog(ear_roi)
cv2.imwrite('hog_visualization.jpg', hog_vis)

# บันทึก features
extractor.save_features(ear_features, 'ear_features.pkl')
```

#### C. ลงทะเบียนและระบุช้าง

```python
from elephant_identifier import ElephantIdentifier
import cv2

# สร้าง identifier
identifier = ElephantIdentifier(database_path="elephant_database")

# โหลดหูช้าง
left_ear = cv2.imread("ear_left.jpg")
right_ear = cv2.imread("ear_right.jpg")

# ลงทะเบียนช้างตัวใหม่
elephant_id = identifier.register_elephant(
    name="พลาย",
    ear_rois=[left_ear, right_ear],
    metadata={
        'age': 15,
        'sex': 'male',
        'location': 'ลำปาง',
        'weight': 3500,
        'notes': 'มีรอยบากที่หูขวา'
    }
)

print(f"ลงทะเบียนสำเร็จ! ID: {elephant_id}")

# ระบุตัวช้างจากรูปใหม่
test_ear = cv2.imread("unknown_ear.jpg")
matches = identifier.identify_elephant(
    ear_rois=[test_ear],
    threshold=0.75  # ความคล้ายคลึงขั้นต่ำ 75%
)

if matches:
    best_match = matches[0]
    print(f"พบช้างที่ตรงกัน: {best_match['name']}")
    print(f"ความคล้ายคลึง: {best_match['similarity']:.2%}")

    # แสดงภาพเปรียบเทียบ
    comparison = identifier.visualize_match(test_ear, best_match)
    cv2.imwrite('match_result.jpg', comparison)
else:
    print("ไม่พบช้างที่ตรงกันในฐานข้อมูล")

# แสดงรายการช้างทั้งหมด
elephants = identifier.list_elephants()
for elephant in elephants:
    print(f"- {elephant['name']} (ID: {elephant['id']})")
```

## 📊 หลักการทำงาน

### 1. การตรวจจับช้าง (Elephant Detection)

```
รูปภาพ → Color Segmentation → Morphological Operations
       → Contour Detection → Bounding Box
```

- ใช้ HSV color space และ grayscale thresholding
- กรองตาม size และ shape
- ใช้ morphological operations ปิดช่องว่างและลบ noise

### 2. การตรวจจับหู (Ear Detection)

```
Elephant ROI → Edge Detection (Canny) → Contour Analysis
            → Shape Filtering (aspect ratio, circularity)
            → Top 2 Ears (by area)
```

- ตรวจจับ edges ด้วย Canny
- วิเคราะห์รูปร่าง: aspect ratio, circularity
- เลือกหูที่มีขนาดใหญ่ที่สุด 2 หู

### 3. การสกัด HOG Features

```
Ear ROI → Preprocess (resize, equalize, blur)
       → Calculate Gradients (Sobel)
       → Create Histograms (cells + blocks)
       → Normalize → Feature Vector
```

**HOG Parameters:**
- Window size: 128x128 pixels
- Block size: 16x16 pixels
- Cell size: 8x8 pixels
- Bins: 9 orientations

### 4. ลักษณะเด่นเพิ่มเติม

นอกจาก HOG ยังสกัดลักษณะเด่นอื่นๆ:
- **Edge Density**: ความหนาแน่นของ edges (รอยบาก, รอยฉีก)
- **Edge Distribution**: การกระจายของ edges ใน 4 quadrants
- **Corner Points**: จำนวนมุมที่ตรวจพบ (รูปร่างหู)
- **Hu Moments**: ลักษณะทางเรขาคณิต (7 values)
- **Texture Features**: ลักษณะพื้นผิวจาก gradient statistics

### 5. การระบุตัวช้าง (Identification)

```
Query Ear → Extract Features → Compare with Database
         → Calculate Similarity (Cosine Similarity)
         → Rank Results → Return Matches
```

**Cosine Similarity:**
```
similarity = (feature1 · feature2) / (||feature1|| × ||feature2||)
normalized_similarity = (similarity + 1) / 2  # Scale to [0, 1]
```

## 🎓 ทำความเข้าใจ HOG

### HOG คืออะไร?

HOG (Histogram of Oriented Gradients) เป็น feature descriptor ที่:
- **วิเคราะห์ทิศทางของ edges** ในรูปภาพ
- **นับความถี่ของทิศทาง** gradient ในแต่ละส่วน (cells)
- **ไม่ขึ้นกับแสง** เพราะใช้ normalization
- **จับรูปร่างได้ดี** เหมาะสำหรับการระบุวัตถุ

### ทำไมใช้ HOG กับหูช้าง?

1. **รูปร่างหูไม่เหมือนกัน**: แต่ละตัวมีรูปร่างหูที่แตกต่าง
2. **รอยบากเด่นชัด**: HOG จับ edges ของรอยบาก, รอยฉีก ได้ดี
3. **ไม่ขึ้นกับมุมมองมาก**: ถ้าถ่ายจากมุมคล้ายๆ กัน
4. **รวดเร็ว**: เร็วกว่า Deep Learning ในการ inference

### การปรับปรุงความแม่นยำ

1. **เพิ่มรูปภาพหลายมุม** ของช้างแต่ละตัว
2. **ปรับ threshold**: เพิ่ม/ลด threshold ของ similarity
3. **ใช้ Deep Learning**: ลอง CNN + Siamese Network
4. **รวม features หลายแบบ**: HOG + SIFT + Color Histogram
5. **Data Augmentation**: เพิ่มข้อมูลด้วย rotation, flip, brightness

## 🔬 ตัวอย่างผลลัพธ์

### Feature Vector ของหูช้าง 1 หู:

```
HOG features:        3780 dimensions
Edge density:        0.1234
Edge distribution:   [0.15, 0.20, 0.10, 0.18]  (4 quadrants)
Number of corners:   45
Hu moments:          7 values
Texture features:    6 values
─────────────────────────────────────────
Combined vector:     ~3800 dimensions
```

### ตัวอย่าง Similarity Scores:

```
ช้างตัวเดียวกัน (มุมต่างกัน):     0.85 - 0.95
ช้างคนละตัว (ลักษณะคล้าย):       0.60 - 0.75
ช้างคนละตัว (ลักษณะต่างกัน):     0.30 - 0.55
```

## 📁 โครงสร้างฐานข้อมูล

```
elephant_database/
├── elephants.json                    # ฐานข้อมูลหลัก
├── ELE_0000_ear_1.jpg               # รูปหูที่ 1 ของช้างตัวที่ 0
├── ELE_0000_ear_1_features.pkl      # Features ของหูที่ 1
├── ELE_0000_ear_2.jpg               # รูปหูที่ 2
├── ELE_0000_ear_2_features.pkl      # Features ของหูที่ 2
├── ELE_0001_ear_1.jpg               # ช้างตัวที่ 1
└── ...
```

### รูปแบบ elephants.json:

```json
{
  "elephants": [
    {
      "id": "ELE_0000",
      "name": "พลาย",
      "registered_date": "2025-10-21T08:30:00",
      "ear_features": [
        {
          "ear_number": 1,
          "image_path": "elephant_database/ELE_0000_ear_1.jpg",
          "features_path": "elephant_database/ELE_0000_ear_1_features.pkl",
          "edge_density": 0.1234,
          "n_corners": 45
        }
      ],
      "metadata": {
        "age": 15,
        "sex": "male",
        "location": "ลำปาง"
      }
    }
  ],
  "last_updated": "2025-10-21T08:30:00"
}
```

## 🛠️ การปรับแต่ง Parameters

### 1. HOG Parameters (elephant_hog_features.py)

```python
extractor = ElephantHOGExtractor(
    win_size=(128, 128),        # ขนาดหน้าต่าง - เพิ่มถ้าต้องการรายละเอียดมาก
    block_size=(16, 16),        # ขนาด block
    block_stride=(8, 8),        # ระยะเลื่อน - ลดถ้าต้องการ overlap มาก
    cell_size=(8, 8),           # ขนาด cell - ลดถ้าต้องการรายละเอียดมาก
    nbins=9                     # จำนวน bins - เพิ่มถ้าต้องการละเอียดทิศทางมาก
)
```

### 2. Detection Parameters (elephant_detector.py)

**Elephant Body Detection:**
```python
# สีของช้าง (HSV)
lower_gray = np.array([0, 0, 0])
upper_gray = np.array([180, 255, 120])  # ปรับตามสีช้าง

# ขนาดขั้นต่ำของช้าง
min_area = (width * height) * 0.1  # ปรับตามขนาดช้างในรูป
```

**Ear Detection:**
```python
# Canny edge detection
edges = cv2.Canny(gray, 50, 150)  # ปรับ threshold

# Aspect ratio ของหู
if 0.5 < aspect_ratio < 3.0:  # ปรับตามรูปร่างหูจริง
```

**Tusk Detection:**
```python
# สีของงา (HSV)
lower_white = np.array([0, 0, 150])
upper_white = np.array([180, 50, 255])  # ปรับตามสีงา
```

### 3. Identification Threshold

```python
matches = identifier.identify_elephant(
    ear_rois=[ear],
    threshold=0.75  # ปรับตามความเข้มงวด
)

# threshold = 0.95 → เข้มงวดมาก (ต้องคล้ายมาก)
# threshold = 0.85 → เข้มงวดปานกลาง (แนะนำ)
# threshold = 0.70 → หลวม (อาจได้ false positives)
```

## 📚 อ้างอิง

### งานวิจัยที่เกี่ยวข้อง:

1. **SEEK (System for Elephant Ear-pattern Knowledge)**
   - ระบบที่ใช้ลักษณะหูในการระบุตัวช้างแอฟริกา
   - พัฒนาโดย Elephants Alive

2. **ElephantBook**
   - ระบบกึ่งอัตโนมัติสำหรับการระบุตัวช้าง
   - รวม Computer Vision + Manual Attributes

3. **HOG for Object Detection**
   - Dalal & Triggs (2005): "Histograms of Oriented Gradients for Human Detection"

### เทคโนโลยีที่ใช้:

- **OpenCV**: Computer vision และ image processing
- **NumPy**: การคำนวณเมทริกซ์และ arrays
- **Scikit-learn**: Normalization และ similarity calculation
- **Matplotlib**: Visualization

## ⚠️ ข้อจำกัด

1. **คุณภาพรูปภาพ**: ต้องการรูปที่ชัดเจน มีแสงเพียงพอ
2. **มุมมอง**: ควรถ่ายจากมุมคล้ายๆ กัน (ด้านข้าง)
3. **ขนาดฐานข้อมูล**: ยิ่งมีช้างมากยิ่งช้า (สามารถปรับปรุงด้วย indexing)
4. **ช้างเล็ก**: หูอาจเปลี่ยนรูปร่างเมื่อโต ต้องอัพเดทฐานข้อมูล
5. **Background**: พื้นหลังที่ซับซ้อนอาจทำให้ตรวจจับผิดพลาด

## 🚀 การพัฒนาต่อยอด

### ระยะสั้น:
- [ ] เพิ่ม GUI สำหรับใช้งานง่าย
- [ ] รองรับการ batch processing หลายรูป
- [ ] Export ผลลัพธ์เป็น CSV/Excel

### ระยะกลาง:
- [ ] ใช้ Deep Learning (CNN + Siamese Network)
- [ ] รองรับการระบุจาก video
- [ ] Mobile app สำหรับถ่ายรูปและระบุในสนาม

### ระยะยาว:
- [ ] Integration กับ GPS สำหรับ tracking
- [ ] ระบบ web-based สำหรับ collaborative database
- [ ] AI สำหรับวิเคราะห์พฤติกรรมช้าง

## 📞 การสนับสนุน

หากมีปัญหาหรือข้อสงสัย:
1. ตรวจสอบ error messages ใน console
2. ตรวจสอบว่า dependencies ติดตั้งครบ
3. ลองปรับ parameters ต่างๆ
4. ตรวจสอบคุณภาพรูปภาพ input

## 📄 License

โครงการนี้สร้างขึ้นเพื่อการศึกษาและอนุรักษ์ช้าง

---

**สร้างด้วย ❤️ เพื่อช้างไทย**
