#!/usr/bin/env python3
"""
หา Threshold ที่เหมาะสมสำหรับตรวจจับ Unknown Elephant
"""

from core.elephant_yolo_detector import ElephantYOLOIdentifier
import glob

def test_threshold(threshold):
    """ทดสอบด้วย threshold ที่กำหนด"""

    identifier = ElephantYOLOIdentifier(
        database_path='data/elephant_database',
        device='cpu',
        use_enhanced=True
    )

    # รายการทดสอบ
    test_cases = []

    # ช้างในระบบ (ควรระบุได้)
    for name, folder in [('ไอโกะ', 'aiko'), ('น้ำฝน', 'namfon'), ('รัศมี', 'rasami')]:
        images = glob.glob(f'dataset/val/{folder}/*.jpg')[:3]  # ทดสอบ 3 รูป/ช้าง
        for img in images:
            test_cases.append({
                'image': img,
                'expected': name,
                'should_detect': True
            })

    # ทดสอบ
    correct = 0
    total = 0
    false_unknown = 0  # ช้างในระบบแต่บอกว่า Unknown

    for test in test_cases:
        result = identifier.identify_with_yolo(test['image'], threshold=threshold)

        name = result.get('elephant_name')
        is_unknown = result.get('is_unknown')

        total += 1

        if test['should_detect']:
            # ช้างควรถูกระบุได้
            if not is_unknown and name == test['expected']:
                correct += 1
            elif is_unknown:
                false_unknown += 1
        else:
            # ช้างควรเป็น Unknown
            if is_unknown:
                correct += 1

    accuracy = (correct / total * 100) if total > 0 else 0

    return {
        'threshold': threshold,
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'false_unknown': false_unknown
    }


if __name__ == '__main__':
    print("=" * 70)
    print("🔍 ทดสอบหา Threshold ที่เหมาะสม")
    print("=" * 70)
    print()

    # ทดสอบ threshold ต่างๆ
    thresholds = [0.85, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95]

    results = []
    for t in thresholds:
        print(f"Testing threshold {t:.2f}...", end=" ")
        result = test_threshold(t)
        results.append(result)
        print(f"Accuracy: {result['accuracy']:.1f}% ({result['correct']}/{result['total']})")

    # หา threshold ที่ดีที่สุด
    best = max(results, key=lambda x: (x['accuracy'], -x['false_unknown']))

    print("\n" + "=" * 70)
    print("📊 สรุปผล")
    print("=" * 70)

    for r in results:
        marker = "⭐" if r == best else "  "
        print(f"{marker} Threshold {r['threshold']:.2f}: {r['accuracy']:.1f}% "
              f"(False Unknown: {r['false_unknown']})")

    print(f"\n🎯 Threshold ที่แนะนำ: {best['threshold']:.2f}")
    print(f"   - Accuracy: {best['accuracy']:.1f}%")
    print(f"   - False Unknown: {best['false_unknown']} ครั้ง")

    print("\n💡 คำแนะนำ:")
    if best['accuracy'] < 70:
        print("   ⚠️  Accuracy ต่ำ - แนะนำให้:")
        print("      • ลงทะเบียนช้างใหม่ด้วยรูปคุณภาพดี")
        print("      • หรือใช้ Deep Learning (train_elephant_classifier.py)")
    else:
        print(f"   ✅ ใช้ threshold {best['threshold']:.2f} ใน GUI")
        print(f"      (ปรับใน elephant_gui.py line 160)")
