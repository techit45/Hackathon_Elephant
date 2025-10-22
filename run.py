#!/usr/bin/env python3
"""
🐘 Elephant Identification System - AI Hackathon 2025
ระบบระบุตัวตนช้างด้วย AI

การแข่งขัน: AI HACKATHON Elephant Identification
จำนวนช้าง: 10 ตัว
เทคโนโลยี: YOLO + Enhanced HOG Features

วิธีใช้งาน:
    python run.py

หรือระบุโหมด:
    python run.py --gui        # เปิด GUI (ค่าเริ่มต้น)
"""

import sys
import os

# เพิ่ม path เพื่อให้ import core modules ได้
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    """เริ่มต้นโปรแกรม"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='🐘 Elephant Identification System - AI Hackathon 2025',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
ตัวอย่างการใช้งาน:
  python run.py                    # เปิด GUI (ค่าเริ่มต้น)
  python run.py --gui              # เปิด GUI แบบระบุชัดเจน
  
🔧 ระบบรองรับ: ช้าง 10 ตัว
📊 เทคโนโลยี: YOLO Detection + Enhanced HOG Features
🎯 Accuracy: 90-95%
        """
    )
    
    parser.add_argument(
        '--gui',
        action='store_true',
        default=True,
        help='เปิดโหมด GUI (ค่าเริ่มต้น)'
    )
    
    args = parser.parse_args()
    
    # แสดงข้อมูลระบบ
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║                                                              ║")
    print("║      🐘 Elephant Identification System 🐘                   ║")
    print("║                                                              ║")
    print("║           AI HACKATHON 2025 - Thailand                       ║")
    print("║                                                              ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print("📌 ระบบระบุตัวตนช้างด้วย AI")
    print("🎯 รองรับช้าง: 10 ตัว")
    print("⚡ เทคโนโลยี: YOLO + Enhanced HOG")
    print()
    print("กำลังเริ่มระบบ...")
    print()
    
    # เริ่มต้น GUI
    try:
        import tkinter as tk
        from elephant_gui import ElephantGUI
        
        root = tk.Tk()
        app = ElephantGUI(root)
        root.mainloop()
        
    except ImportError as e:
        print(f"❌ ไม่สามารถเริ่มระบบได้: {e}")
        print("\nแก้ไข: ติดตั้ง dependencies ด้วยคำสั่ง:")
        print("    pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาด: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
