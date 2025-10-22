#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
โปรแกรมระบุตัวช้าง
โครงงานวิทยาศาสตร์
"""

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import cv2
import os
import sys
import threading

# เพิ่ม path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from core.elephant_yolo_detector import ElephantYOLOIdentifier
from add_elephant_dialog import AddElephantDialog


class ElephantGUI:
    """GUI สำหรับระบุตัวช้าง"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("โปรแกรมระบุตัวช้าง")
        self.root.geometry("1000x700")
        self.root.configure(bg="white")
        
        # ตัวแปร
        self.current_image_path = None
        self.identifier = None
        self.database_path = os.path.join(SCRIPT_DIR, "data", "elephant_database")
        self.threshold = 0.70
        
        # สร้าง UI
        self.create_widgets()
        
        # โหลด identifier
        self.load_identifier()
    
    def create_widgets(self):
        """สร้าง widgets"""
        
        # === หัวข้อ ===
        header = tk.Frame(self.root, bg="#4472C4", height=80)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        title = tk.Label(
            header,
            text="โปรแกรมระบุตัวช้าง",
            font=("TH Sarabun New", 32, "bold"),
            bg="#4472C4",
            fg="white"
        )
        title.pack(pady=20)
        
        # === พื้นที่หลัก ===
        main_frame = tk.Frame(self.root, bg="white")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # ซ้าย - รูปภาพ
        left_frame = tk.Frame(main_frame, bg="white", relief=tk.RIDGE, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        tk.Label(
            left_frame,
            text="รูปช้าง",
            font=("TH Sarabun New", 18, "bold"),
            bg="white"
        ).pack(pady=5)
        
        self.image_label = tk.Label(
            left_frame,
            text="กรุณาเลือกรูปภาพ",
            font=("TH Sarabun New", 14),
            bg="#F0F0F0",
            width=50,
            height=20
        )
        self.image_label.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # ปุ่มเลือกรูป
        btn_frame = tk.Frame(left_frame, bg="white")
        btn_frame.pack(pady=10)
        
        self.select_btn = tk.Button(
            btn_frame,
            text="เลือกรูปภาพ",
            font=("TH Sarabun New", 14),
            bg="#5B9BD5",
            fg="white",
            width=15,
            command=self.select_image
        )
        self.select_btn.pack(side=tk.LEFT, padx=5)
        
        self.identify_btn = tk.Button(
            btn_frame,
            text="ระบุตัวช้าง",
            font=("TH Sarabun New", 14),
            bg="#70AD47",
            fg="white",
            width=15,
            command=self.identify_elephant,
            state=tk.DISABLED
        )
        self.identify_btn.pack(side=tk.LEFT, padx=5)
        
        self.add_btn = tk.Button(
            btn_frame,
            text="เพิ่มช้างใหม่",
            font=("TH Sarabun New", 14),
            bg="#FFC000",
            fg="black",
            width=15,
            command=self.add_elephant
        )
        self.add_btn.pack(side=tk.LEFT, padx=5)
        
        # ขวา - ผลลัพธ์
        right_frame = tk.Frame(main_frame, bg="white", relief=tk.RIDGE, bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        tk.Label(
            right_frame,
            text="ผลการระบุ",
            font=("TH Sarabun New", 18, "bold"),
            bg="white"
        ).pack(pady=5)
        
        # พื้นที่แสดงผล
        self.result_text = scrolledtext.ScrolledText(
            right_frame,
            font=("TH Sarabun New", 14),
            wrap=tk.WORD,
            width=40,
            height=30
        )
        self.result_text.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        self.result_text.insert("1.0", "รอการระบุตัวช้าง...\n")
        self.result_text.config(state=tk.DISABLED)
        
        # === การตั้งค่า ===
        settings_frame = tk.Frame(self.root, bg="#F0F0F0", height=60)
        settings_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        settings_frame.pack_propagate(False)
        
        tk.Label(
            settings_frame,
            text="ความแม่นยำขั้นต่ำ (สูง=เข้มงวด, ต่ำ=ผ่อนปรน):",
            font=("TH Sarabun New", 14),
            bg="#F0F0F0"
        ).pack(side=tk.LEFT, padx=10, pady=15)

        self.threshold_var = tk.DoubleVar(value=0.85)
        self.threshold_scale = tk.Scale(
            settings_frame,
            from_=0.50,
            to=0.98,
            orient=tk.HORIZONTAL,
            variable=self.threshold_var,
            resolution=0.01,
            length=200,
            bg="#F0F0F0",
            font=("TH Sarabun New", 12)
        )
        self.threshold_scale.pack(side=tk.LEFT, pady=15)

        tk.Label(
            settings_frame,
            text="💡 แนะนำ: 85% (Accuracy: 77.8%)",
            font=("TH Sarabun New", 11),
            bg="#F0F0F0",
            fg="#666"
        ).pack(side=tk.LEFT, padx=5, pady=15)
        
        # === สถานะ ===
        self.status_bar = tk.Label(
            self.root,
            text="กำลังโหลดระบบ...",
            font=("TH Sarabun New", 12),
            bg="#E7E6E6",
            anchor=tk.W,
            relief=tk.SUNKEN
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
    
    def load_identifier(self):
        """โหลด identifier"""
        def load():
            try:
                self.update_status("กำลังโหลดโมเดล...")
                self.identifier = ElephantYOLOIdentifier(
                    database_path=self.database_path,
                    device="cpu",
                    use_enhanced=True
                )
                self.update_status("โหลดโมเดลสำเร็จ - พร้อมใช้งาน")
            except Exception as e:
                self.update_status(f"เกิดข้อผิดพลาด: {str(e)}")
                messagebox.showerror("ข้อผิดพลาด", f"ไม่สามารถโหลดโมเดล:\n{str(e)}")
        
        thread = threading.Thread(target=load)
        thread.daemon = True
        thread.start()
    
    def select_image(self):
        """เลือกรูปภาพ"""
        file_path = filedialog.askopenfilename(
            title="เลือกรูปช้าง",
            filetypes=[
                ("รูปภาพ", "*.jpg *.jpeg *.png *.bmp"),
                ("ทุกไฟล์", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.identify_btn.config(state=tk.NORMAL)
            self.update_status(f"เลือกรูป: {os.path.basename(file_path)}")
            self.clear_results()
    
    def display_image(self, image_path):
        """แสดงรูปภาพ"""
        try:
            image = Image.open(image_path)
            # ปรับขนาดให้พอดี
            image.thumbnail((400, 400), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo
        except Exception as e:
            self.image_label.config(text=f"ไม่สามารถแสดงรูป:\n{str(e)}")
    
    def clear_results(self):
        """ล้างผลลัพธ์"""
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", "รอการระบุตัวช้าง...\n")
        self.result_text.config(state=tk.DISABLED)
    
    def identify_elephant(self):
        """ระบุตัวช้าง"""
        if not self.current_image_path:
            messagebox.showwarning("คำเตือน", "กรุณาเลือกรูปภาพก่อน")
            return
        
        if not self.identifier:
            messagebox.showerror("ข้อผิดพลาด", "ระบบยังไม่พร้อมใช้งาน")
            return
        
        self.identify_btn.config(state=tk.DISABLED)
        self.select_btn.config(state=tk.DISABLED)
        self.update_status("กำลังวิเคราะห์...")
        
        thread = threading.Thread(target=self.run_identification)
        thread.daemon = True
        thread.start()
    
    def run_identification(self):
        """รันการระบุตัวช้าง"""
        import time
        
        try:
            start_time = time.time()
            threshold = self.threshold_var.get()
            
            result = self.identifier.identify_with_yolo(
                image_path=self.current_image_path,
                threshold=threshold
            )
            
            elapsed_time = time.time() - start_time
            
            self.root.after(0, lambda: self.display_results(result, elapsed_time))
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.show_error(str(e)))
    
    def display_results(self, result, elapsed_time):
        """แสดงผลลัพธ์"""
        try:
            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete("1.0", tk.END)
            
            if result and result.get('success'):
                is_unknown = result.get('is_unknown', False)
                elephant_name = result.get('elephant_name', 'ไม่ทราบ')
                confidence = result.get('confidence', 0.0)
                num_ears = result.get('num_ears', 0)
                
                self.result_text.insert(tk.END, "=" * 40 + "\n")
                self.result_text.insert(tk.END, "ผลการระบุตัวช้าง\n")
                self.result_text.insert(tk.END, "=" * 40 + "\n\n")
                
                if is_unknown:
                    self.result_text.insert(tk.END, "❓ UNKNOWN ELEPHANT ❓\n")
                    self.result_text.insert(tk.END, "ไม่พบข้อมูลช้างในระบบ\n\n")
                    self.result_text.insert(tk.END, f"สาเหตุ: ความเชื่อมั่นสูงสุดเพียง {confidence:.1f}%\n")
                    self.result_text.insert(tk.END, f"        (ต้องการมากกว่า {self.threshold_var.get()*100:.0f}%)\n\n")
                    self.result_text.insert(tk.END, f"จำนวนหูที่ตรวจพบ: {num_ears} หู\n\n")

                    # แสดงช้างที่ใกล้เคียงที่สุด
                    all_matches = result.get('all_matches', [])
                    if all_matches:
                        self.result_text.insert(tk.END, "ช้างที่ใกล้เคียงที่สุด:\n")
                        for i, match in enumerate(all_matches[:3], 1):
                            name = match.get('name', 'N/A')
                            sim = match.get('similarity', 0) * 100
                            self.result_text.insert(tk.END, f"  {i}. {name}: {sim:.1f}%\n")
                        self.result_text.insert(tk.END, "\n")

                    self.result_text.insert(tk.END, "💡 แนะนำ:\n")
                    self.result_text.insert(tk.END, "• ลดค่า threshold ถ้าต้องการผ่อนปรน\n")
                    self.result_text.insert(tk.END, "• หรือเพิ่มช้างตัวนี้เข้าระบบ\n")
                    self.update_status("❓ ช้างไม่อยู่ในระบบ (Unknown)")
                else:
                    self.result_text.insert(tk.END, f"ชื่อช้าง: {elephant_name}\n\n")
                    self.result_text.insert(tk.END, f"ความเชื่อมั่น: {confidence:.1f}%\n")
                    self.result_text.insert(tk.END, f"จำนวนหูที่ตรวจพบ: {num_ears}\n")
                    
                    metadata = result.get('metadata', {})
                    if metadata:
                        self.result_text.insert(tk.END, "\nข้อมูลเพิ่มเติม:\n")
                        for key, value in metadata.items():
                            self.result_text.insert(tk.END, f"- {key}: {value}\n")
                    
                    self.update_status(f"พบช้าง: {elephant_name} ({confidence:.1f}%)")
                
                self.result_text.insert(tk.END, f"\nเวลาที่ใช้: {elapsed_time:.2f} วินาที\n")
                
            else:
                self.result_text.insert(tk.END, "ไม่พบช้างในรูปภาพ\n\n")
                error = result.get('error', 'ไม่ทราบสาเหตุ') if result else 'ไม่ทราบสาเหตุ'
                self.result_text.insert(tk.END, f"เหตุผล: {error}\n")
                self.update_status("ไม่พบช้างในรูปภาพ")
            
            self.result_text.config(state=tk.DISABLED)
            
        except Exception as e:
            self.show_error(str(e))
        
        finally:
            self.identify_btn.config(state=tk.NORMAL)
            self.select_btn.config(state=tk.NORMAL)
    
    def add_elephant(self):
        """เพิ่มช้างใหม่"""
        try:
            if self.identifier is None:
                messagebox.showinfo(
                    "กรุณารอสักครู่",
                    "ระบบกำลังโหลด กรุณารอสักครู่"
                )
                return
            
            dialog = AddElephantDialog(
                self.root,
                hog_extractor=self.identifier.hog_extractor,
                database_path=self.database_path
            )
            
            self.root.wait_window(dialog)
            
            # โหลดฐานข้อมูลใหม่
            self.update_status("กำลังโหลดฐานข้อมูลใหม่...")
            self.identifier.load_database()
            self.update_status("โหลดฐานข้อมูลสำเร็จ")
            
        except Exception as e:
            messagebox.showerror("ข้อผิดพลาด", f"ไม่สามารถเพิ่มช้าง:\n{str(e)}")
    
    def show_error(self, error_msg):
        """แสดงข้อผิดพลาด"""
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "เกิดข้อผิดพลาด\n\n")
        self.result_text.insert(tk.END, f"{error_msg}\n")
        self.result_text.config(state=tk.DISABLED)
        
        self.update_status("เกิดข้อผิดพลาด")
        self.identify_btn.config(state=tk.NORMAL)
        self.select_btn.config(state=tk.NORMAL)
        
        messagebox.showerror("ข้อผิดพลาด", error_msg)
    
    def update_status(self, message):
        """อัพเดทสถานะ"""
        self.status_bar.config(text=message)
        self.root.update()


def main():
    """เริ่มโปรแกรม"""
    root = tk.Tk()
    app = ElephantGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
