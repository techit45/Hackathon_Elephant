#!/usr/bin/env python3
"""
Dialog สำหรับเพิ่มช้างเข้าฐานข้อมูล
ใช้กับ elephant_gui.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import os
import json
import pickle
from typing import List, Optional
from datetime import datetime
from pathlib import Path


class AddElephantDialog(tk.Toplevel):
    """
    Dialog สำหรับเพิ่มช้างใหม่เข้าฐานข้อมูล
    """
    
    def __init__(self, parent, hog_extractor, database_path: str = "data/elephant_database"):
        """
        Initialize dialog
        
        Args:
            parent: Parent window
            hog_extractor: HOG feature extractor instance
            database_path: Path to elephant database
        """
        super().__init__(parent)
        
        self.parent = parent
        self.hog_extractor = hog_extractor
        self.database_path = database_path
        self.json_path = os.path.join(database_path, "elephants.json")
        
        self.ear_images = []  # List of selected ear images
        self.ear_thumbnails = []  # Thumbnails for display
        
        self.title("➕ เพิ่มช้างเข้าฐานข้อมูล")
        self.geometry("800x550")  # ลดความสูงลง
        self.configure(bg="#f0f0f0")
        
        # Make dialog modal
        self.transient(parent)
        self.grab_set()
        
        self._create_widgets()
        
        # Center dialog
        self.update_idletasks()
        x = (self.winfo_screenwidth() // 2) - (self.winfo_width() // 2)
        y = (self.winfo_screenheight() // 2) - (self.winfo_height() // 2)
        self.geometry(f"+{x}+{y}")
    
    def _create_widgets(self):
        """สร้าง widgets ทั้งหมด"""
        
        # Title
        title_frame = tk.Frame(self, bg="#2196F3", height=60)
        title_frame.pack(fill="x")
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame,
            text="🐘 เพิ่มช้างเข้าฐานข้อมูล",
            font=("Arial", 18, "bold"),
            bg="#2196F3",
            fg="white"
        )
        title_label.pack(pady=15)
        
        # Main content
        content_frame = tk.Frame(self, bg="#f0f0f0")
        content_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # 1. ข้อมูลพื้นฐาน
        info_frame = tk.LabelFrame(
            content_frame,
            text="📋 ข้อมูลพื้นฐาน",
            font=("Arial", 12, "bold"),
            bg="#f0f0f0",
            fg="#333"
        )
        info_frame.pack(fill="x", pady=(0, 10))
        
        # Name (เลือกชื่อเดิมหรือพิมพ์ชื่อใหม่!)
        name_frame = tk.Frame(info_frame, bg="#f0f0f0")
        name_frame.pack(fill="x", padx=10, pady=15)
        
        tk.Label(
            name_frame,
            text="🐘 ชื่อช้าง *:",
            font=("Arial", 14, "bold"),
            bg="#f0f0f0",
            width=12,
            anchor="w"
        ).pack(side="left")
        
        # Get existing elephant names
        existing_names = self._get_existing_elephant_names()
        
        # Use Combobox to allow selection or new input
        self.name_var = tk.StringVar()
        self.name_combo = ttk.Combobox(
            name_frame,
            textvariable=self.name_var,
            values=existing_names,
            font=("Arial", 14),
            width=38
        )
        self.name_combo.pack(side="left", padx=5)
        self.name_combo.focus()  # Auto focus
        
        # Add hint label
        hint_label = tk.Label(
            info_frame,
            text="💡 เลือกชื่อที่มีอยู่เพื่อเพิ่มรูปหูให้ช้างเดิม หรือพิมพ์ชื่อใหม่เพื่อสร้างช้างตัวใหม่",
            font=("Arial", 9, "italic"),
            bg="#f0f0f0",
            fg="#666"
        )
        hint_label.pack(pady=(0, 10))
        
        # 2. รูปภาพหู
        ear_frame = tk.LabelFrame(
            content_frame,
            text="📸 รูปภาพหูช้าง (อย่างน้อย 1 รูป) *",
            font=("Arial", 12, "bold"),
            bg="#f0f0f0",
            fg="#333"
        )
        ear_frame.pack(fill="both", expand=True, pady=(0, 10))
        
        # Buttons
        button_frame = tk.Frame(ear_frame, bg="#f0f0f0")
        button_frame.pack(pady=10)
        
        add_img_btn = tk.Button(
            button_frame,
            text="📁 เลือกรูปภาพ",
            font=("Arial", 11, "bold"),
            bg="#4CAF50",
            fg="white",
            activebackground="#45a049",
            activeforeground="white",
            command=self._add_ear_images,
            cursor="hand2",
            padx=15,
            pady=10
        )
        add_img_btn.pack(side="left", padx=5)
        
        add_folder_btn = tk.Button(
            button_frame,
            text="📂 เลือกโฟล์เดอร์",
            font=("Arial", 11, "bold"),
            bg="#2196F3",
            fg="white",
            activebackground="#0b7dda",
            activeforeground="white",
            command=self._add_folder_images,
            cursor="hand2",
            padx=15,
            pady=10
        )
        add_folder_btn.pack(side="left", padx=5)
        
        clear_img_btn = tk.Button(
            button_frame,
            text="🗑️ ล้างรูปทั้งหมด",
            font=("Arial", 11),
            bg="#f44336",
            fg="white",
            activebackground="#da190b",
            activeforeground="white",
            command=self._clear_images,
            cursor="hand2",
            padx=15,
            pady=10
        )
        clear_img_btn.pack(side="left", padx=5)
        
        # Image display area
        self.image_canvas = tk.Canvas(ear_frame, bg="white", height=200)
        self.image_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        
        # Status label
        self.status_label = tk.Label(
            ear_frame,
            text="ยังไม่มีรูปภาพ",
            font=("Arial", 10, "italic"),
            bg="#f0f0f0",
            fg="#666"
        )
        self.status_label.pack(pady=5)
        
        # 3. Action buttons
        action_frame = tk.Frame(content_frame, bg="#f0f0f0")
        action_frame.pack(fill="x")
        
        save_btn = tk.Button(
            action_frame,
            text="💾 บันทึกข้อมูล",
            font=("Arial", 12, "bold"),
            bg="#2196F3",
            fg="white",
            activebackground="#0b7dda",
            activeforeground="white",
            command=self._save_elephant,
            cursor="hand2",
            padx=30,
            pady=15
        )
        save_btn.pack(side="left", expand=True, padx=5)
        
        cancel_btn = tk.Button(
            action_frame,
            text="❌ ยกเลิก",
            font=("Arial", 12),
            bg="#757575",
            fg="white",
            activebackground="#616161",
            activeforeground="white",
            command=self.destroy,
            cursor="hand2",
            padx=30,
            pady=15
        )
        cancel_btn.pack(side="left", expand=True, padx=5)
    
    def _add_ear_images(self):
        """เพิ่มรูปภาพหู (เลือกได้หลายๆ รูป)"""
        files = filedialog.askopenfilenames(
            title="เลือกรูปภาพหูช้าง (สามารถเลือกได้หลายรูป)",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
        
        if not files:
            return
        
        added_count = 0
        failed_count = 0
        
        for file_path in files:
            try:
                # Load image
                image = cv2.imread(file_path)
                if image is None:
                    failed_count += 1
                    continue
                
                # Add to list
                self.ear_images.append(file_path)
                
                # Create thumbnail
                thumbnail = self._create_thumbnail(image, size=(150, 150))
                self.ear_thumbnails.append(thumbnail)
                
                added_count += 1
            
            except Exception as e:
                failed_count += 1
                print(f"Error loading {file_path}: {e}")
        
        # Update display
        self._update_image_display()
        
        # Show summary
        if added_count > 0:
            msg = f"✅ เพิ่มรูปภาพสำเร็จ {added_count} รูป"
            if failed_count > 0:
                msg += f"\n⚠️ ไม่สามารถโหลด {failed_count} รูป"
            self.status_label.config(text=msg, fg="#4CAF50")
    
    def _add_folder_images(self):
        """เพิ่มรูปภาพจากโฟล์เดอร์"""
        folder_path = filedialog.askdirectory(
            title="เลือกโฟล์เดอร์ที่มีรูปภาพหูช้าง"
        )
        
        if not folder_path:
            return
        
        # Get all image files from folder
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file)
            if os.path.isfile(file_path):
                ext = os.path.splitext(file)[1].lower()
                if ext in image_extensions:
                    image_files.append(file_path)
        
        if not image_files:
            messagebox.showinfo("ไม่พบรูปภาพ", f"ไม่พบไฟล์รูปภาพในโฟล์เดอร์ที่เลือก")
            return
        
        # Ask for confirmation
        if not messagebox.askyesno(
            "ยืนยัน",
            f"พบรูปภาพ {len(image_files)} ไฟล์ในโฟล์เดอร์\n\n"
            f"ต้องการเพิ่มทั้งหมดหรือไม่?"
        ):
            return
        
        # Add all images
        added_count = 0
        failed_count = 0
        
        for file_path in image_files:
            try:
                # Load image
                image = cv2.imread(file_path)
                if image is None:
                    failed_count += 1
                    continue
                
                # Add to list
                self.ear_images.append(file_path)
                
                # Create thumbnail
                thumbnail = self._create_thumbnail(image, size=(150, 150))
                self.ear_thumbnails.append(thumbnail)
                
                added_count += 1
            
            except Exception as e:
                failed_count += 1
                print(f"Error loading {file_path}: {e}")
        
        # Update display
        self._update_image_display()
        
        # Show summary
        msg = f"✅ เพิ่มรูปภาพจากโฟล์เดอร์สำเร็จ {added_count} รูป"
        if failed_count > 0:
            msg += f"\n⚠️ ไม่สามารถโหลด {failed_count} รูป"
        
        messagebox.showinfo("เสร็จสิ้น", msg)
    
    def _create_thumbnail(self, image: any, size: tuple) -> ImageTk.PhotoImage:
        """สร้าง thumbnail"""
        # Convert BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize
        h, w = image.shape[:2]
        aspect = w / h
        if aspect > 1:
            new_w = size[0]
            new_h = int(new_w / aspect)
        else:
            new_h = size[1]
            new_w = int(new_h * aspect)
        
        resized = cv2.resize(rgb, (new_w, new_h))
        
        # Convert to PIL
        pil_image = Image.fromarray(resized)
        
        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(pil_image)
        
        return photo
    
    def _update_image_display(self):
        """แสดงรูปภาพทั้งหมด"""
        self.image_canvas.delete("all")
        
        if not self.ear_thumbnails:
            self.status_label.config(text="ยังไม่มีรูปภาพ")
            return
        
        # Display thumbnails
        x_offset = 10
        y_offset = 10
        
        for i, thumbnail in enumerate(self.ear_thumbnails):
            # Display image
            self.image_canvas.create_image(x_offset, y_offset, anchor="nw", image=thumbnail)
            
            # Label
            label_text = f"หู #{i+1}"
            self.image_canvas.create_text(
                x_offset + 75,
                y_offset + 160,
                text=label_text,
                font=("Arial", 10, "bold"),
                fill="#333"
            )
            
            x_offset += 170
            
            # New row
            if (i + 1) % 4 == 0:
                x_offset = 10
                y_offset += 190
        
        # Update status
        self.status_label.config(
            text=f"✅ เลือกรูปภาพแล้ว {len(self.ear_images)} รูป",
            fg="#4CAF50"
        )
    
    def _clear_images(self):
        """ล้างรูปภาพทั้งหมด"""
        if not self.ear_images:
            return
        
        if messagebox.askyesno("ยืนยัน", "ต้องการล้างรูปภาพทั้งหมดหรือไม่?"):
            self.ear_images.clear()
            self.ear_thumbnails.clear()
            self._update_image_display()
    
    def _validate_inputs(self) -> bool:
        """ตรวจสอบข้อมูล"""
        # Check name
        if not self.name_var.get().strip():
            messagebox.showwarning("คำเตือน", "กรุณาใส่ชื่อช้าง")
            return False
        
        # Check images
        if not self.ear_images:
            messagebox.showwarning("คำเตือน", "กรุณาเลือกรูปภาพหูอย่างน้อย 1 รูป")
            return False
        
        return True
    
    def _get_existing_elephant_names(self) -> list:
        """ดึงชื่อช้างที่มีอยู่ในฐานข้อมูล"""
        try:
            if not os.path.exists(self.json_path):
                return []
            
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not data.get('elephants'):
                return []
            
            # Get unique names
            names = [elephant.get('name', '') for elephant in data['elephants']]
            return sorted(list(set(filter(None, names))))
        
        except Exception as e:
            print(f"Error getting elephant names: {e}")
            return []
    
    def _find_elephant_by_name(self, name: str) -> Optional[dict]:
        """ค้นหาช้างจากชื่อ"""
        try:
            if not os.path.exists(self.json_path):
                return None
            
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not data.get('elephants'):
                return None
            
            # Find by name
            for elephant in data['elephants']:
                if elephant.get('name', '').strip().lower() == name.strip().lower():
                    return elephant
            
            return None
        
        except Exception as e:
            print(f"Error finding elephant: {e}")
            return None
    
    def _get_next_elephant_id(self) -> str:
        """หา ID ถัดไปสำหรับช้างใหม่"""
        try:
            if not os.path.exists(self.json_path):
                return "ELE_0000"
            
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not data.get('elephants'):
                return "ELE_0000"
            
            # Find max ID
            max_id = 0
            for elephant in data['elephants']:
                elephant_id = elephant.get('id', 'ELE_0000')
                num = int(elephant_id.split('_')[1])
                max_id = max(max_id, num)
            
            return f"ELE_{max_id + 1:04d}"
        
        except Exception as e:
            print(f"Error getting next ID: {e}")
            return "ELE_0000"
    
    def _save_elephant(self):
        """บันทึกข้อมูลช้าง"""
        # Validate
        if not self._validate_inputs():
            return
        
        try:
            # Show progress
            progress = tk.Toplevel(self)
            progress.title("กำลังบันทึก...")
            progress.geometry("400x150")
            progress.transient(self)
            progress.grab_set()
            
            # Center progress window
            progress.update_idletasks()
            x = (progress.winfo_screenwidth() // 2) - (progress.winfo_width() // 2)
            y = (progress.winfo_screenheight() // 2) - (progress.winfo_height() // 2)
            progress.geometry(f"+{x}+{y}")
            
            tk.Label(
                progress,
                text="🐘 กำลังบันทึกข้อมูลช้าง...",
                font=("Arial", 14, "bold")
            ).pack(pady=20)
            
            progress_bar = ttk.Progressbar(
                progress,
                length=350,
                mode='determinate'
            )
            progress_bar.pack(pady=10)
            
            status_label = tk.Label(
                progress,
                text="กำลังเตรียมข้อมูล...",
                font=("Arial", 10)
            )
            status_label.pack(pady=5)
            
            progress.update()
            
            # Get data (เฉพาะชื่อช้าง!)
            elephant_name = self.name_var.get().strip()
            
            # Check if elephant exists
            existing_elephant = self._find_elephant_by_name(elephant_name)
            
            if existing_elephant:
                # Adding ears to existing elephant
                elephant_id = existing_elephant['id']
                is_new = False
                status_label.config(text=f"พบช้าง: {elephant_name} (ID: {elephant_id})")
                # Get current max ear number
                current_ears = existing_elephant.get('ear_features', [])
                start_ear_num = len(current_ears) + 1
            else:
                # Creating new elephant
                elephant_id = self._get_next_elephant_id()
                is_new = True
                status_label.config(text=f"สร้างช้างใหม่: {elephant_name} (ID: {elephant_id})")
                start_ear_num = 1
            
            progress_bar['value'] = 10
            progress.update()
            
            # Create database dir if not exists
            os.makedirs(self.database_path, exist_ok=True)
            
            # Process each ear image
            ear_features_list = []
            total_images = len(self.ear_images)
            
            for i, image_path in enumerate(self.ear_images):
                ear_num = start_ear_num + i
                status_label.config(text=f"กำลังประมวลผลรูปที่ {i+1}/{total_images}...")
                progress.update()
                
                # Load image
                image = cv2.imread(image_path)
                
                # Save image to database
                ear_filename = f"{elephant_id}_ear_{ear_num}.jpg"
                ear_save_path = os.path.join(self.database_path, ear_filename)
                cv2.imwrite(ear_save_path, image)
                
                # Extract features
                features = self.hog_extractor.extract_ear_patterns(image)
                
                # Save features
                features_filename = f"{elephant_id}_ear_{ear_num}_features.pkl"
                features_save_path = os.path.join(self.database_path, features_filename)
                
                with open(features_save_path, 'wb') as f:
                    pickle.dump(features['hog_features'], f)
                
                # Add to list
                ear_features_list.append({
                    "ear_number": ear_num,
                    "image_path": f"elephant_database/{ear_filename}",
                    "features_path": f"elephant_database/{features_filename}"
                })
                
                # Update progress
                progress_bar['value'] = 10 + (80 * (i + 1) / total_images)
                progress.update()
            
            # Load or create JSON
            if os.path.exists(self.json_path):
                with open(self.json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            else:
                data = {'elephants': []}
            
            # Update or add elephant
            if is_new:
                # Add new elephant
                new_elephant = {
                    "id": elephant_id,
                    "name": elephant_name,
                    "added_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "ear_features": ear_features_list
                }
                data['elephants'].append(new_elephant)
                action_msg = "เพิ่มช้างใหม่"
            else:
                # Update existing elephant
                for elephant in data['elephants']:
                    if elephant['id'] == elephant_id:
                        # Append new ear features
                        elephant['ear_features'].extend(ear_features_list)
                        elephant['updated_date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        break
                action_msg = "เพิ่มรูปหู"
            
            # Save JSON
            status_label.config(text="กำลังบันทึกข้อมูล...")
            progress_bar['value'] = 95
            progress.update()
            
            with open(self.json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            
            # Done
            progress_bar['value'] = 100
            status_label.config(text="✅ บันทึกสำเร็จ!")
            progress.update()
            
            # Close progress
            progress.after(1000, progress.destroy)
            
            # Show success message
            total_ears = start_ear_num + len(ear_features_list) - 1 if not is_new else len(ear_features_list)
            messagebox.showinfo(
                "สำเร็จ",
                f"✅ {action_msg}สำเร็จ!\n"
                f"ชื่อ: {elephant_name}\n"
                f"ID: {elephant_id}\n"
                f"{'เพิ่ม' if not is_new else 'จำนวน'}รูปหู: {len(ear_features_list)} รูป\n"
                f"รวมทั้งหมด: {total_ears} รูป"
            )
            
            # Close dialog
            self.destroy()
        
        except Exception as e:
            messagebox.showerror("ข้อผิดพลาด", f"ไม่สามารถบันทึกข้อมูล: {str(e)}")
            if 'progress' in locals():
                progress.destroy()


if __name__ == "__main__":
    print("This is a dialog module. Use with elephant_gui.py")
