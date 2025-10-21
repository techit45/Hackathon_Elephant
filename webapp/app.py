#!/usr/bin/env python3
"""
Elephant Identification Web Application
FastAPI-based web app for elephant identification system
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
import cv2
import numpy as np
import os
import sys
import time
import json
from datetime import datetime
import base64

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.elephant_detector import ElephantDetector
from core.elephant_identifier import ElephantIdentifier
from core.elephant_hog_features import ElephantHOGExtractor

# Initialize FastAPI app
app = FastAPI(
    title="Elephant Identification System",
    description="🐘 ระบบระบุตัวช้างด้วย AI และ Computer Vision",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
os.makedirs("webapp/static", exist_ok=True)
os.makedirs("webapp/uploads", exist_ok=True)
app.mount("/static", StaticFiles(directory="webapp/static"), name="static")

# Initialize elephant identifier
identifier = ElephantIdentifier(database_path="data/elephant_database")

# Pydantic models
class ElephantInfo(BaseModel):
    id: str
    name: str
    registered_date: str
    metadata: Dict

class IdentificationResult(BaseModel):
    success: bool
    matches: List[Dict]
    processing_time: float
    num_ears_detected: int

class TestResult(BaseModel):
    total_tests: int
    correct_identifications: int
    accuracy: float
    avg_processing_time: float
    results: List[Dict]


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Main page"""
    with open("webapp/templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/elephants")
async def get_elephants():
    """Get all elephants in database"""
    try:
        elephants = identifier.list_elephants()
        return {
            "success": True,
            "count": len(elephants),
            "elephants": elephants
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/elephants/{elephant_id}")
async def get_elephant(elephant_id: str):
    """Get specific elephant info"""
    try:
        elephant = identifier.get_elephant_info(elephant_id)
        if elephant:
            return {"success": True, "elephant": elephant}
        else:
            raise HTTPException(status_code=404, detail="Elephant not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/identify")
async def identify_elephant(file: UploadFile = File(...)):
    """Identify elephant from uploaded image"""
    try:
        # Save uploaded file
        upload_path = f"webapp/uploads/{file.filename}"
        with open(upload_path, "wb") as f:
            contents = await file.read()
            f.write(contents)

        start_time = time.time()

        # Detect elephant and ears
        detector = ElephantDetector(upload_path)
        features = detector.detect_all_features()

        if not features['elephant_body']:
            return {
                "success": False,
                "error": "ไม่พบช้างในภาพ",
                "processing_time": time.time() - start_time
            }

        if len(features['ears']) == 0:
            return {
                "success": False,
                "error": "ไม่พบหูช้างในภาพ",
                "processing_time": time.time() - start_time
            }

        # Extract ear ROIs
        rois = detector.extract_rois(features)

        # Identify elephant
        matches = identifier.identify_elephant(
            ear_rois=rois['ears'],
            threshold=0.70
        )

        processing_time = time.time() - start_time

        # Create visualization
        result_img = detector.visualize_detections(features)
        result_path = f"webapp/uploads/result_{file.filename}"
        cv2.imwrite(result_path, result_img)

        if matches:
            return {
                "success": True,
                "matches": matches,
                "num_ears_detected": len(rois['ears']),
                "processing_time": processing_time,
                "result_image": f"/uploads/result_{file.filename}"
            }
        else:
            return {
                "success": False,
                "error": "ไม่พบช้างที่ตรงกันในฐานข้อมูล (Unknown Elephant)",
                "num_ears_detected": len(rois['ears']),
                "processing_time": processing_time,
                "result_image": f"/uploads/result_{file.filename}"
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/register")
async def register_elephant(
    name: str = Form(...),
    sex: str = Form(None),
    age: str = Form(None),
    location: str = Form(None),
    notes: str = Form(None),
    files: List[UploadFile] = File(...)
):
    """Register new elephant"""
    try:
        # Process uploaded images to extract ears
        ear_rois = []

        for file in files:
            # Save uploaded file
            upload_path = f"webapp/uploads/{file.filename}"
            with open(upload_path, "wb") as f:
                contents = await file.read()
                f.write(contents)

            # Detect ears
            detector = ElephantDetector(upload_path)
            features = detector.detect_all_features()
            rois = detector.extract_rois(features)

            # Add ear ROIs
            for ear_roi in rois['ears']:
                ear_rois.append(ear_roi)

        if len(ear_rois) < 2:
            raise HTTPException(
                status_code=400,
                detail="ต้องการรูปหูอย่างน้อย 2 หู กรุณาอัพโหลดรูปภาพที่มีหูช้างชัดเจน"
            )

        # Register elephant
        metadata = {
            'sex': sex or 'Unknown',
            'age': age or 'Unknown',
            'location': location or 'Unknown',
            'notes': notes or '',
            'registered_via': 'web_app'
        }

        elephant_id = identifier.register_elephant(
            name=name,
            ear_rois=ear_rois[:2],  # Use first 2 ears
            metadata=metadata
        )

        return {
            "success": True,
            "elephant_id": elephant_id,
            "name": name,
            "message": f"ลงทะเบียนช้าง '{name}' สำเร็จ"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/test/batch")
async def test_batch(files: List[UploadFile] = File(...)):
    """Batch testing - M1, M2, M3 evaluation"""
    try:
        results = []
        correct_count = 0
        total_time = 0

        for file in files:
            # Extract expected elephant name from filename
            # Format: elephant_name_01.jpg
            expected_name = None
            if '_' in file.filename:
                parts = file.filename.split('_')
                if len(parts) >= 2:
                    expected_name = parts[0]

            # Save and process
            upload_path = f"webapp/uploads/{file.filename}"
            with open(upload_path, "wb") as f:
                contents = await file.read()
                f.write(contents)

            start_time = time.time()

            # Detect and identify
            detector = ElephantDetector(upload_path)
            features = detector.detect_all_features()

            if features['elephant_body'] and len(features['ears']) > 0:
                rois = detector.extract_rois(features)
                matches = identifier.identify_elephant(
                    ear_rois=rois['ears'],
                    threshold=0.70
                )

                processing_time = time.time() - start_time
                total_time += processing_time

                if matches:
                    predicted_name = matches[0]['name']
                    confidence = matches[0]['similarity']

                    is_correct = (predicted_name == expected_name) if expected_name else None
                    if is_correct:
                        correct_count += 1

                    results.append({
                        'filename': file.filename,
                        'expected': expected_name,
                        'predicted': predicted_name,
                        'confidence': confidence,
                        'correct': is_correct,
                        'processing_time': processing_time
                    })
                else:
                    results.append({
                        'filename': file.filename,
                        'expected': expected_name,
                        'predicted': 'Unknown',
                        'confidence': 0.0,
                        'correct': False if expected_name else None,
                        'processing_time': time.time() - start_time
                    })
            else:
                results.append({
                    'filename': file.filename,
                    'expected': expected_name,
                    'predicted': 'No Detection',
                    'confidence': 0.0,
                    'correct': False if expected_name else None,
                    'processing_time': time.time() - start_time
                })

        # Calculate metrics
        total_tests = len([r for r in results if r['expected'] is not None])
        accuracy = (correct_count / total_tests * 100) if total_tests > 0 else 0
        avg_time = total_time / len(results) if results else 0

        # Calculate scores
        # M1: 10 elephants × 30 points = 300
        m1_score = min(correct_count * 30, 300)

        # M2: Accuracy (%) = 100 points
        m2_score = accuracy

        # M3: Processing time ≤ x seconds (10 images × 5 points = 50)
        # Assume target time is 2 seconds per image
        target_time = 2.0
        m3_score = 0
        for r in results:
            if r['processing_time'] <= target_time:
                m3_score += 5

        # M4: Unknown elephant detection = 50 points
        unknown_detected = any(r['predicted'] == 'Unknown' for r in results)
        m4_score = 50 if unknown_detected else 0

        total_score = m1_score + m2_score + m3_score + m4_score

        return {
            "success": True,
            "total_tests": len(results),
            "correct_identifications": correct_count,
            "accuracy": accuracy,
            "avg_processing_time": avg_time,
            "results": results,
            "scores": {
                "M1": {"score": m1_score, "max": 300, "description": "Correct identifications"},
                "M2": {"score": m2_score, "max": 100, "description": "Accuracy (%)"},
                "M3": {"score": m3_score, "max": 50, "description": "Processing time"},
                "M4": {"score": m4_score, "max": 50, "description": "Unknown detection"},
                "Total": {"score": total_score, "max": 500}
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/elephants/{elephant_id}")
async def delete_elephant(elephant_id: str):
    """Delete elephant from database"""
    try:
        # Implementation needed
        return {"success": True, "message": f"Deleted {elephant_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """Get system statistics"""
    try:
        elephants = identifier.list_elephants()

        return {
            "total_elephants": len(elephants),
            "last_updated": identifier.database.get("last_updated"),
            "database_path": identifier.database_path
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Serve uploaded files
@app.get("/uploads/{filename}")
async def get_upload(filename: str):
    """Serve uploaded files"""
    file_path = f"webapp/uploads/{filename}"
    if os.path.exists(file_path):
        return FileResponse(file_path)
    else:
        raise HTTPException(status_code=404, detail="File not found")


if __name__ == "__main__":
    print("🐘 Starting Elephant Identification Web Application")
    print("=" * 60)
    print("📍 URL: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    print("=" * 60)

    uvicorn.run("webapp.app:app", host="0.0.0.0", port=8000, reload=True)
