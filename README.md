# Chapter 6: การพัฒนาโปรแกรมฝั่งลูกข่ายและประเด็นที่เกี่ยวข้อง

- **ชื่อ-นามสกุล:** สุดเขต วรรณโพธิ์
- **รหัสนักศึกษา:** 6714951012

## โครงสร้างโฟลเดอร์
```text
Ch6/
├── cars.json          # แบบฝึกหัดที่ 1: ข้อมูลรถยนต์
├── cars.html          # แบบฝึกหัดที่ 1: หน้าเว็บขายรถยนต์
├── mobilenet.html     # แบบฝึกหัดที่ 2: TensorFlow.js + MobileNet
├── fashion.py         # แบบฝึกหัดที่ 3: YOLOS-Fashionpedia
├── requirements.txt   # ไลบรารีของแบบฝึกหัดที่ 3
├── README.md
└── homework/
    ├── app.py         # Homework: OWL-ViT
    ├── requirements.txt
    └── screenshots/
```

## เตรียมสภาพแวดล้อม (ทำครั้งเดียว)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

---

## แบบฝึกหัดที่ 1: เว็บไซต์ขายรถยนต์ (Fetch JSON)
**แนวคิด:** ฝั่งลูกข่ายดึงข้อมูลจากไฟล์ JSON ด้วย `fetch()` แล้วสร้างการ์ดรถยนต์ใน HTML แบบไดนามิก

**การทำงาน**
1. `cars.html` เรียก `fetch('cars.json')` และแปลงผลเป็น JSON
2. วนลูปรถแต่ละคัน สร้าง `<div class="car-card">` ที่มีรูป ชื่อ รายละเอียด และราคา
3. ถ้าโหลดไม่สำเร็จ แสดง error ใน console ผ่าน `.catch()`

**วิธีรัน** (ต้องใช้ local server ไม่เช่นนั้นเบราว์เซอร์จะบล็อก CORS)
```bash
python -m http.server 8000
```
เปิด http://localhost:8000/cars.html

**ผลลัพธ์:** ![Ex1]
(<img width="1919" height="1079" alt="Screenshot 2026-12-18 123954" src="https://github.com/user-attachments/assets/141681a3-015b-4485-b45e-81eff9b53638" />)

---

## แบบฝึกหัดที่ 2: จำแนกภาพบนเบราว์เซอร์ด้วย TensorFlow.js
**โมเดล:** MobileNet V2 (ImageNet) จาก TensorFlow Hub, ทำงานบนเบราว์เซอร์โดยไม่ต้องมี API ฝั่งเซิร์ฟเวอร์

**การทำงาน**
1. โหลดโมเดลด้วย `tf.loadGraphModel(...)`
2. ผู้ใช้อัปโหลดภาพ แล้วย่อเป็น 224x224 และ normalize
3. ส่งเข้าโมเดล เลือกคลาสที่ความน่าจะเป็นสูงสุด
4. แสดงชื่อคลาสและค่าความมั่นใจ (%)

**วิธีรัน**
```bash
python -m http.server 8000
```
เปิด http://localhost:8000/mobilenet.html แล้วอัปโหลดภาพ

**ผลลัพธ์:** ![Ex2]
(<img width="1919" height="1079" alt="Screenshot 2026-12-18 124246" src="https://github.com/user-attachments/assets/6ea4a34b-1e5e-4a64-a2c1-b67ecad2674f" />)

---

## แบบฝึกหัดที่ 3: ตรวจจับเสื้อผ้าด้วย YOLOS-Fashionpedia
**โมเดล:** [valentinafeve/yolos-fashionpedia](https://huggingface.co/valentinafeve/yolos-fashionpedia) (ตรวจจับ 46 หมวดเสื้อผ้าและเครื่องประดับ)

**การทำงาน**
1. โหลด `AutoImageProcessor` และ `AutoModelForObjectDetection`
2. อ่านภาพจากกล้องด้วย OpenCV แล้วแปลง BGR เป็น RGB
3. ส่งเข้าโมเดล ใช้ threshold 0.7
4. วาดกรอบและชื่อคลาสพร้อมคะแนนบนภาพ กด `q` เพื่อออก

**วิธีรัน**
```bash
pip install -r requirements.txt
python fashion.py
```

**ผลลัพธ์:** ![Ex3]
(<img width="1919" height="1079" alt="Screenshot 2026-12-18 121908" src="https://github.com/user-attachments/assets/9a29b463-015d-497b-ba62-f0d510640bf3" />)

---

## Homework: ตรวจจับวัตถุตามข้อความที่พิมพ์ด้วย OWL-ViT
**โมเดล:** OWL-ViT (`google/owlvit-base-patch32`) โมเดล Open-Vocabulary / Zero-shot Object Detection
- Hugging Face: https://huggingface.co/google/owlvit-base-patch32

**ต่อยอดจากแบบฝึกหัดที่ 3:** YOLOS ตรวจได้เฉพาะ 46 หมวดที่เทรนไว้ แต่ OWL-ViT ตรวจวัตถุอะไรก็ได้ตามข้อความที่พิมพ์ เช่น `a cup`, `a phone` โดยไม่ต้องเทรนใหม่

**การทำงาน**
1. โหลด `OwlViTProcessor` และ `OwlViTForObjectDetection`
2. รับข้อความค้นหาจาก `--queries` (คั่นด้วยเครื่องหมายจุลภาค)
3. อ่านภาพจากเว็บแคมด้วย OpenCV (หรือไฟล์ภาพด้วย `--image`)
4. ส่งภาพและข้อความเข้าโมเดล ได้กรอบวัตถุและคะแนน (threshold 0.15)
5. วาดกรอบ ชื่อ และคะแนนบนภาพ พร้อมแสดง FPS
6. ปุ่มลัด: `n` พิมพ์คำค้นใหม่, `s` บันทึกภาพ, `q` ออก

**วิธีรัน**
```bash
cd homework
pip install -r requirements.txt
python app.py --queries "a cup,a phone,a pen"
python app.py --image photo.jpg --queries "a cat,a sofa"
```
ครั้งแรกต้องมีอินเทอร์เน็ตเพื่อดาวน์โหลดโมเดล หากไม่มี GPU จะรันบน CPU (ราว 1-2 FPS)

**ผลลัพธ์:** ![homework]
(<img width="1919" height="1079" alt="Screenshot 2026-12-18 123813" src="https://github.com/user-attachments/assets/faab2b6a-d818-4523-8e92-7b2fd94ac3ff" />)
