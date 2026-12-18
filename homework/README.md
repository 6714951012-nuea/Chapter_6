Chapter 6 Homework: Detect Anything You Type with OWL-ViT
ข้อมูลผู้จัดทำ
ชื่อ-นามสกุล: <สุดเขต วรรณโพธิ์>
รหัสนักศึกษา: <6714951012>
โมเดล AI ที่ใช้

OWL-ViT (google/owlvit-base-patch32) - โมเดลตรวจจับวัตถุแบบ Open-Vocabulary (Zero-shot) ผู้ใช้พิมพ์ชื่อวัตถุเป็นข้อความอะไรก็ได้ แล้วโมเดลจะหาวัตถุนั้นในภาพ โดยไม่ต้องเทรนใหม่

Hugging Face: https://huggingface.co/google/owlvit-base-patch32
โหลดผ่าน OwlViTProcessor และ OwlViTForObjectDetection ของ transformers
รายละเอียดการทำงานของแอปพลิเคชัน

ดัดแปลงจากแบบฝึกหัดที่ 3 (YOLOS + OpenCV) YOLOS ตรวจได้เฉพาะ 46 หมวดเสื้อผ้าที่ถูกเทรนไว้ แต่แอปนี้ตรวจวัตถุอะไรก็ได้ตามข้อความที่พิมพ์

ขั้นตอนการทำงาน

โหลด OWL-ViT จาก Hugging Face (ดาวน์โหลดครั้งแรกครั้งเดียว)
รับข้อความค้นหาจาก --queries เช่น "a cup,a phone"
เปิดเว็บแคมด้วย OpenCV (หรืออ่านไฟล์ภาพด้วย --image) แปลง BGR -> RGB
ส่งภาพ + ข้อความเข้าโมเดล ได้กรอบวัตถุและคะแนนความมั่นใจ (threshold 0.15)
วาดกรอบและชื่อที่พิมพ์ไว้พร้อมคะแนนลงบนภาพ แสดงค่า FPS
กด n เพื่อพิมพ์ข้อความค้นหาใหม่ระหว่างรัน, s บันทึกภาพ, q ออก
วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)
bash
git clone <URL ของ repository นี้>
cd <repo>/Chapter6

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt

python app.py --queries "a cup,a phone,a pen"          # ใช้เว็บแคม
python app.py --image photo.jpg --queries "a cat,a sofa"  # ทดสอบกับไฟล์ภาพ

หมายเหตุ: ต้องมีอินเทอร์เน็ตตอนรันครั้งแรกเพื่อดาวน์โหลดโมเดล (ประมาณ 600 MB) หากไม่มี GPU จะรันบน CPU ซึ่งช้ากว่า (ราว 1-2 FPS)

รูปภาพผลการทำงาน (Screenshots / Demo)

รันโปรแกรมแล้วกด s เพื่อบันทึกภาพ จากนั้นแก้ชื่อไฟล์ด้านล่างให้ตรง

demo