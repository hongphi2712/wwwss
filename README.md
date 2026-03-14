# Wake Word Detection (WWD2)

Dự án phát hiện từ đánh thức (wake word) sử dụng machine learning với TensorFlow.

## Yêu cầu hệ thống

- Python 3.11+
- Microphone để test real-time
- Internet để sử dụng Speech-to-Text (Google API)

## Cài đặt

1. **Tạo virtual environment:**
   ```bash
   py -3.11 -m venv .venv311
   ```

2. **Kích hoạt venv:**
   ```bash
   .venv311\Scripts\Activate.ps1  # Windows PowerShell
   ```

3. **Cài đặt dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install SpeechRecognition
   ```

## Sử dụng

### 1. Train model
```bash
python src/train.py
```
Model sẽ được lưu vào `model/wake_word_model.h5`

### 2. Test detection trên file audio
```bash
python src/detect.py
```
Sửa file `src/detect.py` để đổi audio test.

### 3. Real-time detection
```bash
python src/realtime_detect.py
```
Nói "hey siri" hoặc tương tự để test. Nhấn Ctrl+C để dừng.

## Cấu trúc project

- `dataset/`: Dữ liệu audio (wake/ và non_wake/)
- `src/`: Source code
  - `train.py`: Train model
  - `detect.py`: Test trên file
  - `realtime_detect.py`: Real-time detection với STT
  - `preprocess.py`: Xử lý audio
  - `convert_audio.py`: Chuyển đổi format audio
- `model/`: Model đã train
- `requirements.txt`: Dependencies

## Lưu ý

- Model hiện tại được train để detect speech, kết hợp với STT để xác nhận "hey siri"
- Có thể điều chỉnh ngưỡng confidence và wake words trong code
- STT cần internet và có thể có độ trễ