import requests

url = "https://github.com/ternaus/face_detection_yolov8/releases/download/v0.1/yolov8n-face.pt"
output_path = "yolov8n-face.pt"

print("Downloading YOLOv8 face detection model...")
r = requests.get(url, allow_redirects=True)
if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("application/octet-stream"):
    with open(output_path, "wb") as f:
        f.write(r.content)
    print("✅ Download complete.")
else:
    print(f"❌ Failed to download file. Status: {r.status_code}")
    print("Content-Type:", r.headers.get("Content-Type", "N/A"))
    print("Response:", r.text[:200], "...")

