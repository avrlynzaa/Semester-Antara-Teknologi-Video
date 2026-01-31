import cv2
import numpy as np

# Fungsi label
def add_label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)
    return img

# Webcam / ganti dengan video jika perlu
cap = cv2.VideoCapture(0)
# cap = cv2.VideoCapture("video_jalan.mp4")

if not cap.isOpened():
    print("Input tidak dapat dibuka")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (320, 240))

    # Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Canny Edge Detection
    canny = cv2.Canny(gray, 100, 200)

    # Konversi ke BGR
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    canny_bgr = cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR)

    # Tambahkan label
    add_label(frame, "Normal (Webcam)")
    add_label(gray_bgr, "Grayscale")
    add_label(canny_bgr, "Canny Edge Detection")

    # Grid tampilan
    row1 = np.hstack((frame, gray_bgr))
    row2 = np.hstack((canny_bgr, canny_bgr))
    grid = np.vstack((row1, row2))

    cv2.imshow("Canny Edge Detection - Rambu Lalu Lintas", grid)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
