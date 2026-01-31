import cv2
import numpy as np

# Fungsi menambahkan teks label
def add_label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(
        img,
        text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )
    return img

# Aktifkan kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak dapat dibuka")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Resize agar seragam
    frame = cv2.resize(frame, (320, 240))

    # Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # =======================
    # SOBEL EDGE DETECTION
    # =======================
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_x = cv2.convertScaleAbs(sobel_x)

    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_y = cv2.convertScaleAbs(sobel_y)

    sobel_xy = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

    # =======================
    # CANNY EDGE DETECTION
    # =======================
    canny = cv2.Canny(gray, 100, 200)

    # Konversi ke BGR
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    sobel_x_bgr = cv2.cvtColor(sobel_x, cv2.COLOR_GRAY2BGR)
    sobel_y_bgr = cv2.cvtColor(sobel_y, cv2.COLOR_GRAY2BGR)
    sobel_xy_bgr = cv2.cvtColor(sobel_xy, cv2.COLOR_GRAY2BGR)
    canny_bgr = cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR)

    # Tambahkan label
    add_label(frame, "Normal (Webcam)")
    add_label(gray_bgr, "Grayscale")
    add_label(sobel_x_bgr, "Sobel X (Vertical Edge)")
    add_label(sobel_y_bgr, "Sobel Y (Horizontal Edge)")
    add_label(sobel_xy_bgr, "Sobel X + Y")
    add_label(canny_bgr, "Canny Edge Detection")

    # Susun grid 2x3
    row1 = np.hstack((frame, sobel_x_bgr, sobel_y_bgr))
    row2 = np.hstack((gray_bgr, sobel_xy_bgr, canny_bgr))
    grid = np.vstack((row1, row2))

    cv2.imshow("Edge Detection Webcam - 1 Window", grid)

    # Tekan q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
