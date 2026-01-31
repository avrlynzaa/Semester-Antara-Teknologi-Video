import cv2
import numpy as np

# Fungsi menambahkan label
def add_label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)
    return img

# Aktifkan webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak dapat dibuka")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    frame = cv2.resize(frame, (320, 240))

    # Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Sobel X dan Y
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    sobel_x = cv2.convertScaleAbs(sobel_x)
    sobel_y = cv2.convertScaleAbs(sobel_y)

    # Gabungan Sobel
    sobel_xy = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

    # Konversi ke BGR
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    sobel_x_bgr = cv2.cvtColor(sobel_x, cv2.COLOR_GRAY2BGR)
    sobel_y_bgr = cv2.cvtColor(sobel_y, cv2.COLOR_GRAY2BGR)
    sobel_xy_bgr = cv2.cvtColor(sobel_xy, cv2.COLOR_GRAY2BGR)

    # Tambahkan label
    add_label(frame, "Normal (Webcam)")
    add_label(gray_bgr, "Grayscale")
    add_label(sobel_x_bgr, "Sobel X")
    add_label(sobel_y_bgr, "Sobel Y")
    add_label(sobel_xy_bgr, "Sobel X + Y")

    # Grid tampilan
    row1 = np.hstack((frame, gray_bgr))
    row2 = np.hstack((sobel_x_bgr, sobel_y_bgr))
    row3 = np.hstack((sobel_xy_bgr, sobel_xy_bgr))

    grid = np.vstack((row1, row2, row3))

    cv2.imshow("Sobel Edge Detection - Kontur Wajah", grid)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
