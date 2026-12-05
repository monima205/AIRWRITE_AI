
import cv2

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Webcam started!")
print("Press Q to close.")

while True:
    success, frame = cap.read()

    if not success:
        print("Failed to capture video.")
        break

    cv2.imshow("AirWrite AI - Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
