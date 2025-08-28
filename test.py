import cv2
import torch
import numpy as np
from torch import nn

# Load the model (same architecture as before)
class StressCNN(nn.Module):
    def __init__(self):
        super(StressCNN, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        return self.model(x)

model = StressCNN()
model.load_state_dict(torch.load('stress_detector.pth'))
model.eval()  # Set to evaluation mode

# Load face cascade (download if needed from OpenCV GitHub)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)  # 0 for default webcam
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# For smoothing: Average predictions over last 5 frames
pred_history = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    label = "No Face Detected"
    color = (255, 0, 0)  # Blue for no detection

    if len(faces) > 0:
        (x, y, w, h) = faces[0]  # Take the first detected face
        face_img = gray[y:y+h, x:x+w]
        # Preprocess: Resize, normalize, convert to tensor
        face_img = cv2.resize(face_img, (48, 48))
        face_img = face_img.astype(np.float32) / 255.0  # Normalize to [0,1]
        face_tensor = torch.from_numpy(face_img).unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, 48, 48]

        # Predict
        with torch.no_grad():
            output = model(face_tensor).squeeze()
            pred = torch.sigmoid(output).item()

        pred_history.append(pred)
        if len(pred_history) > 5:
            pred_history.pop(0)

        # Average for smoothing
        avg_pred = np.mean(pred_history)
        if avg_pred > 0.5:
            label = "Stressed"
            color = (0, 0, 255)  # Red
        else:
            label = "Not Stressed"
            color = (0, 255, 0)  # Green

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow('Stress Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
