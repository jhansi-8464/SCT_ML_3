import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ===============================
# 1. Dataset path
# ===============================
dataset_path = "assets"

X = []
y = []

# ===============================
# 2. Read images safely
# ===============================
for file in os.listdir(dataset_path):

    # Read only image files
    if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    img_path = os.path.join(dataset_path, file)
    img = cv2.imread(img_path)

    if img is None:
        print("Image not loaded:", file)
        continue

    # Resize
    img = cv2.resize(img, (64, 64))

    # Convert to grayscale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Normalize (IMPORTANT for SVM)
    img = img / 255.0

    # Flatten
    X.append(img.flatten())

    # Assign labels
    if "cat" in file.lower():
        y.append(0)   # Cat
    elif "dog" in file.lower():
        y.append(1)   # Dog
    else:
        # If filename doesn't match cat/dog
        X.pop()

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# ===============================
# 3. Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 4. Train SVM Model
# ===============================
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# ===============================
# 5. Accuracy
# ===============================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# ===============================
# 6. Test on New Image
# ===============================
test_image_path = "assets/cat1.jpg"

test_img = cv2.imread(test_image_path)
test_img = cv2.resize(test_img, (64, 64))
test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
test_img = test_img / 255.0
test_img = test_img.flatten().reshape(1, -1)

prediction = model.predict(test_img)

if prediction[0] == 0:
    print("Prediction: CAT")
else:
    print("Prediction: DOG")

# Show image
plt.imshow(test_img.reshape(64, 64), cmap="gray")
plt.title("Predicted Result")
plt.axis("off")
plt.show()
