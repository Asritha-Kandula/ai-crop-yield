import cv2
import numpy as np

def predict_disease(image):
    img = cv2.imdecode(np.frombuffer(image.read(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (224,224))

    green = np.mean(img[:,:,1])
    brown = np.mean(img[:,:,2])

    if brown > green:
        return "Disease Detected", "Your crop looks unhealthy. Use fungicide and reduce watering."
    else:
        return "Healthy", "Crop looks healthy. Continue proper irrigation and fertilizer."
