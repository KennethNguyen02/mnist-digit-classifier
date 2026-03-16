import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("mnist_model.keras")


def digit_predict(filename):

    img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("error")
        return


    img = cv2.resize(img, (28,28))
    img = cv2.bitwise_not(img) #mnist has black bg and white numbers, we must invert

    img = img.astype("float32") / 255 
    img = img.reshape(1,28,28) #model expects a batch of pics, we just giving it 1

    predicate_model = model.predict(img) #returns list of a the probabilities

    predicted_number = np.argmax(predicate_model)

    print(f"Predicted number: {predicted_number}")

digit_predict("five.jpeg")