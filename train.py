import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten


(x_train, y_train), (x_test, y_test) = mnist.load_data()

#normalize the pixels in each mnist pic, to values 0-1
x_train = x_train / 255 #tensorflow returns numpy array so we dont need to loop through each pixel
x_test = x_test / 255


model = Sequential(
    [
        Flatten(input_shape=(28,28)),
        Dense(128, activation = "relu", name="layer2"),
        Dense(128, activation ="relu", name ="layer3"),
        Dense(10, activation= "softmax", name="outlayer")
    ]
)

model.compile(
    optimizer="Adam",
    loss="sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)

model.fit(
    x = x_train,
    y = y_train,
    epochs = 5,
    batch_size = 32
)

result = model.evaluate(x_test, y_test, batch_size=128) #returns both loss and accuracy

print(f"Accuracy: {result[1]*100: .2f}%") #we are just interested in the accuracy

model.save("mnist_model.keras")

