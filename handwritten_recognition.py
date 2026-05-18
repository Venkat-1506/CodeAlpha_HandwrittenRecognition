import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------
# LOAD MNIST DATASET
# -----------------------------------
mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# -----------------------------------
# NORMALIZE IMAGE VALUES
# -----------------------------------
x_train = x_train / 255.0
x_test = x_test / 255.0

# -----------------------------------
# CREATE MODEL
# -----------------------------------
# RESHAPE DATA FOR CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# CREATE CNN MODEL
model = tf.keras.models.Sequential([

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation='relu',
        input_shape=(28, 28, 1)
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dense(10, activation='softmax')
])

# -----------------------------------
# COMPILE MODEL
# -----------------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------------
# TRAIN MODEL
# -----------------------------------
print("\nTraining the model...\n")

model.fit(x_train, y_train, epochs=5)

# -----------------------------------
# TEST MODEL
# -----------------------------------
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\n===================================")
print(f"Model Accuracy : {test_accuracy * 100:.2f}%")
print("===================================\n")

# -----------------------------------
# MAKE PREDICTION
# -----------------------------------
prediction = model.predict(x_test)

# Get predicted digit
predicted_digit = np.argmax(prediction[0])

print(f"Predicted Digit : {predicted_digit}")
print(f"Actual Digit    : {y_test[0]}")

# -----------------------------------
# DISPLAY IMAGE
# -----------------------------------
plt.imshow(x_test[0], cmap='gray')

plt.title(f"Predicted Digit : {predicted_digit}")

plt.axis('off')

plt.show()