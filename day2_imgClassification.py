#import necessary libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt


# Load the MNIST dataset
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data() #this gives us 2 tuples one with train images and train data and one with test images and test data

# Preprocessing: Normalize the pixel values to be between 0 and 1 ie divide each pixel val by 255
train_images = train_images / 255.0
test_images = test_images / 255.0

# Reshape the images to (28, 28, 1) as they are grayscale ir (height, width, 1 colour channel). this is the format expected for cnn
train_images = train_images.reshape((train_images.shape[0], 28, 28, 1))
test_images = test_images.reshape((test_images.shape[0], 28, 28, 1))

# Convert the labels to one-hot encoded format
train_labels = to_categorical(train_labels)
test_labels = to_categorical(test_labels)

# Build the CNN model
model = models.Sequential() #allows layers to be stacked linearly

# First Convolutional Layer
model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1))) #32: number of filters to apply, (3,3): size of each filter, activation='relu': activation function applied to each pixel setting negative values to zero
model.add(layers.MaxPooling2D((2,2)))

# Second Convolutional Layer
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

# Third Convolutional Layer
model.add(layers.Conv2D(64, (3,3), activation='relu'))

# Flatten the 3D output to 1D and add a Dense Layer
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))

# Output layer with 10 neurons (for 10 digit classes)
model.add(layers.Dense(10, activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy']) #adam optimizer for adaptive learning

# Train the model
model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_data=(test_images, test_labels)) #epochs=5: models will see the entire training dataset 5 times

# Evaluate the model on test data
test_loss, test_accuracy = model.evaluate(test_images, test_labels)
print(f"test accuracy: {test_accuracy*100:.2f}%")

# Make predictions on test images
predictions = model.predict(test_images)
print(f"Prediction for first test image: {np.argmax(predictions[0])}")

plt.imshow(test_images[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted Label: {predictions[0].argmax()}")
plt.show()