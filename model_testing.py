import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import load_model

# Define image size
img_size = (224, 224)

# set up the data generators
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_dir = 'model_data/Training'
test_dir = 'model_data/Validation'

train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical')

test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical')


# Load the saved model
model = load_model('models/simple_model.h5')

# Load the image
img_path = "model_data/Testing/20.jpg"
img = image.load_img(img_path, target_size=img_size)

# Preprocess the image and predict the class
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

prediction = model.predict(img_array)
print(prediction)

probability = np.max(prediction[0])
print("Probability is:", probability)

class_idx = np.argmax(prediction[0])

class_label = list(train_generator.class_indices.keys())[class_idx]
print("The image belongs to class:", class_label)
