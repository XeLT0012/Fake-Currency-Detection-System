from flask import Flask, render_template, session, Markup, flash, request, redirect, g, url_for
import os
import pymongo
import cv2
import numpy as np
import glob
import email_validator
import phonenumbers
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
from PIL import Image
import shutil


app = Flask(__name__)

app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = 'static/files'
app.config['TRAINING_FOLDER'] = 'model_data/Training/'
app.config['VALIDATION_FOLDER'] = 'model_data/Validation/'


################################################  CONNECTING TO BACKEND(MONGO-DB)  ####################################################

try:

    mongo = pymongo.MongoClient(
        host="localhost",
        port=27017,
        serverSelectionTimeoutMS=1000)
    db = mongo.currency
    mongo.server_info()   # Trigger exception if cannot connect to database

except:
    print("ERROR - Cannot connect to db")

################################################  ROUTE FOR DASHBOARD PAGE  ###########################################################


@app.route("/")
def dashboard():

    session.pop('user', None)                    # DELETING SESSION

    return render_template("dashboard.html")

################################################  ROUTE FOR FEEDBACK PAGE  ###########################################################


@app.route("/feedback")
def feedback():

    session.pop('user', None)                    # DELETING SESSION

    return render_template("feedback.html")


@app.route("/feedback_save", methods=['GET', "POST"])
def feedback_save():
    if request.method == "POST":

        name = request.form.get("NAME")
        comments = request.form.get("COMMENTS")
        email = request.form.get("EMAIL")
        rating = request.form.get("RATING")

        admin = {"Name-of-user": name, "Email-of-user": email, "Comments": comments, 
                 "Rating": rating, "Content": "Feedback from the user"}
        dbResponse = db.admins.insert_one(admin)

        message = Markup("Your valuable feedback is being saved")
        flash(message)
    return render_template('feedback.html')


################################################  ROUTE FOR CREATING SESSION  #########################################################


@app.before_request
def before_request():
    g.user = None

    if 'user' in session:
        g.user = session['user']


#################################################  USER PART  #########################################################################


##########  ROUTE FOR USER_REGISTER PAGE  ##########

@app.route("/register", methods=['GET', "POST"])
def register():
    if request.method == "POST":

        name = request.form.get("NAME")
        phone = request.form.get("PHONE")
        email = request.form.get("EMAIL")
        password = request.form.get("PASS")

        data = db.users.find_one({"E-mail": email})

        if data:

            message2 = Markup("USER ALREADY EXISTS!!")
            flash(message2)
            return render_template('error.html')

        else:

            # validate the phonenumber using the phonenumbers library
            parsed_number = phonenumbers.parse(phone, "IN")

            if not phonenumbers.is_valid_number(parsed_number):
                message3 = Markup("INVALID PHONE-NUMBER!!")
                flash(message3)
                return render_template('error.html')

            try:
                # validate the email address using the email_validator library
                email_validator.validate_email(email)
                user = {"Name": name, "Phone-number": phone,
                        "E-mail": email, "Password": password}
                dbResponse = db.users.insert_one(user)

                return redirect(url_for("login"))
            except email_validator.EmailNotValidError:
                message = Markup("INVALID E-MAIL!!")
                flash(message)
                return render_template('error.html')

    return render_template("register.html")

##########  ROUTE FOR USER_LOGIN PAGE  ##########


@app.route("/login", methods=['GET', "POST"])
def login():
    if request.method == "POST":

        session.pop('user', None)                    # DELETING SESSION

        name = request.form.get("EMAIL")
        password = request.form.get("PSW")

        data = db.users.find({"E-mail": name})
        for user in data:
            user['Password'] = str(user['Password'])

        if data:
            passwordcheck = user['Password']

            if passwordcheck == password:

                session['user'] = name                     # CREATING SESSION
                # print("Login successfull")
                return render_template("index_sumit.html")

            else:

                message = Markup("LOGIN FAILED!!")
                flash(message)
                return render_template('error.html')

    return render_template("login.html")

##########  ROUTE FOR UPLOADING IMAGE AND IMAGE PROCESSING  ##########


@app.route("/upload", methods=["POST"])
def upload():

    if g.user:

        file = request.files["FILENAME"]  # first grab the file
        # Then save the file
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], file.filename))
        session['uploaded_image'] = (os.path.join(
            app.config['UPLOAD_FOLDER'], file.filename))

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
        model = load_model('models/model_89.h5')

        # Read the image using PIL
        img = Image.open(session['uploaded_image'])

        # Resize the image to a fixed size
        img = img.resize(img_size)

        # Preprocess the image and predict the class
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        prediction = model.predict(img_array)
        print(prediction)

        probability = np.max(prediction[0])
        print("Probability is:", probability)

        class_idx = np.argmax(prediction[0])

        class_label = list(train_generator.class_indices.keys())[class_idx]
        print("The image belongs to class:", class_label)

        # Convert the class label to a string
        class_label = str(class_label)

        # message = Markup("The image belongs to class:" + class_label)
        # flash(message)
        # return render_template('index_sumit.html')

        # Set the dataset path based on the dropdown value

        if class_label == '500':
            fake_dataset_path = "image_data/500/Fake/*"
            real_dataset_path = "image_data/500/Real/*"
        elif class_label == '2000':
            fake_dataset_path = "image_data/2000/Fake/*"
            real_dataset_path = "image_data/2000/Real/*"
        else:
            os.unlink(session['uploaded_image'])
            message = Markup(
                "Our website only deals with 500 and 2000 rupee notes")
            flash(message)
            return render_template('index_sumit.html')

        #       IMAGE ACQUISITION     ***********************************************************************************

        original2 = cv2.imread(session['uploaded_image'])
        original2 = cv2.cvtColor(original2, cv2.COLOR_BGR2RGB)
        original2 = cv2.resize(original2, (1000, 650))

        # LOADING ALL IMAGES TOGETHER
        all_images_to_compare = []
        for f in glob.iglob(fake_dataset_path):
            image = cv2.imread(f)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (1000, 650))
            all_images_to_compare.append(image)

        check = 100  # USED FOR COMPARING THE VALUE WITH GOOD MATCHES

        #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************

        original2 = cv2.fastNlMeansDenoisingColored(
            original2, None, 10, 10, 7, 21)

        #       GRAYSCALE CONVERSION         *****************************************************************************

        original = cv2.cvtColor(original2, cv2.COLOR_BGR2GRAY)

        #       EDGE DETECTION               *****************************************************************************

        original = cv2.Canny(original, 100, 150)

        for image_to_compare1 in all_images_to_compare:

            #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************

            image_to_compare2 = cv2.fastNlMeansDenoisingColored(
                image_to_compare1, None, 10, 10, 7, 21)

            #       GRAYSCALE CONVERSION         *****************************************************************************

            image_to_compare = cv2.cvtColor(
                image_to_compare2, cv2.COLOR_BGR2GRAY)

            #       EDGE DETECTION               *****************************************************************************

            image_to_compare = cv2.Canny(image_to_compare, 100, 150)

            #       CHARACTERISTICS EXTRACTION     **************************************************************************

            sift = cv2.xfeatures2d.SIFT_create()
            kp_1, desc_1 = sift.detectAndCompute(original, None)
            kp_2, desc_2 = sift.detectAndCompute(image_to_compare, None)

            print("Keypoints 1st image:", str(len(kp_1)))
            print("Keypoints 2nd image:", str(len(kp_2)))

            index_params = dict(algorithm=0, trees=5)
            search_params = dict()
            flann = cv2.FlannBasedMatcher(index_params, search_params)

            matches = flann.knnMatch(desc_1, desc_2, k=2)

            #         CALCULATE INTENSITY    **********************************************************************************

            good = []

            for m, n in matches:
                if m.distance < 0.9 * n.distance:
                    good.append([m])

            number_keypoints = 0
            if len(kp_1) <= len(kp_2):
                number_keypoints = len(kp_1)
            else:
                number_keypoints = len(kp_2)

            # print(len(matches))

            Good_matches = len(good)
            print("GOOD MATCHES:", Good_matches)

            # percentage_of_matches = int(len(good) / number_keypoints * 100)
            # print("Percentage of matches:", percentage_of_matches)

            if Good_matches >= check:
                check = Good_matches
            else:
                print("************      Undervalued      **********")

        #   DISPLAY THE INTENSITY   *******************************************************************

        Fake_matches = check
        print("Intensity of fake matches  ______________________________________   :", Fake_matches)

        #                   ************        ((((((((SECOND PART))))))))        ***********

        # LOADING ALL IMAGES TOGETHER*************
        all_images_to_compare = []
        for f in glob.iglob(real_dataset_path):
            image = cv2.imread(f)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (1000, 650))
            all_images_to_compare.append(image)

        check1 = 100  # USED FOR COMPARING THE VALUE WITH GOOD MATCHES***********

        for image_to_compare1 in all_images_to_compare:

            #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************

            image_to_compare2 = cv2.fastNlMeansDenoisingColored(
                image_to_compare1, None, 10, 10, 7, 21)

            #       GRAYSCALE CONVERSION         *****************************************************************************

            image_to_compare = cv2.cvtColor(
                image_to_compare2, cv2.COLOR_BGR2GRAY)

            #       EDGE DETECTION               *****************************************************************************

            image_to_compare = cv2.Canny(image_to_compare, 100, 150)

            #       CHARACTERISTICS EXTRACTION     **************************************************************************

            sift = cv2.xfeatures2d.SIFT_create()
            kp_1, desc_1 = sift.detectAndCompute(original, None)
            kp_2, desc_2 = sift.detectAndCompute(image_to_compare, None)

            print("Keypoints 1st image:", str(len(kp_1)))
            print("Keypoints 2nd image:", str(len(kp_2)))

            index_params = dict(algorithm=0, trees=5)
            search_params = dict()
            flann = cv2.FlannBasedMatcher(index_params, search_params)

            matches = flann.knnMatch(desc_1, desc_2, k=2)

            #         CALCULATE INTENSITY    **********************************************************************************

            good = []

            for m, n in matches:
                if m.distance < 0.9 * n.distance:
                    good.append([m])

            number_keypoints = 0
            if len(kp_1) <= len(kp_2):
                number_keypoints = len(kp_1)
            else:
                number_keypoints = len(kp_2)

            # print(len(matches))

            Good_matches = len(good)
            print("GOOD MATCHES:", Good_matches)

            # percentage_of_matches = int(len(good) / number_keypoints * 100)
            # print("Percentage of matches:", percentage_of_matches)

            if Good_matches >= check1:
                check1 = Good_matches
            else:
                print("************      Undervalued      **********")

        #   DISPLAY THE INTENSITY   *******************************************************************

        Real_matches = check1
        print("Intensity of real matches  ______________________________________   :", Real_matches)

        #   FINAL RESULT        **********************************************************************

        if Fake_matches >= Real_matches:

            if class_label == '500':
                fake_dataset_dir = "image_data/500/Fake"
                image_type = '500'
            else:
                fake_dataset_dir = "image_data/2000/Fake"
                image_type = '2000'

            uploaded_image_path = session['uploaded_image']
            uploaded_image_filename = os.path.basename(uploaded_image_path)
            fake_dataset_path = os.path.join(
                fake_dataset_dir, uploaded_image_filename)

            # Store fake_dataset_path in user's document in MongoDB
            db.users.update_one({'E-mail': session['user']}, {'$set': {
                                'Fake_image_path': fake_dataset_path, 'Image_type': image_type, 'Image_class': 'Fake'}})

            # Move the uploaded image to the fake dataset directory
            shutil.move(uploaded_image_path, fake_dataset_path)

            # Check if the uploaded image still exists
            if os.path.exists(uploaded_image_path):
                # Delete the uploaded image from the server
                os.unlink(uploaded_image_path)

            # Set the error message
            message = Markup("SORRY! THE CURRENCY SEEMS TO BE FAKE")
            flash(message)

            # Render the template
            return render_template('index_sumit.html')

        else:
           
            os.unlink(session['uploaded_image'])
            message = Markup("THE CURRENCY SEEMS TO BE REAL")
            flash(message)
            return render_template('index_sumit.html')

    else:

        # If user is not logged in, redirect to login page
        return redirect(url_for('login'))

##########  ROUTE FOR DELETING SESSION FOR USER  ##########


@app.route('/dropsession')
def dropsession():

    session.pop('user', None)
    return render_template('login.html')


#####################################################  ADMIN PART  ####################################################################


###########  ROUTE FOR ADMIN_LOGIN PAGE  ###########

@app.route("/admin", methods=['GET', "POST"])
def admin():

    if request.method == "POST":

        session.pop('user', None)                    # DELETING SESSION

        name = request.form.get("EMAIL")
        password = request.form.get("PSW")

        data = db.admins.find({"E-mail": name})
        for user in data:
            user['Password'] = str(user['Password'])

        if data:
            passwordcheck = user['Password']

            if passwordcheck == password:

                session['user'] = name                     # CREATING SESSION
                print("Login successfull")
                return render_template("model_train.html")

            else:

                message = Markup("LOGIN FAILED!!")
                flash(message)
                return render_template('error.html')

    return render_template("admin_login.html")

##########  ROUTE FOR MODEL TRAINING PAGE  ##########


@app.route("/model_train", methods=["GET", "POST"])

def model_train():

    if request.method == "POST":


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

        # Build the model
        model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.1),
        tf.keras.layers.Dense(4, activation='softmax')
        ])

        # Compile the model
        model.compile(loss='categorical_crossentropy',
                    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                    metrics=['accuracy'])

        # Train the model and track the history
        history = model.fit(
                train_generator,
                epochs=30,
                validation_data=test_generator,
                callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5)])

        # Evaluate the model on the test set
        test_loss, test_acc = model.evaluate(test_generator)
        print('Test accuracy:', test_acc)

        if test_acc >= 0.5:
            model.save('models/model_0.h5')

        message = Markup("Model training accuracy is: {:.2f}".format(test_acc))
        flash(message)
    return render_template('model_train.html')

##########  ROUTE FOR RENDERING HTML PAGE  ##########


@app.route('/render_class')
def render_class():
    if g.user:
        return render_template('class_create.html')
    else:
        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))

##########  ROUTE FOR CREATING TRAINING CLASS IN MODEL DATASET  ##########


@app.route('/training_class_create', methods=['POST'])
def training_class_create():

    if request.method == "POST":

        folder_name = request.form['folder_name']
        path_to_directory = 'model_data/Training/'
        if not os.path.exists(path_to_directory + folder_name):
            os.makedirs(path_to_directory + folder_name)

            message = Markup(
                "Folder/Class created successfully in training directory")
            flash(message)
            return render_template('class_create.html')
        else:
            message = Markup("Folder/Class already exists")
            flash(message)
            return render_template('class_create.html')

##########  ROUTE FOR CREATING VALIDATION CLASS IN MODEL DATASET  ##########


@app.route('/validation_class_create', methods=['POST'])
def validation_class_create():

    if request.method == "POST":

        folder_name = request.form['folder_name']
        path_to_directory = 'model_data/Validation/'
        if not os.path.exists(path_to_directory + folder_name):
            os.makedirs(path_to_directory + folder_name)

            message = Markup(
                "Folder/Class created successfully in validation directory")
            flash(message)
            return render_template('class_create.html')
        else:
            message = Markup("Folder/Class already exists")
            flash(message)
            return render_template('class_create.html')


##########  ROUTE FOR RENDERING HTML PAGE  ##########

@app.route('/render_image')
def render_image():
    if g.user:
        return render_template('image_upload.html')
    else:
        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))

###########  ROUTE FOR UPLOADING IMAGES IN TRAINING FOLDER  ################


@app.route('/upload_training_image', methods=['POST'])
def upload_training_image():

    if request.method == "POST":

        folder_name = request.form['folder_name']
        file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file.save(os.path.join(
            app.config['TRAINING_FOLDER'] + folder_name, filename))

        message = Markup("File uploaded successfully in training directory")
        flash(message)
        return render_template('image_upload.html')
    else:
        message = Markup("Invalid file format")
        flash(message)
        return render_template('image_upload.html')


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'jpg', 'jpeg', 'png'}

###########  ROUTE FOR UPLOADING IMAGES IN VALIDATION FOLDER  ##################


@app.route('/upload_validation_image', methods=['POST'])
def upload_validation_image():

    if request.method == "POST":

        folder_name = request.form['folder_name']
        file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file.save(os.path.join(
            app.config['VALIDATION_FOLDER'] + folder_name, filename))

        message = Markup("File uploaded successfully in validation directory")
        flash(message)
        return render_template('image_upload.html')
    else:
        message = Markup("Invalid file format")
        flash(message)
        return render_template('image_upload.html')


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'jpg', 'jpeg', 'png'}

##########  ROUTE FOR RENDERING MODEL TRAIN PAGE  ###################


@app.route('/model_1')
def model_1():
    if g.user:
        return render_template('model_train.html')
    else:
        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))
    
##########  ROUTE FOR RENDERING PREDICT PAGE  ###################

@app.route('/predict_note')
def predict_note():
    if g.user:
        return render_template('predict.html')
    else:
        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))
    

##########  ROUTE FOR UPLOADING IMAGE AND IMAGE PROCESSING  ##########
    
@app.route("/predict", methods=["POST"])
def predict():

    if g.user:

        file = request.files["FILENAME"]  # first grab the file
        # Then save the file
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], file.filename))
        session['uploaded_image'] = (os.path.join(
            app.config['UPLOAD_FOLDER'], file.filename))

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
        model = load_model('models/model_89.h5')

        # Read the image using PIL
        img = Image.open(session['uploaded_image'])

        # Resize the image to a fixed size
        img = img.resize(img_size)

        # Preprocess the image and predict the class
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        prediction = model.predict(img_array)
        print(prediction)

        probability = np.max(prediction[0])
        print("Probability is:", probability)

        class_idx = np.argmax(prediction[0])

        class_label = list(train_generator.class_indices.keys())[class_idx]
        print("The image belongs to class:", class_label)

        # Convert the class label to a string
        class_label = str(class_label)

        # message = Markup("The image belongs to class:" + class_label)
        # flash(message)
        # return render_template('index_sumit.html')

        # Set the dataset path based on the dropdown value

        if class_label == '500':
            fake_dataset_path = "image_data/500/Fake/*"
            real_dataset_path = "image_data/500/Real/*"
        elif class_label == '2000':
            fake_dataset_path = "image_data/2000/Fake/*"
            real_dataset_path = "image_data/2000/Real/*"
        else:
            os.unlink(session['uploaded_image'])
            message = Markup(
                "Our website only deals with 500 and 2000 rupee notes")
            flash(message)
            return render_template('predict.html')

        #       IMAGE ACQUISITION     ***********************************************************************************

        original2 = cv2.imread(session['uploaded_image'])
        original2 = cv2.cvtColor(original2, cv2.COLOR_BGR2RGB)
        original2 = cv2.resize(original2, (1000, 650))

        # LOADING ALL IMAGES TOGETHER
        all_images_to_compare = []
        for f in glob.iglob(fake_dataset_path):
            image = cv2.imread(f)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (1000, 650))
            all_images_to_compare.append(image)

        check = 100  # USED FOR COMPARING THE VALUE WITH GOOD MATCHES

        #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************

        original2 = cv2.fastNlMeansDenoisingColored(
            original2, None, 10, 10, 7, 21)

        #       GRAYSCALE CONVERSION         *****************************************************************************

        original = cv2.cvtColor(original2, cv2.COLOR_BGR2GRAY)

        #       EDGE DETECTION               *****************************************************************************

        original = cv2.Canny(original, 100, 150)

        for image_to_compare1 in all_images_to_compare:

            #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************

            image_to_compare2 = cv2.fastNlMeansDenoisingColored(
                image_to_compare1, None, 10, 10, 7, 21)

            #       GRAYSCALE CONVERSION         *****************************************************************************

            image_to_compare = cv2.cvtColor(
                image_to_compare2, cv2.COLOR_BGR2GRAY)

            #       EDGE DETECTION               *****************************************************************************

            image_to_compare = cv2.Canny(image_to_compare, 100, 150)

            #       CHARACTERISTICS EXTRACTION     **************************************************************************

            sift = cv2.xfeatures2d.SIFT_create()
            kp_1, desc_1 = sift.detectAndCompute(original, None)
            kp_2, desc_2 = sift.detectAndCompute(image_to_compare, None)

            print("Keypoints 1st image:", str(len(kp_1)))
            print("Keypoints 2nd image:", str(len(kp_2)))

            index_params = dict(algorithm=0, trees=5)
            search_params = dict()
            flann = cv2.FlannBasedMatcher(index_params, search_params)

            matches = flann.knnMatch(desc_1, desc_2, k=2)

            #         CALCULATE INTENSITY    **********************************************************************************

            good = []

            for m, n in matches:
                if m.distance < 0.9 * n.distance:
                    good.append([m])

            number_keypoints = 0
            if len(kp_1) <= len(kp_2):
                number_keypoints = len(kp_1)
            else:
                number_keypoints = len(kp_2)

            # print(len(matches))

            Good_matches = len(good)
            print("GOOD MATCHES:", Good_matches)

            # percentage_of_matches = int(len(good) / number_keypoints * 100)
            # print("Percentage of matches:", percentage_of_matches)

            if Good_matches >= check:
                check = Good_matches
            else:
                print("************      Undervalued      **********")

        #   DISPLAY THE INTENSITY   *******************************************************************

        Fake_matches = check
        print("Intensity of fake matches  ______________________________________   :", Fake_matches)

        #                   ************        ((((((((SECOND PART))))))))        ***********

        # LOADING ALL IMAGES TOGETHER*************
        all_images_to_compare = []
        for f in glob.iglob(real_dataset_path):
            image = cv2.imread(f)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (1000, 650))
            all_images_to_compare.append(image)

        check1 = 100  # USED FOR COMPARING THE VALUE WITH GOOD MATCHES***********

        for image_to_compare1 in all_images_to_compare:

            #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************

            image_to_compare2 = cv2.fastNlMeansDenoisingColored(
                image_to_compare1, None, 10, 10, 7, 21)

            #       GRAYSCALE CONVERSION         *****************************************************************************

            image_to_compare = cv2.cvtColor(
                image_to_compare2, cv2.COLOR_BGR2GRAY)

            #       EDGE DETECTION               *****************************************************************************

            image_to_compare = cv2.Canny(image_to_compare, 100, 150)

            #       CHARACTERISTICS EXTRACTION     **************************************************************************

            sift = cv2.xfeatures2d.SIFT_create()
            kp_1, desc_1 = sift.detectAndCompute(original, None)
            kp_2, desc_2 = sift.detectAndCompute(image_to_compare, None)

            print("Keypoints 1st image:", str(len(kp_1)))
            print("Keypoints 2nd image:", str(len(kp_2)))

            index_params = dict(algorithm=0, trees=5)
            search_params = dict()
            flann = cv2.FlannBasedMatcher(index_params, search_params)

            matches = flann.knnMatch(desc_1, desc_2, k=2)

            #         CALCULATE INTENSITY    **********************************************************************************

            good = []

            for m, n in matches:
                if m.distance < 0.9 * n.distance:
                    good.append([m])

            number_keypoints = 0
            if len(kp_1) <= len(kp_2):
                number_keypoints = len(kp_1)
            else:
                number_keypoints = len(kp_2)

            # print(len(matches))

            Good_matches = len(good)
            print("GOOD MATCHES:", Good_matches)

            # percentage_of_matches = int(len(good) / number_keypoints * 100)
            # print("Percentage of matches:", percentage_of_matches)

            if Good_matches >= check1:
                check1 = Good_matches
            else:
                print("************      Undervalued      **********")

        #   DISPLAY THE INTENSITY   *******************************************************************

        Real_matches = check1
        print("Intensity of real matches  ______________________________________   :", Real_matches)

        #   FINAL RESULT        **********************************************************************

        if Fake_matches >= Real_matches:

            if class_label == '500':
                fake_dataset_dir = "image_data/500/Fake"
                image_type = '500'
            else:
                fake_dataset_dir = "image_data/2000/Fake"
                image_type = '2000'

            uploaded_image_path = session['uploaded_image']
            uploaded_image_filename = os.path.basename(uploaded_image_path)
            fake_dataset_path = os.path.join(
                fake_dataset_dir, uploaded_image_filename)

            # Store fake_dataset_path in user's document in MongoDB
            db.users.update_one({'E-mail': session['user']}, {'$set': {
                                'Fake_image_path': fake_dataset_path, 'Image_type': image_type, 'Image_class': 'Fake'}})

            # Move the uploaded image to the fake dataset directory
            shutil.move(uploaded_image_path, fake_dataset_path)

            # Check if the uploaded image still exists
            if os.path.exists(uploaded_image_path):
                # Delete the uploaded image from the server
                os.unlink(uploaded_image_path)

            # Set the error message
            message = Markup("SORRY! THE CURRENCY SEEMS TO BE FAKE")
            flash(message)

            # Render the template
            return render_template('predict.html')

        else:
           
            os.unlink(session['uploaded_image'])
            message = Markup("THE CURRENCY SEEMS TO BE REAL")
            flash(message)
            return render_template('predict.html')

    else:

        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))

############  ROUTE FOR DELETING SESSION FOR ADMIN  ####################


@app.route('/dropsession_admin')
def dropsession_admin():

    session.pop('user', None)
    return render_template('admin_login.html')

#################  ROUTE TO OPEN THE CODE FOR MODIFICATION  #################


@app.route('/script')
def index():
    if g.user:
        with open('garbage.py', 'r') as f:
            script = f.read()
        return render_template('script_editor.html', script=script)
    else:
        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))

###############  ROUTE FOR SAVING THE MODIFIED CODE  ##################


@app.route('/update_script', methods=['POST'])
def update_script():
    if g.user:
        new_script = request.form['script']
        with open('garbage.py', 'w') as f:
            f.write(new_script)
        return redirect(url_for('model_1'))
    else:
        # If user is not logged in, redirect to login page
        return redirect(url_for('admin'))


app.run(debug=True)
