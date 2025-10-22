import cv2
import numpy as np
import glob
from PIL import Image
import matplotlib.pyplot as plt


    
#       IMAGE ACQUISITION     ***********************************************************************************

original = cv2.imread("image_data/Testing/100.jpg")
original1 = cv2.resize(original,(1000,650))

    #       LOADING ALL IMAGES TOGETHER   *************
all_images_to_compare = []
for f in glob.iglob("image_data/500/Fake/*"):
        image = cv2.imread(f)
        all_images_to_compare.append(image)
        
check = 500 #   USED FOR COMPARING THE VALUE WITH GOOD MATCHES    ***********

for image_to_compare1 in all_images_to_compare:

        image_to_compare1 = cv2.resize(image_to_compare1,(1000,650))
        
        
        # Apply denoising using fastNlMeansDenoisingColored
        original2 = cv2.fastNlMeansDenoisingColored(original1,None,10,10,7,21)
        image_to_compare2 = cv2.fastNlMeansDenoisingColored(image_to_compare1,None,10,10,7,21)

        # Convert the images to grayscale
        original = cv2.cvtColor(original2,cv2.COLOR_BGR2GRAY)
        image_to_compare = cv2.cvtColor(image_to_compare2,cv2.COLOR_BGR2GRAY)

        # Perform edge detection using Canny
        original_edges = cv2.Canny(original, 100, 150)
        image_to_compare_edges = cv2.Canny(image_to_compare, 100, 150)

        # Display the original and the image to compare using Matplotlib
        fig, axs = plt.subplots(2, 2, figsize=(10, 10))
        axs[0, 0].imshow(original1)
        axs[0, 0].set_title("Original")
        axs[0, 1].imshow(image_to_compare1)
        axs[0, 1].set_title("Image to Compare")
        axs[1, 0].imshow(original_edges, cmap='gray')
        axs[1, 0].set_title("Original Edges")
        axs[1, 1].imshow(image_to_compare_edges, cmap='gray')
        axs[1, 1].set_title("Image to Compare Edges")

        plt.show()
        
        
        #       CHARACTERISTICS EXTRACTION     **************************************************************************
        
        sift = cv2.xfeatures2d.SIFT_create()
        kp_1, desc_1 = sift.detectAndCompute(original,None)
        kp_2, desc_2 = sift.detectAndCompute(image_to_compare,None)

        print("Keypoints 1st image:", str(len(kp_1)))
        print("Keypoints 2nd image:", str(len(kp_2)))

        index_params = dict(algorithm = 0, trees = 5)
        search_params = dict()
        flann = cv2.FlannBasedMatcher(index_params, search_params)

        matches = flann.knnMatch(desc_1, desc_2, k=2)


        #         CALCULATE INTENSITY    **********************************************************************************
        
        good = []

        for m, n in matches:
            if m.distance < 0.9* n.distance:
                good.append([m])

        number_keypoints = 0
        if len(kp_1) <= len(kp_2):
            number_keypoints = len(kp_1)
        else:
            number_keypoints = len(kp_2)

        #print(len(matches))
        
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
print("Intensity of fake matches:", Fake_matches)




    #                                          ************        SECOND PART         ***********




    #       LOADING ALL IMAGES TOGETHER   *************
all_images_to_compare = []
for f in glob.iglob("image_data/500/Real/*"):
        image = cv2.imread(f)
        all_images_to_compare.append(image)
        
check1 = 500   #   USED FOR COMPARING THE VALUE WITH GOOD MATCHES    ***********

for image_to_compare1 in all_images_to_compare:

        image_to_compare1 = cv2.resize(image_to_compare1,(1000,650))
        
        
        
        #       IMPROVING THE QUALITY OF IMAGE         ******************************************************************
        
        original2 = cv2.fastNlMeansDenoisingColored(original1,None,10,10,7,21)
        image_to_compare2 = cv2.fastNlMeansDenoisingColored(image_to_compare1,None,10,10,7,21)
        
        
        
        #       GRAYSCALE CONVERSION         *****************************************************************************
        
        original = cv2.cvtColor(original1,cv2.COLOR_BGR2GRAY)
        image_to_compare = cv2.cvtColor(image_to_compare2,cv2.COLOR_BGR2GRAY)
        

        #       EDGE DETECTION               *****************************************************************************
        
        original = cv2.Canny(original, 100, 150)
        image_to_compare = cv2.Canny(image_to_compare, 100, 150)
        
        
        #       CHARACTERISTICS EXTRACTION     **************************************************************************
        
        sift = cv2.xfeatures2d.SIFT_create()
        kp_1, desc_1 = sift.detectAndCompute(original,None)
        kp_2, desc_2 = sift.detectAndCompute(image_to_compare,None)

        print("Keypoints 1st image:", str(len(kp_1)))
        print("Keypoints 2nd image:", str(len(kp_2)))

        index_params = dict(algorithm = 0, trees = 5)
        search_params = dict()
        flann = cv2.FlannBasedMatcher(index_params, search_params)

        matches = flann.knnMatch(desc_1, desc_2, k=2)


        #         CALCULATE INTENSITY    **********************************************************************************
        
        good = []

        for m, n in matches:
            if m.distance < 0.9* n.distance:
                good.append([m])

        number_keypoints = 0
        if len(kp_1) <= len(kp_2):
            number_keypoints = len(kp_1)
        else:
            number_keypoints = len(kp_2)

        #print(len(matches))
        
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
print("Intensity of real matches:", Real_matches)




    #   FINAL RESULT        **********************************************************************

if Fake_matches > Real_matches:
        print("Sorry! The currency is fake")
else:
        print("The currency is real")
    
    
    

cv2.waitKey(0)