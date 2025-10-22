# import cv2

# # Load the image of the banknote
# img = cv2.imread('Dataset/Testing/102.jpg')
# img = cv2.resize(img,(1500,650))

# # Convert the image to grayscale
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # Apply a threshold to the image to separate the background from the foreground
# _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

# # Apply a median filter to remove noise
# median = cv2.medianBlur(thresh, 5)

# # Find contours in the image
# contours, _ = cv2.findContours(median, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# # Iterate through the contours and check for the security features
# for contour in contours:
#     # Calculate the area and perimeter of the contour
#     area = cv2.contourArea(contour)
#     perimeter = cv2.arcLength(contour, True)
    
#     # Check for the watermark
#     if area > 10000 and area < 20000 and perimeter > 500:
#         print('Watermark detected')
#         # Draw a green rectangle around the detected watermark
#         x,y,w,h = cv2.boundingRect(contour)
#         cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
    
#     # Check for the security thread
#     if area > 1000 and area < 3000 and perimeter > 200:
#         print('Security thread detected')
#         # Draw a blue rectangle around the detected security thread
#         x,y,w,h = cv2.boundingRect(contour)
#         cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
    
#     # Check for the micro-lettering
#     if area > 50 and area < 500 and perimeter > 50 and perimeter < 200:
#         print('Micro-lettering detected')
#         # Draw a yellow rectangle around the detected micro-lettering
#         x,y,w,h = cv2.boundingRect(contour)
#         cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,255),2)
    
#     # Check for the intaglio printing
#     if area > 5000 and area < 10000 and perimeter > 300:
#         print('Intaglio printing detected')
#         # Draw a red rectangle around the detected intaglio printing
#         x,y,w,h = cv2.boundingRect(contour)
#         cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),2)
    
#     # Check for the see-through register
#     if area > 500 and area < 1000 and perimeter > 100 and perimeter < 200:
#         print('See-through register detected')
#         # Draw a purple rectangle around the detected see-through register
#         x,y,w,h = cv2.boundingRect(contour)
#         cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,255),2)

# # Display the image with the detected security features
# cv2.imshow('Detected Features', img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


import cv2
import matplotlib.pyplot as plt

# Load the image of the banknote
img = cv2.imread('image_data/Testing/100.jpg')
img = cv2.resize(img,(1500,650))

# Convert the image to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply a threshold to the image to separate the background from the foreground
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

# Apply a median filter to remove noise
median = cv2.medianBlur(thresh, 5)

# Find contours in the image
contours, _ = cv2.findContours(median, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# Create a figure with subplots to display images and graphs
fig, axs = plt.subplots(2, 2, figsize=(10, 10))

# Display the original image
axs[0, 0].imshow(cv2.cvtColor(cv2.imread('image_data/Testing/100.jpg'), cv2.COLOR_BGR2RGB))
axs[0, 0].set_title('Original Image')

# Display the thresholded image
axs[0, 1].imshow(thresh, cmap='gray')
axs[0, 1].set_title('Thresholded Image')

# Display the image after median filtering
axs[1, 0].imshow(median, cmap='gray')
axs[1, 0].set_title('Median Filtered Image')

# Iterate through the contours and check for the security features
for contour in contours:
    # Calculate the area and perimeter of the contour
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Check for the watermark
    if area > 10000 and area < 20000 and perimeter > 500:
        print('Watermark detected')
        # Draw a green rectangle around the detected watermark
        x,y,w,h = cv2.boundingRect(contour)
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

    # Check for the security thread
    if area > 1000 and area < 3000 and perimeter > 200:
        print('Security thread detected')
        # Draw a blue rectangle around the detected security thread
        x,y,w,h = cv2.boundingRect(contour)
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)

# Display the image with the detected security features
axs[1, 1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axs[1, 1].set_title('Detected Features')

# Show the plots
plt.show()

cv2.waitKey(0)
cv2.destroyAllWindows()
