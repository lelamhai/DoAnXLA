# GenerateTrainingData.py
# Module to generate training data from character image

import cv2
import numpy as np
import os

# Standard size for each character
RESIZED_CHAR_IMAGE_WIDTH = 20
RESIZED_CHAR_IMAGE_HEIGHT = 30

# Define the order of characters in training image (left to right, top to bottom)
# Each line in your image has: A B C D E F G H K L M N P Q R S T U V X Y Z 0 1 2 3
#                              4 5 6 7 8 9
TRAINING_CHARS = "ABCDEFGHKLMNPQRSTUVXYZ0123456789"

###################################################################################################
def main():
    # Training image path
    training_image_path = "training_chars.png"
    
    # Check if file exists
    if not os.path.exists(training_image_path):
        print(f"Error: File not found {training_image_path}")
        print("Please put training image in project folder with name 'training_chars.png'")
        return
    
    # Read image
    imgTraining = cv2.imread(training_image_path)
    
    if imgTraining is None:
        print("Error: Cannot read training image")
        return
    
    print(f"Image loaded: {training_image_path}")
    print(f"Image size: {imgTraining.shape}")
    
    # Convert to grayscale
    imgGray = cv2.cvtColor(imgTraining, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    imgBlurred = cv2.GaussianBlur(imgGray, (5, 5), 0)
    
    # Threshold to create binary image (inverted because black chars on white background)
    imgThresh = cv2.adaptiveThreshold(imgBlurred, 255, 
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
    
    # Show threshold image for checking
    cv2.imshow("Threshold Image", imgThresh)
    
    # Find all contours
    contours, hierarchy = cv2.findContours(imgThresh.copy(), 
                                            cv2.RETR_EXTERNAL, 
                                            cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Found {len(contours)} contours")
    
    # Filter and get bounding box of valid contours
    validContours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspectRatio = w / h if h > 0 else 0
        
        # Filter contours too small or wrong aspect ratio
        if area > 100 and 0.1 < aspectRatio < 1.5 and h > 15:
            validContours.append((x, y, w, h, contour))
    
    print(f"Valid contours: {len(validContours)}")
    
    # Sort contours by position: top to bottom, left to right
    validContours = sortContoursByPosition(validContours, imgTraining.shape[0])
    
    print(f"Characters to train: {len(TRAINING_CHARS)}")
    
    # Check if contours count matches character count
    chars_per_set = len(TRAINING_CHARS)
    num_sets = len(validContours) // chars_per_set
    
    if len(validContours) % chars_per_set != 0:
        print(f"Warning: Contours count ({len(validContours)}) not divisible by chars count ({chars_per_set})")
        print("You may need to adjust manually or check the image")
    
    print(f"Detected {num_sets} character sets in image")
    
    # Draw bounding boxes on image for checking
    imgWithBoxes = imgTraining.copy()
    for i, (x, y, w, h, contour) in enumerate(validContours):
        cv2.rectangle(imgWithBoxes, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # Show index number
        cv2.putText(imgWithBoxes, str(i), (x, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    cv2.imshow("Detected Characters", imgWithBoxes)
    print("\nPress any key to continue generating training data...")
    print("Press 'q' to quit")
    
    key = cv2.waitKey(0)
    if key == ord('q'):
        cv2.destroyAllWindows()
        return
    
    # Create training data
    classifications = []
    flattenedImages = []
    
    for i, (x, y, w, h, contour) in enumerate(validContours):
        # Determine corresponding character (repeat for each set)
        charIndex = i % chars_per_set
        currentChar = TRAINING_CHARS[charIndex]
        
        # Crop character from threshold image
        imgROI = imgThresh[y:y+h, x:x+w]
        
        # Resize to standard size
        imgROIResized = cv2.resize(imgROI, (RESIZED_CHAR_IMAGE_WIDTH, RESIZED_CHAR_IMAGE_HEIGHT))
        
        # Save classification (ASCII code)
        classifications.append(ord(currentChar))
        
        # Flatten and save image data
        flattenedImage = imgROIResized.reshape((1, RESIZED_CHAR_IMAGE_WIDTH * RESIZED_CHAR_IMAGE_HEIGHT))
        flattenedImages.append(flattenedImage)
        
        print(f"Processed char {i+1}/{len(validContours)}: '{currentChar}' (ASCII: {ord(currentChar)})")
    
    # Convert to numpy arrays
    classifications = np.array(classifications, dtype=np.float32)
    flattenedImages = np.vstack(flattenedImages).astype(np.float32)
    
    # Save to files
    np.savetxt("classifications.txt", classifications)
    np.savetxt("flattened_images.txt", flattenedImages)
    
    print("\n" + "="*50)
    print("COMPLETED!")
    print("="*50)
    print(f"Created {len(classifications)} training samples")
    print(f"Unique characters: {len(set(classifications))}")
    print(f"Files created:")
    print(f"  - classifications.txt ({len(classifications)} lines)")
    print(f"  - flattened_images.txt ({len(flattenedImages)} lines x {RESIZED_CHAR_IMAGE_WIDTH * RESIZED_CHAR_IMAGE_HEIGHT} columns)")
    
    cv2.destroyAllWindows()

###################################################################################################
def sortContoursByPosition(contours, imageHeight):
    """
    Sort contours by position: top to bottom, left to right
    """
    if len(contours) == 0:
        return contours
    
    # Calculate average height of characters to split lines
    avgHeight = sum([h for x, y, w, h, c in contours]) / len(contours)
    lineThreshold = avgHeight * 1.5  # Threshold to distinguish lines
    
    # Group contours by line
    lines = []
    contours = sorted(contours, key=lambda c: c[1])  # Sort by y first
    
    currentLine = [contours[0]]
    currentLineY = contours[0][1]
    
    for i in range(1, len(contours)):
        x, y, w, h, c = contours[i]
        
        # If y is too far from current line, create new line
        if abs(y - currentLineY) > lineThreshold:
            lines.append(currentLine)
            currentLine = [(x, y, w, h, c)]
            currentLineY = y
        else:
            currentLine.append((x, y, w, h, c))
    
    # Add last line
    if currentLine:
        lines.append(currentLine)
    
    print(f"Detected {len(lines)} lines of characters")
    
    # Sort each line by x (left to right)
    sortedContours = []
    for line in lines:
        lineSorted = sorted(line, key=lambda c: c[0])
        sortedContours.extend(lineSorted)
        print(f"  - Line has {len(lineSorted)} characters")
    
    return sortedContours

###################################################################################################
def interactiveMode():
    """
    Interactive mode: allow user to input character for each contour
    Useful when character order doesn't follow TRAINING_CHARS
    """
    training_image_path = "training_chars.png"
    
    if not os.path.exists(training_image_path):
        print(f"Error: File not found {training_image_path}")
        return
    
    imgTraining = cv2.imread(training_image_path)
    imgGray = cv2.cvtColor(imgTraining, cv2.COLOR_BGR2GRAY)
    imgBlurred = cv2.GaussianBlur(imgGray, (5, 5), 0)
    imgThresh = cv2.adaptiveThreshold(imgBlurred, 255, 
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
    
    contours, _ = cv2.findContours(imgThresh.copy(), 
                                    cv2.RETR_EXTERNAL, 
                                    cv2.CHAIN_APPROX_SIMPLE)
    
    validContours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspectRatio = w / h if h > 0 else 0
        if area > 100 and 0.1 < aspectRatio < 1.5 and h > 15:
            validContours.append((x, y, w, h, contour))
    
    validContours = sortContoursByPosition(validContours, imgTraining.shape[0])
    
    classifications = []
    flattenedImages = []
    
    print("\nINTERACTIVE MODE")
    print("Press the key corresponding to the displayed character")
    print("Press 'ESC' to skip character, 'q' to quit\n")
    
    for i, (x, y, w, h, contour) in enumerate(validContours):
        imgROI = imgThresh[y:y+h, x:x+w]
        imgROIResized = cv2.resize(imgROI, (RESIZED_CHAR_IMAGE_WIDTH, RESIZED_CHAR_IMAGE_HEIGHT))
        
        # Phóng to để dễ nhìn
        imgDisplay = cv2.resize(imgROIResized, (100, 150))
        cv2.imshow("Current Character", imgDisplay)
        
        # Highlight ký tự trong ảnh gốc
        imgWithHighlight = imgTraining.copy()
        cv2.rectangle(imgWithHighlight, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.imshow("Training Image", imgWithHighlight)
        
        print(f"Character {i+1}/{len(validContours)}: Press corresponding key...")
        
        key = cv2.waitKey(0)
        
        if key == ord('q'):
            break
        elif key == 27:  # ESC
            print("  -> Skipped")
            continue
        else:
            char = chr(key).upper()
            classifications.append(ord(char))
            flattenedImage = imgROIResized.reshape((1, RESIZED_CHAR_IMAGE_WIDTH * RESIZED_CHAR_IMAGE_HEIGHT))
            flattenedImages.append(flattenedImage)
            print(f"  -> '{char}'")
    
    if len(classifications) > 0:
        classifications = np.array(classifications, dtype=np.float32)
        flattenedImages = np.vstack(flattenedImages).astype(np.float32)
        
        np.savetxt("classifications.txt", classifications)
        np.savetxt("flattened_images.txt", flattenedImages)
        
        print(f"\nSaved {len(classifications)} samples!")
    
    cv2.destroyAllWindows()

###################################################################################################
if __name__ == "__main__":
    print("="*50)
    print("GENERATE TRAINING DATA")
    print("="*50)
    print("\nRunning in Automatic mode...")
    main()
