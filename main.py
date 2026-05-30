import os
pip install keras
pip install --upgrade keras tensorflow

from keras.preprocessing import image
import cv2
categories = ['with_mask','without_mask']
data = []
for category in categories:
    
    path = os.path.join('train',category)
    
    label = categories.index(category)

    for file in os.listdir(path):


        img_path=os.path.join(path,file)
        img=cv2.imread(img_path)




        img = cv2.imread(img_path)
        if img is None:
            print(f"Error loading image: {img_path}")
            continue  
        img = cv2.resize(img, (224, 224))


        

        img=cv2.resize(img,(224,224))

        data.append([img,label])

        
        #print(img_path)
        #print(file)
        #break
    #print(path)
import random
random.shuffle(data)
x = []
y = []
for features,label in data:
    x.append(features)
    y.append(label)
import numpy as np
x = np.array(x)
y = np.array(y)
x = x/255

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
x_train.shape
x_test.shape
from tensorflow.keras.applications import VGG16

vgg = VGG16()
from keras import Sequential
model = Sequential()
for layer in vgg.layers[:-1]:
    model.add(layer)
for layer in model.layers:
    layer.trainable=False
from keras.layers import Dense
model.add(Dense(1,activation='sigmoid'))

model.compile(optimizer='Adam',loss='binary_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train,epochs=2,validation_data=(x_test,y_test))
def detect_face_mask(img):
    # Ensure input is normalized and reshaped
    img = img / 255.0  # Normalize pixel values
    img = img.reshape(1, 224, 224, 3)  # Reshape for model input

    # Get prediction from the model
    y_pred = model.predict(img)

    # Debugging: Print raw prediction
    print("Raw model output:", y_pred[0][0])

    # Return 1 if probability > 0.5, else 0
    return y_pred[0][0]>0.5

haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_face(img):
    if haar.empty():
        raise ValueError("Haar Cascade XML file is not loaded properly")

    coords = haar.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
    return coords

sample1 = cv2.imread('img1.jpg')
sample1 = cv2.resize(sample1,(224,224))

detect_face_mask(sample1)
def draw_label(img,text,pos,bg_color):

    text_size = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,1,cv2.FILLED)

    end_x = pos[0] + text_size[0][0] + 2
    end_y = pos[1] + text_size[0][1] - 2

    cv2.rectangle(img,pos,(end_x,end_y),bg_color,cv2.FILLED)
    cv2.putText(img,text,pos,cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),1,cv2.LINE_AA)
    
    
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Error: Could not read frame from webcam.")
        break

    img = cv2.resize(frame, (224, 224))

    y_pred = detect_face_mask(img)
    

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    coords = detect_face(gray_frame)  

    for x, y, w, h in coords:
    
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)

    
    if y_pred == 0:
        draw_label(frame,"Mask", (30, 30), (0, 0, 255)) 
          
    else:
         draw_label(frame, "No Mask", (30, 30), (0, 255, 0))

    
    
    cv2.imshow("window", frame)

    if cv2.waitKey(10) & 0xFF == ord('x'):
        break
cap.release()
cv2.destroyAllWindows()





