import cv2
import argparse
import numpy as np
from firebase import Firebase
Config = { 
  "apiKey": "AIzaSyDD_rLvl_RQgvogOquNq5m1oVwFZDdXodo",
  "authDomain": "overcrowd-detection.firebaseapp.com",
  "storageBucket": "overcrowd-detection.firebasestorage.app",
  "databaseURL":"https://overcrowd-detection-default-rtdb.firebaseio.com/"
}
firebase = Firebase(Config)
db = firebase.database()

human_limit = 3
bus_Id = 102
bus_details = {'number plate':'KL58AF6232',
               'bus number': '3',
               'human count':'0',
               'crowd_status':'0'}

def get_output_layers(net):
    
    layer_names = net.getLayerNames()
    
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    #print(output_layers)

    return output_layers


def draw_prediction(img, class_id, confidence, x, y, x_plus_w, y_plus_h):

    label = str(classes[class_id])
    color = COLORS[class_id]

    cv2.rectangle(img, (x,y), (x_plus_w,y_plus_h), color, 2)
    cv2.putText(img, label, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    #print(label)
cam = cv2.VideoCapture(0)

classes = None

with open('yolov3.txt', 'r') as f:
    classes = [line.strip() for line in f.readlines()]

print(len(classes))
        
COLORS = np.random.uniform(0, 255, size=(len(classes)+30, 3))
while True:
    
    _,image = cam.read()

    Width = image.shape[1]
    Height = image.shape[0]
    scale = 0.00392
    
    net = cv2.dnn.readNet('yolov3.weights', 'yolov3.cfg')

    blob = cv2.dnn.blobFromImage(image, scale, (416,416), (0,0,0), True, crop=False)

    net.setInput(blob)

    outs = net.forward(get_output_layers(net))

    class_ids = []
    confidences = []
    boxes = []
    conf_threshold = 0.5
    nms_threshold = 0.4

    flag_bike = 0
    flag_person = 0

    for out in outs:
        for detection in out:
            #print(len(detection))
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.7:
                center_x = int(detection[0] * Width)
                center_y = int(detection[1] * Height)
                w = int(detection[2] * Width)
                h = int(detection[3] * Height)
                x = center_x - w / 2
                y = center_y - h / 2
                class_ids.append(class_id)
                confidences.append(float(confidence))
                boxes.append([x, y, w, h])



    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

    Human_count=0
    Cow_count=0
    Sheep_count=0
    elephant_Alert_flag=0
    dog_Alert_flag=0
    bear_Alert_flag=0

    Drinking_cow_count = 0
    Drinking_sheep_count = 0
    
    for i in indices:

            box = boxes[i]
            x = box[0]
            y = box[1]
            w = box[2]
            h = box[3]
            draw_prediction(image, class_ids[i], confidences[i], round(x), round(y), round(x+w), round(y+h))

            class_id = class_ids[i]

            label = str(classes[class_id])
            print(label)

            if(label=='Human'):
                Human_count+=1        

            
    #print(f'Human Count: + {Human_count}')

    
    cv2.putText(image, 'Human count  : '+ str(Human_count), (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)    

    
    cv2.rectangle(image, (0,round(2*Height/3)), (Width,round(2*Height/3)),(0,0,0), 2)

    
    bus_details['human count'] =  Human_count

    print(bus_details)
    bus_list = db.child('overcrowd detection').child('bus_list').get().val()
    if bus_list == None:
        bus_list = {}
    bus_list[bus_Id]=bus_details
    db.child('overcrowd detection').child('bus_list').set(bus_list)
    db.child('overcrowd detection').child('bus_details').set(bus_details)

    if(Human_count > human_limit):
        bus_details['crowd_status']= 'OverCrowd'
        cv2.putText(image, 'OverCrowd ', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)    
    else:
        bus_details['crowd_status'] ='Normal'


    
    cv2.imshow('object detection', image)
    if(cv2.waitKey(1) == ord('q')):
        cv2.imwrite('object-detection.jpg', image)
        break
    
cam.release()        
cv2.destroyAllWindows()
