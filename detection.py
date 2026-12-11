import os
import cv2
import numpy as np
import urllib.request

# Set CAMERA_STREAM_URL in your environment to avoid hard-coding a local IP.
url = os.getenv("CAMERA_STREAM_URL", "http://192.168.1.100:81/stream")

whT = 320
confThreshold = 0.5
nmsThreshold = 0.3

classesfile = 'coco.names'
classNames = []
with open(classesfile, 'rt') as f:
    classNames = f.read().rstrip('\n').split('\n')

modelConfig = 'yolov3.cfg'
modelWeights = 'yolov3.weights'
net = cv2.dnn.readNetFromDarknet(modelConfig, modelWeights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

def findObject(outputs, im):
    hT, wT, cT = im.shape
    bbox = []
    classIds = []
    confs = []
    for output in outputs:
        for det in output:
            scores = det[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > confThreshold:
                w, h = int(det[2] * wT), int(det[3] * hT)
                x, y = int((det[0] * wT) - w / 2), int((det[1] * hT) - h / 2)
                bbox.append([x, y, w, h])
                classIds.append(classId)
                confs.append(float(confidence))

    indices = cv2.dnn.NMSBoxes(bbox, confs, confThreshold, nmsThreshold)

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = bbox[i]
            cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 255), 2)
            cv2.putText(
                im,
                f'{classNames[classIds[i]].upper()} {int(confs[i] * 100)}%',
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 255),
                2
            )
            print(f'Detected: {classNames[classIds[i]]}')


try:
    print(f"Connecting to camera stream: {url}")
    stream = urllib.request.urlopen(url, timeout=10)
except Exception as e:
    print(f"Connection failed: {e}")
    raise SystemExit(1)

bytes_data = bytes()
print("Start...")

while True:
    bytes_data += stream.read(1024)
    a = bytes_data.find(b'\xff\xd8')
    b = bytes_data.find(b'\xff\xd9')

    if a != -1 and b != -1:
        jpg = bytes_data[a:b + 2]
        bytes_data = bytes_data[b + 2:]
        imgnp = np.frombuffer(jpg, dtype=np.uint8)
        im = cv2.imdecode(imgnp, cv2.IMREAD_COLOR)

        if im is not None:
            im = cv2.flip(im, -1)
            blob = cv2.dnn.blobFromImage(
                im, 1 / 255, (whT, whT), [0, 0, 0], 1, crop=False
            )
            net.setInput(blob)
            layernames = net.getLayerNames()
            outputNames = [
                layernames[i - 1] for i in net.getUnconnectedOutLayers()
            ]
            outputs = net.forward(outputNames)
            findObject(outputs, im)
            cv2.imshow('YOLO Object Detection', im)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

stream.close()
cv2.destroyAllWindows()
