import cv2
import numpy as np
import matplotlib.pyplot as plt

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink"
)



# TODO: 배운 기술(이미지 전처리, 특징 추출)을 활용하여 실시간으로 객체를 검출

kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

while True:
    ret, frame=cap.read()
    if not ret:
        break

    blur=cv2.GaussianBlur(frame, (5,5),0)
    lab=cv2.cvtColor(blur,cv2.COLOR_BGR2LAB)

    mask=cv2.inRange(lab, green_lower, green_upper)

    mask=cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask=cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _=cv2.findContours(
        mask,cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c=max(contours, key=cv2.contourArea)
        if cv2.contourArea(c)>500:
            (x,y), r=cv2.minEnclosingCircle(c)
            x,y,r=int(x),int(y),int(r)
            center=(int(x),int(y))
            cv2.circle(frame,center, int(r), (0,255,0),2)
            cv2.circle(frame, center, 4, (0,0,255),-1)
            
    cv2.imshow("VideoCapture with GStreamer", frame)
    cv2.imshow("mask",mask)
    if cv2.waitKey(1)& 0xFF==ord("q"):
        break

cap.release()
cv2.destroyAllWindows()    
            

# 초록 LAB lower/upper range



# TODO: 각 프레임 이미지를 전처리
# TODO: Color Segmentation으로 Binary Mask 생성
# TODO: Morphological Operation을 적용하여 객체 영역 추출
# TODO: 객체의 중심과 반지름을 구해 프레임 위에 overlay