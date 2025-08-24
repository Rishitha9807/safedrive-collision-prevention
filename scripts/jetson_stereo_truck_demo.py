#!/usr/bin/env python3
import os, time, argparse
import cv2
import numpy as np

class Buzzer:
    def __init__(self, gpio_pin=18):
        self.pin = gpio_pin
        self.gpio = None
        try:
            import Jetson.GPIO as GPIO
            self.gpio = GPIO
            GPIO.setmode(GPIO.BCM); GPIO.setup(self.pin, GPIO.OUT, initial=GPIO.LOW)
        except Exception:
            self.gpio = None

    def beep(self, duration_s=0.1):
        if self.gpio is None:
            print("[ALERT] Beep!")
            time.sleep(duration_s); return
        self.gpio.output(self.pin, self.gpio.HIGH); time.sleep(duration_s)
        self.gpio.output(self.pin, self.gpio.LOW)

    def cleanup(self):
        if self.gpio: self.gpio.cleanup(self.pin)

class Detector:
    def __init__(self, yolo_onnx="models/yolov5n.onnx", conf=0.35):
        self.conf = conf
        self.use_yolo = os.path.exists(yolo_onnx)
        if self.use_yolo:
            self.net = cv2.dnn.readNetFromONNX(yolo_onnx)
            self.size = (640,640)
            self.labels = ["person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light"]
        else:
            proto = "models/MobileNetSSD_deploy.prototxt"
            caffem = "models/MobileNetSSD_deploy.caffemodel"
            if not (os.path.exists(proto) and os.path.exists(caffem)):
                raise FileNotFoundError("Add models/yolov5n.onnx OR MobileNetSSD files in models/")
            self.net = cv2.dnn.readNetFromCaffe(proto, caffem)
            self.labels = ["background","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair",
                           "cow","diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa","train","tvmonitor"]

    def __call__(self, img):
        if self.use_yolo:
            blob = cv2.dnn.blobFromImage(img, 1/255.0, self.size, swapRB=True, crop=False)
            self.net.setInput(blob)
            out = np.squeeze(self.net.forward())
            if out.ndim == 1: out = out[None,:]
            H,W = img.shape[:2]; res=[]
            for row in out:
                cx,cy,w,h = row[:4]; conf=row[4]; cls=row[5:]; k=int(np.argmax(cls)); score=float(conf*cls[k])
                if score<self.conf: continue
                x=int((cx-w/2)*W/self.size[0]); y=int((cy-h/2)*H/self.size[1])
                ww=int(w*W/self.size[0]); hh=int(h*H/self.size[1])
                res.append((x,y,x+ww,y+hh, self.labels[k] if k<len(self.labels) else str(k), score))
            return res
        else:
            blob = cv2.dnn.blobFromImage(cv2.resize(img,(300,300)),0.007843,(300,300),127.5)
            self.net.setInput(blob); det=self.net.forward()
            H,W=img.shape[:2]; res=[]
            for i in range(det.shape[2]):
                score=float(det[0,0,i,2]); 
                if score<self.conf: continue
                k=int(det[0,0,i,1])
                x1=int(det[0,0,i,3]*W); y1=int(det[0,0,i,4]*H)
                x2=int(det[0,0,i,5]*W); y2=int(det[0,0,i,6]*H)
                res.append((x1,y1,x2,y2, self.labels[k] if k<len(self.labels) else str(k), score))
            return res

def build_sgbm(num_disp=96, block=5):
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                 P1=8*3*block*block, P2=32*3*block*block,
                                 disp12MaxDiff=1, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=1, preFilterCap=63,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

def open_csi(sensor_id=0, w=640, h=480, fps=15):
    pipe=(f"nvarguscamerasrc sensor-id={sensor_id} ! video/x-raw(memory:NVMM), "
          f"width=(int){w}, height=(int){h}, framerate=(fraction){fps}/1, format=(string)NV12 ! "
          f"nvvidconv ! video/x-raw, format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! appsink")
    return cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)

def open_usb(idx=0, w=640, h=480, fps=15):
    cap=cv2.VideoCapture(idx); cap.set(3,w); cap.set(4,h); cap.set(5,fps); return cap

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csi", action="store_true")
    ap.add_argument("--left-id", type=int, default=0)
    ap.add_argument("--right-id", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--baseline-m", type=float, default=0.06)
    ap.add_argument("--focal-px", type=float, default=700.0)
    ap.add_argument("--radius-m", type=float, default=3.0)
    ap.add_argument("--buzzer-pin", type=int, default=18)
    ap.add_argument("--yolo", type=str, default="models/yolov5n.onnx")
    ap.add_argument("--conf", type=float, default=0.35)
    args=ap.parse_args()

    capL = open_csi(args.left_id,args.width,args.height,args.fps) if args.csi else open_usb(args.left_id,args.width,args.height,args.fps)
    capR = open_csi(args.right_id,args.width,args.height,args.fps) if args.csi else open_usb(args.right_id,args.width,args.height,args.fps)
    if not (capL.isOpened() and capR.isOpened()):
        print("Could not open cameras."); return

    sgbm=build_sgbm(); det=Detector(args.yolo,args.conf); buzz=Buzzer(args.buzzer_pin)
    try:
        while True:
            okL,left=capL.read(); okR,right=capR.read()
            if not (okL and okR): print("Camera read failed."); break
            gL=cv2.cvtColor(left,cv2.COLOR_BGR2GRAY); gR=cv2.cvtColor(right,cv2.COLOR_BGR2GRAY)
            disp=sgbm.compute(gL,gR).astype(np.float32)/16.0
            dv=(disp-disp.min())/(disp.max()-disp.min()+1e-6)
            disp_color=cv2.applyColorMap((dv*255).astype(np.uint8), cv2.COLORMAP_PLASMA)
            detections=det(left)
            min_d=float("inf")
            for (x1,y1,x2,y2,label,score) in detections:
                x1=max(0,x1); y1=max(0,y1); x2=min(left.shape[1]-1,x2); y2=min(left.shape[0]-1,y2)
                if x2<=x1 or y2<=y1: continue
                roi=disp[y1:y2,x1:x2]; valid=roi[roi>0]
                if valid.size==0: continue
                d_med=float(np.median(valid))
                dist=(args.focal_px*args.baseline_m)/d_med if d_med>0 else float("inf")
                min_d=min(min_d, dist)
                cv2.rectangle(left,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(left,f"{label} {dist:.2f}m",(x1,max(0,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
            if min_d<args.radius_m:
                buzz.beep(0.1)
                cv2.putText(left,f"ALERT: {min_d:.2f}m",(10,30),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,255),2)
            vis=cv2.hconcat([left, disp_color])
            cv2.imshow("Stereo Truck Demo", vis)
            if (cv2.waitKey(1)&0xFF) in (27, ord('q')): break
    finally:
        capL.release(); capR.release(); buzz.cleanup(); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
