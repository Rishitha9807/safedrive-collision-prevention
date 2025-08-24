# Detailed Guide

## What happens
1) Two cameras capture images at the same time.  
2) A stereo algorithm makes a **depth map** (near/far).  
3) An **AI model** finds objects (person, car, truck).  
4) We combine the object box with the depth map to get **distance in meters**.  
5) If distance < **3 m** (configurable), raise **ALERT** (and beep on Jetson).

## Why this matters
- Prevents collisions (transport, healthcare, robotics).  
- Real-time system on embedded hardware (Jetson Nano).  
- Great learning: computer vision + AI + hardware.
