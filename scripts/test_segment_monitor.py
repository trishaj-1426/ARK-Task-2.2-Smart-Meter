"""Synthetic, offline checks for seven-segment brightness decoding."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"edge"))
from segment_monitor import PATTERNS,ZONES,segment_reading

def render(pattern):
    height,width=200,120
    image=np.zeros((height,width,3),dtype=np.uint8)
    for bit,(xa,ya,xb,yb) in zip(pattern,ZONES):
        if bit=="1":
            x1,y1=int(xa*width)+2,int(ya*height)+2
            x2,y2=int(xb*width)-2,int(yb*height)-2
            cv2.rectangle(image,(x1,y1),(x2,y2),(255,255,255),-1)
    return image

def main():
    failures=[]
    for expected,pattern in PATTERNS.items():
        result=segment_reading(render(pattern),[0,0,120,200])
        if result["symbol"]!=expected or result["bits"]!=pattern:
            failures.append({"expected":expected,"result":result})
    for value in (0, 128, 255):
        blank_frame=np.full((200,120,3),value,dtype=np.uint8)
        blank=segment_reading(blank_frame,[0,0,120,200])
        if blank["symbol"]!="?":
            failures.append({"expected":f"? for uniform blank {value}","result":blank})
    ambiguous=render("0110001")
    ambiguous_result=segment_reading(ambiguous,[0,0,120,200])
    if ambiguous_result["symbol"]!="?":
        failures.append({"expected":"? for one-bit ambiguous pattern","result":ambiguous_result})
    invalid=segment_reading(np.zeros((20,20,3),dtype=np.uint8),[40,40,50,50])
    if invalid["symbol"]!="?":
        failures.append({"expected":"? for empty crop","result":invalid})
    if failures:
        raise SystemExit(f"Synthetic segment checks failed: {failures}")
    print(f"Passed {len(PATTERNS)} synthetic symbols plus three uniform blanks, an ambiguous pattern and empty-crop check.")

if __name__=="__main__":
    main()
