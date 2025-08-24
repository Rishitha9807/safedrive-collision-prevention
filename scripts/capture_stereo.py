import cv2, argparse, os
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--left-id',type=int,default=0)
    ap.add_argument('--right-id',type=int,default=1)
    ap.add_argument('--outdir',type=str,default='data/captures')
    args=ap.parse_args()
    os.makedirs(args.outdir,exist_ok=True)
    L=cv2.VideoCapture(args.left_id); R=cv2.VideoCapture(args.right_id)
    i=0; print("Press q to quit.")
    while True:
        okL,a=L.read(); okR,b=R.read()
        if not(okL and okR): break
        cv2.imshow("stereo", cv2.hconcat([a,b]))
        cv2.imwrite(f"{args.outdir}/left_{i:05d}.png", a)
        cv2.imwrite(f"{args.outdir}/right_{i:05d}.png", b)
        i+=1
        if (cv2.waitKey(1)&0xFF) in (27, ord('q')): break
    L.release(); R.release(); cv2.destroyAllWindows()
if __name__=="__main__": main()
