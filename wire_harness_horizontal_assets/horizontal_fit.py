"""固定 HSV 导线前景 + 逐列中位点 + Huber 整束水平角。"""
import math
import cv2
import numpy as np

def normalize_angle(degrees):return (float(degrees)+90)%180-90

def fit(points):
    pts=np.asarray(points,np.float32).reshape(-1,2)
    vx,vy,x,y=map(float,cv2.fitLine(pts,cv2.DIST_HUBER,0,.005,.005).ravel())
    if vx<0:vx,vy=-vx,-vy
    angle=normalize_angle(math.degrees(math.atan2(vy,vx)))
    return angle,[vx,vy,x,y]

def global_median(mask,trim=.1):
    h,w=mask.shape;out={'method':'median','status':'unavailable','angle_deg':None,'points':[],'line':None}
    if not mask.any() or mask.mean()>.95:return dict(out,reason='empty_or_near_full')
    pts=[]
    for x in range(math.ceil(trim*w),math.floor((1-trim)*w)):
        ys=np.flatnonzero(mask[:,x])
        if len(ys)>=2:pts.append([x,float(np.median(ys))])
    if len(pts)<10:return dict(out,reason='too_few_column_points')
    angle,line=fit(pts);vx,vy,x,y=line
    if abs(vx)<1e-6:return dict(out,reason='vertical_direction')
    slope=vy/vx;residual=np.asarray(pts)[:,1]-(slope*(np.asarray(pts)[:,0]-x)+y)
    endpoints=[[pts[0][0],slope*(pts[0][0]-x)+y],[pts[-1][0],slope*(pts[-1][0]-x)+y]]
    return dict(out,status='ok',reason=None,angle_deg=angle,points=pts,line=endpoints,
                residual_p95_px=float(np.percentile(np.abs(residual),95)),trim=trim)


def color_mask(bgr):
    """OpenCV uint8 BGR 输入；输出 bool 掩码，不做形态学修补。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (cv2.inRange(hsv, (0, 80, 35), (135, 255, 255)) |
            cv2.inRange(hsv, (168, 80, 35), (179, 255, 255))) > 0


def estimate_horizontalness(bgr):
    mask = color_mask(bgr)
    h, w = mask.shape
    if w < h:
        result = dict(status='unavailable', reason='vertical_harness_not_horizontal',
                      angle_deg=None, points=[], line=None)
    else:
        result = global_median(mask, trim=0.1)
    return mask, result
