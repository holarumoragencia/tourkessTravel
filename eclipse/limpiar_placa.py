import cv2, numpy as np
from PIL import Image
im=np.array(Image.open('assets/placa_eclipse.webp').convert('RGB'))
H,W=im.shape[:2]
hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV); v=hsv[...,2].astype(int); s=hsv[...,1].astype(int)
bright=((v>175)&(s<100))|((v>160)&(hsv[...,0]>18)&(hsv[...,0]<40)&(s>70))
mask=np.zeros((H,W),np.uint8)
for y0,y1,x0,x1 in [(70,195,70,1020),(205,280,240,845),(282,340,390,700),(352,450,250,830),(1145,1255,250,835),(875,1075,170,910)]:
    mask[y0:y1,x0:x1]=bright[y0:y1,x0:x1]*255
mask=cv2.dilate(mask,np.ones((9,9),np.uint8))
# rounded box outline
cv2.rectangle(mask,(116,842),(962,1107),255,10)
for cx,cy in [(125,851),(953,851),(125,1098),(953,1098)]: cv2.circle(mask,(cx,cy),14,255,-1)
cv2.circle(mask,(617,312),112,255,-1)
out=cv2.inpaint(im,mask,9,cv2.INPAINT_TELEA)
box=np.zeros((H,W),np.float32); box[849:1100,123:955]=1
box=cv2.GaussianBlur(box,(0,0),4)
out=np.clip(out.astype(np.float32)*(1+0.10*box[...,None]),0,255)
rng=np.random.default_rng(1); g=rng.normal(0,5,(H,W,1))
mk=cv2.GaussianBlur(mask.astype(np.float32)/255,(0,0),2)[...,None]
out=np.clip(out+g*mk,0,255).astype(np.uint8)
Image.fromarray(out).save('assets/placa_limpia.png')
