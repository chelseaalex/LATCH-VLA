"""Panda kinematics and TRAIN-calibrated RGB table-plane geometry.

Runtime uses only the fixed robot description, joint proprioception and RGB
target pixels. Simulator object poses are permitted only in TRAIN calibration.
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from settings import URDF


def numbers(value):return np.fromstring(value,sep=' ')


class PandaGeometry:
    def __init__(self,tool_offset=None):
        root=ET.parse(URDF).getroot();by_child={j.find('child').get('link'):j for j in root.findall('joint')};joint=[];link='panda_hand_tcp'
        while link in by_child:
            j=by_child[link];joint.append(j);link=j.find('parent').get('link')
        self.chain=[];self.lower=[];self.upper=[];self.velocity=[];self.joint_names=[]
        for j in reversed(joint):
            origin=j.find('origin');transform=np.eye(4)
            if origin is not None:transform[:3,:3]=Rotation.from_euler('xyz',numbers(origin.get('rpy','0 0 0'))).as_matrix();transform[:3,3]=numbers(origin.get('xyz','0 0 0'))
            variable=j.get('type')=='revolute';axis=numbers(j.find('axis').get('xyz','0 0 1')) if variable else None
            self.chain.append((transform,axis))
            if variable:
                lim=j.find('limit');self.lower.append(float(lim.get('lower')));self.upper.append(float(lim.get('upper')));self.velocity.append(float(lim.get('velocity')));self.joint_names.append(j.get('name'))
        assert self.joint_names==[f'panda_joint{i}' for i in range(1,8)]
        self.lower=np.asarray(self.lower);self.upper=np.asarray(self.upper);self.velocity=np.asarray(self.velocity);self.tool_offset=np.zeros(3) if tool_offset is None else np.asarray(tool_offset)
    def pose(self,q,jacobian=False):
        transform=np.eye(4);transform[:3,3]=[-.615,0,0];index=0;origins=[];axes=[]
        for origin,axis in self.chain:
            transform=transform@origin
            if axis is not None:
                origins.append(transform[:3,3].copy());axes.append(transform[:3,:3]@axis);motion=np.eye(4);motion[:3,:3]=Rotation.from_rotvec(axis*float(q[index])).as_matrix();transform=transform@motion;index+=1
        transform[:3,3]+=transform[:3,:3]@self.tool_offset
        if not jacobian:return transform
        axes=np.asarray(axes);origins=np.asarray(origins);return transform,np.r_[np.cross(axes,transform[:3,3]-origins).T,axes.T]
    def solve(self,seed,position,rotation,iterations=12):
        q=np.clip(np.asarray(seed[:7],float),self.lower+.002,self.upper-.002);weights=np.array([1,1,1,.12,.12,.12])
        for _ in range(iterations):
            pose,j=self.pose(q,True);err=np.r_[np.asarray(position)-pose[:3,3],Rotation.from_matrix(np.asarray(rotation)@pose[:3,:3].T).as_rotvec()];e=err*weights;j=j*weights[:,None]
            if np.linalg.norm(err[:3])<.001 and np.linalg.norm(err[3:])<.02:break
            dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*1e-4,e);q=np.clip(q+np.clip(dq,-.15,.15),self.lower+.002,self.upper-.002)
        return q


def table_xy(h,pixel):
    value=np.asarray(h)@np.r_[pixel,1.];return value[:2]/value[2]


def image_points(component,rgb):
    x0,y0,x1,y1=np.round(component['bbox']).astype(int);x0=max(0,x0);y0=max(0,y0);x1=min(255,x1);y1=min(255,y1);patch=rgb[y0:y1+1,x0:x1+1].astype(float);channel=['red','green','blue'].index(component['color'])
    mask=(patch[...,channel]>180)&(patch[...,channel]>1.6*(patch.sum(-1)-patch[...,channel]));yy,xx=np.where(mask)
    center=np.asarray(component['center']);box=(np.asarray([x0,y0])+[x1,y1])/2
    if len(xx)>=4:
        bright=np.array([xx.mean()+x0,yy.mean()+y0]);bright_box=np.array([(xx.min()+xx.max())/2+x0,(yy.min()+yy.max())/2+y0])
    else:bright=bright_box=center
    # A split object's bounding rectangle can still contain bright pixels from
    # its neighbor. Reconstruct the detector's pixel ownership, rather than
    # averaging every bright pixel inside that overlapping rectangle.
    from scipy.ndimage import label
    a=np.asarray(rgb,np.float32);raw=(a[...,channel]>80)&(a[...,channel]>(1.8 if channel==0 else 1.5)*(a.sum(-1)-a[...,channel]));labels,n=label(raw);owned=[]
    for j in range(1,n+1):
        part=labels==j;ys,xs=np.nonzero(part)
        if not 10<=len(ys)<=1000:continue
        seeds,ns=label(part&(a[...,channel]>=180));centers=[]
        for k in range(1,ns+1):
            sy,sx=np.nonzero(seeds==k)
            if len(sy)>=6:centers.append([float(sx.mean()),float(sy.mean())])
        if len(centers)>1:
            ix=np.linalg.norm(np.stack([xs,ys],1)[:,None]-np.asarray(centers)[None],axis=2).argmin(1);groups=[(ys[ix==i],xs[ix==i]) for i in range(len(centers))]
        else:groups=[(ys,xs)]
        for ys,xs in groups:
            if not 10<=len(ys)<=500:continue
            values=a[ys,xs];keep=(values[:,channel]>180)&(values[:,channel]>1.6*(values.sum(-1)-values[:,channel]))
            if keep.sum()>=4:owned.append((np.linalg.norm(np.array([xs.mean(),ys.mean()])-center),np.array([xs[keep].mean(),ys[keep].mean()])))
    associated=min(owned,key=lambda v:v[0])[1] if owned else bright
    return dict(center=center,bbox_center=box,bright_center=bright,bright_bbox=bright_box,associated_bright_center=associated)

