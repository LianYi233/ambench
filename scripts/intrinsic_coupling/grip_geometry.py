"""Geometry-defined finger-pad reference, not a measured contact point.

The distal planar inner surface of the existing FA-Hexa finger collision
mesh is clipped at x=19 mm (end of proximal mounting geometry).
No object pose or grasp outcome is used to locate this reference.
"""
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from plan import URDF,require,digest

FINGER_NAMES=("manipulation_lfinger_link","manipulation_rfinger_link")
JOINT_NAMES=("arm_lfinger_joint","arm_rfinger_joint")
PAD_START_M=.019


def clip_x(poly,limit):
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        ia,ib=a[0]>=limit,b[0]>=limit
        if ia:out.append(a)
        if ia!=ib:out.append(a+(b-a)*(limit-a[0])/(b[0]-a[0]))
    return out


def mesh_pad(mesh,scale):
    raw=Path(mesh).read_bytes()
    n=struct.unpack_from("<I",raw,80)[0]
    require(len(raw)==84+50*n,"Expected original binary STL finger mesh")
    triangles=[];total=0.;weighted=np.zeros(3);points=[]
    for i in range(n):
        xyz=np.array(struct.unpack_from("<12f",raw,84+50*i) [3:]).reshape(3,3)*scale
        triangles.append(xyz)
        cross=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
        if np.linalg.norm(cross)<1e-14:continue
        # Face normal and plane, not the outer tapered surface or mounting holes.
        if cross[1]/np.linalg.norm(cross)>-.99 or np.max(abs(xyz[:,1]))>.0001:continue
        poly=clip_x(xyz,PAD_START_M)
        for j in range(1,len(poly)-1):
            a,b,c=poly[0],poly[j],poly[j+1]
            area=np.linalg.norm(np.cross(b-a,c-a))/2
            total+=area;weighted+=area*(a+b+c)/3
            points.extend((a,b,c))
    require(total>0,"No distal inner pad surface in STL")
    centroid=weighted/total
    bound=np.array([np.min(points,axis=0),np.max(points,axis=0)])
    require(np.allclose(bound[:,0],[.019,.114],atol=.0003) and
            np.allclose(bound[:,2],[-.013,.013],atol=.0003) and
            np.isclose(total,.095*.026,rtol=.03),"Finger pad geometry changed")
    return centroid,np.concatenate(triangles),total,bound


def origin(node):
    o=node.find("origin")
    return (np.fromstring(o.get("xyz","0 0 0"),sep=" ") if o is not None else np.zeros(3),
            Rotation.from_euler("xyz",np.fromstring(o.get("rpy","0 0 0"),sep=" ")) if o is not None else Rotation.identity())


class GripGeometry:
    def __init__(self,urdf=URDF):
        root=ET.parse(urdf).getroot()
        self.local=[];self.joint_origin=[];self.joint_axis=[];self.bounds=[];self.meta=[]
        for link_name,joint_name in zip(FINGER_NAMES,JOINT_NAMES):
            link=root.find(f"link[@name='{link_name}']")
            joint=root.find(f"joint[@name='{joint_name}']")
            require(link is not None and joint is not None,"Finger chain missing")
            require(joint.attrib["type"]=="prismatic" and joint.find("parent").get("link")=="ee_link",
                    "Unexpected finger topology")
            collision=link.find("collision")
            mesh=collision.find("geometry/mesh")
            path=Path(urdf).parent/mesh.get("filename")
            scale=np.fromstring(mesh.get("scale","1 1 1"),sep=" ")
            c,vertices,area,bounds=mesh_pad(path,scale)
            p,R=origin(collision)
            local=p+R.apply(c)
            verts=p+R.apply(vertices)
            jp,jr=origin(joint)
            axis=np.fromstring(joint.find("axis").get("xyz"),sep=" ")
            require(jr.magnitude()<1e-6 and abs(abs(axis[1])-1)<1e-6,"Unexpected finger frame")
            self.local.append(local);self.joint_origin.append(jp);self.joint_axis.append(axis)
            self.bounds.append(np.array([verts.min(axis=0),verts.max(axis=0)]))
            self.meta.append({"link":link_name,"mesh_sha256":digest(path),
                              "pad_local_m":local.tolist(),"mesh_bounds_local_m":self.bounds[-1].tolist(),
                              "inner_pad_area_m2":float(area),"distal_plane_bounds_mesh_m":bounds.tolist()})
        self.local=np.array(self.local);self.joint_origin=np.array(self.joint_origin);self.joint_axis=np.array(self.joint_axis)
        self.offset=np.mean(self.local+self.joint_origin,axis=0)
        require(np.allclose(self.offset,[.1465,0,0],atol=.0004),
                f"Unexpected nominal grip center {self.offset}")

    def nominal(self,fk,q):
        p,r=fk.fk(q)
        return p+r.apply(self.offset),r

    def actual(self,states):
        points=[]
        for st,pad in zip(states,self.local):
            R=Rotation.from_quat(st[3:7][[1,2,3,0]])
            points.append(st[:3]+R.apply(pad))
        return np.asarray(points),np.mean(points,axis=0)
