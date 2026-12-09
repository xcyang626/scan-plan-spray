import numpy as np, os, sys
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _su
sp=_su.spec_from_file_location("dep","scripts/40_mujoco_deposition.py"); dep=_su.module_from_spec(sp); sp.loader.exec_module(dep)
csv="out/colleague_base100_ik_deploy_20261202/colleague_base100_ik_T70_deploy_20261202/tiangong3_joint_trajectory_10.csv"
t,qpos,q,pz=dep.load_qpos(csv)
xml="out/mujoco_dep/_scene_deposition.xml"
m=mujoco.MjModel.from_xml_path(xml); data=mujoco.MjData(m)
site=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,"nozzle_site")
tile_ids=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f"dep_{j}_{i}") for j in range(48) for i in range(50)])
y0,y1,z0,z1=-0.65,0.05,0.84,1.52; ny,nz=50,48
Y=(y0+(np.arange(ny)+0.5)*(y1-y0)/ny)[None,:]*np.ones((nz,1))
Z=(z0+(np.arange(nz)+0.5)*(z1-z0)/nz)[:,None]*np.ones((1,ny))
dose=np.zeros_like(Y)
for k in range(len(t)):
    data.qpos[:]=qpos[k]; mujoco.mj_forward(m,data)
    if 7.7<=t[k]<=77.7:
        p=data.site_xpos[site]; R=data.site_xmat[site].reshape(3,3); a=-R[:,2]
        if a[0]>0.2:
            d=(1.0-p[0])/a[0]
            if d>0.05:
                c=p+a*d; dose+=np.exp(-((Y-c[1])**2+(Z-c[2])**2)/(2*dep.SIGMA**2))*0.02*(dep.D0/d)**2
vmax=np.percentile(dose,99.5); cols=dep.colormap()(np.clip(dose/vmax,0,1))
m.geom_rgba[tile_ids,:3]=cols[...,:3].reshape(-1,3); m.geom_rgba[tile_ids,3]=1.0
k=int(round(43.0/0.02)); data.qpos[:]=qpos[k]; mujoco.mj_forward(m,data)
r=mujoco.Renderer(m,480,640); cam=mujoco.MjvCamera(); cam.lookat[:]=[0.50,-0.30,1.10]; cam.distance=2.1; cam.azimuth=35; cam.elevation=-10
r.update_scene(data,camera=cam); img=r.render()
from PIL import Image
Image.fromarray(img).save("out/mujoco_dep/still_t43.png")
print("saved out/mujoco_dep/still_t43.png",img.shape)
