import time
import numpy as np
import matplotlib.pyplot as plt
import pybullet as p
import pybullet_data
import cv2
import random
import math
from collections import defaultdict
import tensorflow as tf
layers = tf.keras.layers
models = tf.keras.models
BatchNormalization=layers.BatchNormalization
Dropout=layers.Dropout
EarlyStopping=tf.keras.callbacks.EarlyStopping
ReduceLROnPlateau=tf.keras.callbacks.ReduceLROnPlateau
MeanSquaredError=tf.keras.losses.MeanSquaredError

# ======= Sensors =======
class MPU:
    def __init__(self, robot_id, dt):
        self.robot_id = robot_id; self.dt = dt
        self.prev_lin_vel = np.zeros(3); self.prev_ang_vel = np.zeros(3)

    def read(self):
        lin_vel, ang_vel = p.getBaseVelocity(self.robot_id)
        lin_acc = (np.array(lin_vel) - self.prev_lin_vel) / self.dt
        ang_acc = (np.array(ang_vel) - self.prev_ang_vel) / self.dt
        self.prev_lin_vel = np.array(lin_vel)
        self.prev_ang_vel = np.array(ang_vel)
        _, orn = p.getBasePositionAndOrientation(self.robot_id)
        euler = p.getEulerFromQuaternion(orn)
        return {
            'acceleration': lin_acc,
            'angular_velocity': np.array(ang_vel),
            'angular_acceleration': ang_acc,
            'orientation': np.array(euler)
        }

class LiDAR:
    def __init__(self, robot_id, height=0.15, max_range=10.0, num_rays=360):
        self.robot_id = robot_id; self.height = height
        self.max_range = max_range
        self.angles = np.linspace(0, 2*np.pi, num_rays, endpoint=False)

    def scan(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        origin = np.array(pos) + [0,0,self.height]
        from_pts = [origin.tolist() for _ in self.angles]
        to_pts = [(origin + np.array([math.cos(yaw+ang),
                                       math.sin(yaw+ang),0]) * self.max_range).tolist()
                  for ang in self.angles]
        results = p.rayTestBatch(from_pts, to_pts)
        ranges, points = [], []
        for res, ang in zip(results, self.angles):
            hit = res[2]; dist = hit * self.max_range
            ranges.append(dist)
            hx = origin[0] + dist*math.cos(yaw+ang)
            hy = origin[1] + dist*math.sin(yaw+ang)
            points.append([hx, hy])
        return np.array(ranges), np.array(points)

class DepthCamera:
    def __init__(self, robot_id, width=128, height=128, fov=80, offset=(0,0,0.15)):
        self.robot_id = robot_id; self.w, self.h = width, height
        self.fov = fov; self.offset = np.array(offset)

    def capture(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        cam_pos = np.array(pos) + self.offset
        forward = [math.cos(yaw), math.sin(yaw), 0]
        target = cam_pos + np.array(forward)*5.0
        view = p.computeViewMatrix(cam_pos.tolist(), target.tolist(), [0,0,1])
        proj = p.computeProjectionMatrixFOV(self.fov, self.w/self.h, 0.1, 20.0)
        _, _, rgb, depth, _ = p.getCameraImage(self.w, self.h,
                                               viewMatrix=view,
                                               projectionMatrix=proj)
        rgb = np.reshape(rgb,(self.h,self.w,4))[:,:,:3]
        depth = np.reshape(depth,(self.h,self.w))
        depth_img = ((depth-depth.min())/(depth.max()-depth.min()+1e-6)*255).astype(np.uint8)
        return rgb, depth_img

class Bresenham:
    def __init__(self, size=300, res=0.05):
        self.size, self.res = size, res
        self.grid = np.full((size,size),0.5)
        self.robot_path = []
        self.max_range = 10.0

    def world_to_grid(self, xy):
        idx = ((np.array(xy)/self.res)+self.size//2).astype(int)
        return np.clip(idx,0,self.size-1)

    def grid_to_world(self, idx):
        x,y = idx
        return np.array([(x-self.size//2)*self.res,
                         (y-self.size//2)*self.res])

    def update(self, pos, points, ranges):
        self.robot_path.append(pos[:2])
        gx,gy = self.world_to_grid(pos[:2])
        self.grid[gy,gx] = 0.0
        for pt,r in zip(points,ranges):
            if r < self.max_range*0.9:
                ex,ey = self.world_to_grid(pt)
                self.grid[ey,ex] = 1.0
                self._bresenham(gx,gy,ex,ey)

    def _bresenham(self,x0,y0,x1,y1):
        dx,dy = abs(x1-x0), abs(y1-y0)
        sx = 1 if x0<x1 else -1; sy = 1 if y0<y1 else -1
        err = dx-dy; x,y=x0,y0
        while True:
            self.grid[y,x] = min(self.grid[y,x],0.1)
            if x==x1 and y==y1: break
            e2 = 2*err
            if e2>-dy: err-=dy; x+=sx
            if e2< dx: err+=dx; y+=sy

    def visualize(self, robot_pos=None, path=None,
                  tree_nodes=None, tree_edges=None):
        img = np.zeros((self.size,self.size,3),dtype=np.uint8)
        img[self.grid<0.4] = [200,200,200]
        img[(self.grid>=0.4)&(self.grid<=0.6)] = [128,128,128]
        img[self.grid>0.6] = [50,50,50]
        # draw path
        if len(self.robot_path)>1:
            for i in range(1,len(self.robot_path)):
                s = self.world_to_grid(self.robot_path[i-1])
                e = self.world_to_grid(self.robot_path[i])
                cv2.line(img,tuple(s),tuple(e),(255,0,0),1)
        # tree edges/nodes
        if tree_edges:
            for a,b in tree_edges:
                sa=self.world_to_grid(a); sb=self.world_to_grid(b)
                cv2.line(img,tuple(sa),tuple(sb),(0,255,0),1)
        if tree_nodes:
            for n in tree_nodes:
                nn=self.world_to_grid(n)
                cv2.circle(img,tuple(nn),2,(0,200,0),-1)
        # planned path
        if path and len(path)>1:
            for i in range(1,len(path)):
                sa=self.world_to_grid(path[i-1]); sb=self.world_to_grid(path[i])
                cv2.line(img,tuple(sa),tuple(sb),(0,255,255),1)
        # robot pos
        if robot_pos is not None:
            rp=self.world_to_grid(robot_pos); cv2.circle(img,tuple(rp[:2]),5,(0,0,255),-1)
        # target
        if hasattr(self,'target_pos') and self.target_pos is not None:
            tp=self.world_to_grid(self.target_pos)
            cv2.circle(img,tuple(tp),8,(0,165,255),-1)
        img=np.flipud(img)
        img=cv2.resize(img,(600,600),interpolation=cv2.INTER_NEAREST)
        # axes, legend omitted for brevity
        return img

class RRTStarPlanner:
    def __init__(self, slam, robot_radius=0.3):
        self.slam=slam; self.radius=robot_radius
        self.step=0.5; self.max_iter=5000; self.rewire_radius=1.0
        self.nodes=[]; self.edges=[]

    def plan(self, start, goal):
        self.nodes=[np.array(start)]
        costs={tuple(start):0.0}
        parent={tuple(start):None}
        self.edges=[]
        goal_reached=False; goal_node=None

        for _ in range(self.max_iter):
            rnd = goal if random.random()<0.3 else self._sample_in_free_space()
            nearest = min(self.nodes, key=lambda n: np.linalg.norm(n-rnd))
            vec = rnd-nearest; dist=np.linalg.norm(vec)
            if dist<1e-6: continue
            new = nearest + vec/dist * min(self.step,dist)
            if self._in_free_space(new) and self._free_line(nearest,new):
                nearby=[n for n in self.nodes
                        if np.linalg.norm(n-new)<self.rewire_radius
                        and self._free_line(n,new)]
                best_cost, best_parent = float('inf'), None
                for n in nearby:
                    c = costs[tuple(n)] + np.linalg.norm(n-new)
                    if c<best_cost:
                        best_cost, best_parent = c, tuple(n)
                if best_parent is None:
                    best_parent = tuple(nearest)
                    best_cost = costs[tuple(nearest)] + np.linalg.norm(nearest-new)
                self.nodes.append(new); parent[tuple(new)] = best_parent
                costs[tuple(new)] = best_cost
                self.edges.append((np.array(best_parent), new))

                for n in nearby:
                    new_c = best_cost + np.linalg.norm(new-n)
                    if new_c < costs[tuple(n)]:
                        parent[tuple(n)] = tuple(new)
                        costs[tuple(n)] = new_c
                        self.edges = [e for e in self.edges if not np.array_equal(e[1],n)]
                        self.edges.append((new,n))
                if np.linalg.norm(new-goal)<self.radius and self._in_free_space(goal):
                    goal_reached=True; goal_node=new; break

        # backtrack
        if goal_reached:
            cur = tuple(goal_node)
        else:
            free = [n for n in self.nodes if self._in_free_space(n)]
            if not free: return []
            closest = min(free, key=lambda n: np.linalg.norm(n-goal))
            cur = tuple(closest)
        path=[]
        while cur is not None:
            path.append(np.array(cur))
            cur = parent[cur]
        return path[::-1]

    def _in_free_space(self,p):   
        gx,gy=self.slam.world_to_grid(p); return self.slam.grid[gy,gx]<0.4
    def _free_line(self,a,b):
        if not(self._in_free_space(a) and self._in_free_space(b)): return False
        steps = max(int(np.linalg.norm(b-a)/self.slam.res),1)
        for t in np.linspace(0,1,steps):
            pt=a*(1-t)+b*t; gx,gy=self.slam.world_to_grid(pt)
            if self.slam.grid[gy,gx]>=0.4: return False
        return True
    def _sample_in_free_space(self):
        cells = np.argwhere(self.slam.grid<0.4)
        if len(cells)==0:
            return np.random.uniform(-self.slam.size/2*self.slam.res,
                                     self.slam.size/2*self.slam.res,2)
        idx = random.choice(cells); return self.slam.grid_to_world(idx)

# ======= Robot Class =======
class Robot:
    def __init__(self, start=[0,0,0.1], dt=1/120):
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.2, height=0.2)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.2, length=0.2, rgbaColor=[0,0,1,1])
        self.id = p.createMultiBody(1, col, vis, start)
        p.changeDynamics(self.id, -1, lateralFriction=1, angularDamping=1)
        self.dt = dt
        self.imu   = MPU(self.id, dt)
        self.lidar = LiDAR(self.id)
        self.camera= DepthCamera(self.id)
        self.slam  = Bresenham()
        self.planner = RRTStarPlanner(self.slam)
        self.data_states=[]; self.data_actions=[]
        self.model=None; self.target=None
        self.flag=0
        self.last_viz = time.time(); self.viz_interval=0.1

    def set_target(self, xy):
        self.target = np.array(xy)
        self.slam.target_pos = self.target

    def step_explore(self):
        pos,orn = p.getBasePositionAndOrientation(self.id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        ranges, pts = self.lidar.scan()
        # manual control via keys
        key = cv2.waitKey(1) & 0xFF

        if np.min(ranges) < 0.4 or self.flag==1:
            print("manual:",np.min(ranges))
            self.flag=1

            v = 0.0; w = 0.0
            # arrows or WASD
            if key in (ord('w'), 82):  # up
                v = 2.5
            if key in (ord('s'), 84):  # down
                v = -2.5
            if key in (ord('a'), 81):  # left
                w = 2.5
            if key in (ord('d'), 83):  # right
                w = -2.5
            if key==27:
                self.flag=0
                
            # record state + action
            # normalize distances
            d_norm = ranges / self.lidar.max_range       # shape (360,)
            angles = self.lidar.angles/(2*np.pi)
            ray_features = np.vstack([d_norm, angles]).T.flatten()

            # append robot pos (or dx/dy if goal directed)
            x, y = pos[0], pos[1]
            world_extent = self.slam.size * self.slam.res
            x_norm = (x + world_extent / 2) / world_extent
            y_norm = (y + world_extent / 2) / world_extent
            yaw_sin = np.sin(yaw)
            yaw_cos = np.cos(yaw)

            state = np.concatenate([ray_features, [x_norm, y_norm, yaw_sin, yaw_cos]])  # shape (723,)
            self.data_states.append(state)
            self.data_actions.append([v/2.0, w/2.0])

        if self.flag==0:
            v = 0.0  # default forward speed
            w = 0.0  # default angular speed
            # Gentle random exploration
            w += random.uniform(-2.5, 2.5)
            v += random.uniform(0, 2.5)

        # apply controls
        vel = [v*math.cos(yaw), v*math.sin(yaw), 0]
        p.resetBaseVelocity(self.id, vel, [0,0,w])
        p.stepSimulation()
        self.slam.update(np.array(pos), pts, ranges)

        # viz
        if time.time()-self.last_viz > self.viz_interval:
            cv2.imshow('Occupancy Grid', self.slam.visualize(robot_pos=pos))
            self.camera.capture(); cv2.waitKey(1)
            self.last_viz = time.time()
        return pos

    def train_model(self):
        X = np.array(self.data_states, dtype=np.float32)
        y = np.array(self.data_actions, dtype=np.float32)
        inp_dim = X.shape[1]
        self.model = models.Sequential([
            layers.Input(shape=(inp_dim,)),
            BatchNormalization(),
            layers.Dense(256, activation='swish'),
            Dropout(0.1),
            BatchNormalization(),
            layers.Dense(128, activation='swish'),
            BatchNormalization(),
            layers.Dense(64, activation='swish'),
            Dropout(0.1),
            layers.Dense(2, activation='linear')
        ])
        # self.model=tf.keras.mod els.load_model('ObstacleDNN.h5')
        METRICS = [
            tf.keras.metrics.RootMeanSquaredError(name='rmse'),
            tf.keras.metrics.MeanAbsoluteError(name='mae')
        ]
        self.model.compile(loss = MeanSquaredError(), optimizer =tf.optimizers.Adam(0.0005), metrics =METRICS  )
        early_stopping = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
        lr_scheduler = ReduceLROnPlateau(monitor='val_rmse', factor=0.6, patience=3)
        # m.compile(optimizer='adam', loss='mse')
        self.model.fit(X, y, epochs=300, batch_size=20,callbacks=[early_stopping, lr_scheduler])
        # self.model = m
        print("score ",self.model.evaluate(X, y, batch_size=1))
        self.model.save('ObstacleDNN.h5')

    def plan_and_execute(self):
        start = np.array(p.getBasePositionAndOrientation(self.id)[0][:2])
        path = self.planner.plan(start, self.target)
        if len(path)<2:
            print("No path!"); return
        # follow waypoints
        cv2.imshow('Occupancy Grid', self.slam.visualize(
            robot_pos=start, path=path,
            tree_nodes=self.planner.nodes,
            tree_edges=self.planner.edges))
        cv2.waitKey(1)
        i=1
        c=0
        self.flag=0
        while i < len(path):
            pos,orn = p.getBasePositionAndOrientation(self.id)
            pos = np.array(pos); wp = path[i]
            diff = wp - pos[:2]; dist = np.linalg.norm(diff)
            if dist < 0.15:
                i += 1; continue

            # check obstacle
            ranges, pts = self.lidar.scan()
            d_norm = ranges / self.lidar.max_range
            angles = self.lidar.angles/(2*np.pi)
            ray_features = np.vstack([d_norm, angles]).T.flatten()

            world_extent = self.slam.size * self.slam.res
            x, y = pos[0], pos[1]
            yaw = p.getEulerFromQuaternion(orn)[2]
            x_norm = (x + world_extent / 2) / world_extent
            y_norm = (y + world_extent / 2) / world_extent
            yaw_sin = np.sin(yaw)
            yaw_cos = np.cos(yaw)
            
            self.model=tf.keras.models.load_model('ObstacleDNN.h5')
            self.model.compile(optimizer=tf.optimizers.Adam(learning_rate=0.0007),loss=MeanSquaredError(),metrics=[tf.keras.metrics.RootMeanSquaredError(),tf.keras.metrics.MeanAbsoluteError()]) #recompile model
            if np.min(ranges) < 0.4 and self.model or self.flag==1 and np.min(ranges) < 0.6:
                print("DNN in use",np.min(ranges))
                self.flag=1
                # use DNN
                inp = np.concatenate([ray_features,[x_norm, y_norm, yaw_sin, yaw_cos]]).reshape(1,-1)
                v,w = self.model.predict(inp, verbose=0)[0]
                v=min(v*2.5,2.5)
                w=min(w*2.5,2.5)
                print("v:",v,"w:",w)
                if np.min(ranges)>0.59:
                    print("Replanning:")
                    start = np.array(p.getBasePositionAndOrientation(self.id)[0][:2])
                    path = self.planner.plan(start, self.target)

            else:
                # follow planned direction
                self.flag=0
                target_yaw = math.atan2(diff[1], diff[0])
                yaw_error = (target_yaw - yaw + math.pi)%(2*math.pi)-math.pi
                v = min(dist*2.5, 2.5)
                w = yaw_error * 1

            # apply
            yaw = p.getEulerFromQuaternion(orn)[2]
            vel = [v*math.cos(yaw), v*math.sin(yaw), 0]
            p.resetBaseVelocity(self.id, vel, [0,0,w])
            p.stepSimulation()
            self.slam.update(pos, pts, ranges)

            # viz
            cv2.imshow('Occupancy Grid', self.slam.visualize(
                robot_pos=pos, path=path,
                tree_nodes=self.planner.nodes,
                tree_edges=self.planner.edges))
            self.camera.capture()
            cv2.waitKey(1)

        p.resetBaseVelocity(self.id, [0,0,0], [0,0,0])
        cv2.destroyAllWindows()
        print("Reached target!")

# ======= Environment & Main =======
def create_environment():
    p.loadURDF('plane.urdf')
    configs = [
        ([1.5, 0.0, 0.5],'cylinder',[0.3,1.0]),
        ([-1.0,1.0,0.5],'cylinder',[0.2,1.0]),
        ([0.5,2.0,0.5],'cylinder',[0.3,2.0]),
        ([-2.0,2.0,0.5],'cylinder',[0.3,1.0]),
        ([1.0,3.0,0.5],'cylinder',[0.5,1.0]),
        ([-3.0,1.0,0.5],'cylinder',[0.3,1.0]),
        ([-2.5,2.5,0.5],'cylinder',[0.3,1.0]),
        ([-3.5,3.0,0.5],'cylinder',[0.4,1.0]),
        ([1.5,-1.0,0.5],'cylinder',[0.3,2.0]),
        ([-1.5,-0.5,0.5],'cylinder',[0.5,1.0]),
        ([-3.5,-0.5,0.5],'cylinder',[0.3,2.0]),
        ([-3.5,-2.5,0.5],'cylinder',[0.4,2.0]),
        ([3.5,-2.5,0.5],'cylinder',[0.4,2.0]),
    ]
    for pos,shape,pr in configs:
        col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=pr[0], height=pr[1])
        p.createMultiBody(0, col, col, pos)
    # walls
    arena, thickness, height = 5.0, 0.1, 1.0
    coln = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[arena,thickness,height])
    for off in [(0,arena+thickness, height),
                (0,-arena-thickness, height)]:
        p.createMultiBody(0, coln, coln, off)
    cole = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[thickness,arena,height])
    for off in [(arena+thickness,0,height),
                (-arena-thickness,0,height)]:
        p.createMultiBody(0, cole, cole, off)

def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0,0,-9.8)
    p.setTimeStep(1/240)
    create_environment()

    robot = Robot()
    robot.set_target([-4,2.0])

    cv2.namedWindow('Occupancy Grid', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Occupancy Grid', 400, 400)

    print("===== Exploration (manual) =====")
    print("Use W/S or ↑/↓ for forward/back, A/D or ←/→ to turn.")
    # for i in range(6000):
    while True:
        key=cv2.waitKey(1)
        pos = robot.step_explore()
        # if i%100==0:
        #     print(f"  step {i}/6000")
        if key==ord('q'):
            break
    print("Exploration done. Training DNN…")
    # robot.train_model()

    print("===== Planning & Execution =====")
    robot.plan_and_execute()

    # final map
    occ = robot.slam.grid
    path = np.array(robot.slam.robot_path)
    plt.figure(figsize=(8,8))
    plt.imshow(occ, origin='lower', cmap='gray', extent=[
        -robot.slam.size/2*robot.slam.res,
         robot.slam.size/2*robot.slam.res,
        -robot.slam.size/2*robot.slam.res,
         robot.slam.size/2*robot.slam.res
    ])
    plt.plot(path[:,0], path[:,1], 'b-', label='Exploration Path')
    plt.plot(0,0,'go', label='Start')
    plt.plot(robot.target[0],robot.target[1],'ro', label='Target')
    plt.legend(); plt.grid(True); plt.show()

if __name__=='__main__':
    main()

