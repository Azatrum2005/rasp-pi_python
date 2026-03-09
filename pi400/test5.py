import time
import numpy as np
import matplotlib.pyplot as plt
import pybullet as p
import pybullet_data
import cv2
import random
import math
from collections import defaultdict

# ======= Sensor Implementations =======
class MPU6050:
    def __init__(self, robot_id, dt):
        self.robot_id = robot_id
        self.dt = dt
        self.prev_lin_vel = np.zeros(3)
        self.prev_ang_vel = np.zeros(3)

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
        self.robot_id = robot_id
        self.height = height
        self.max_range = max_range
        self.angles = np.linspace(0, 2*np.pi, num_rays, endpoint=False)

    def scan(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        origin = np.array(pos) + np.array([0, 0, self.height])
        from_pts = [origin.tolist() for _ in self.angles]
        to_pts = [(origin + np.array([math.cos(yaw+ang), math.sin(yaw+ang), 0]) * self.max_range).tolist()
                  for ang in self.angles]
        results = p.rayTestBatch(from_pts, to_pts)
        ranges = []
        points = []
        for res, ang in zip(results, self.angles):
            hit_frac = res[2]
            dist = hit_frac * self.max_range
            ranges.append(dist)
            # Calculate 2D hit point
            hx = origin[0] + dist * math.cos(yaw + ang)
            hy = origin[1] + dist * math.sin(yaw + ang)
            points.append([hx, hy])
        return np.array(ranges), np.array(points)

class DepthCamera:
    def __init__(self, robot_id, width=128, height=128, fov=60, offset=(0.1,0,0.15)):
        self.robot_id = robot_id
        self.w, self.h = width, height
        self.fov = fov
        self.offset = np.array(offset)

    def capture(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        cam_pos = np.array(pos) + self.offset
        forward = np.array([math.cos(yaw), math.sin(yaw), 0])
        target = cam_pos + forward * 5.0
        view = p.computeViewMatrix(cam_pos.tolist(), target.tolist(), [0,0,1])
        proj = p.computeProjectionMatrixFOV(self.fov, self.w/self.h, 0.1, 20.0)
        _, _, rgb, depth, _ = p.getCameraImage(self.w, self.h, viewMatrix=view, projectionMatrix=proj)
        rgb = np.reshape(rgb, (self.h, self.w, 4))[:,:,:3]
        depth = np.reshape(depth, (self.h, self.w))
        depth_img= ((depth - depth.min())/(depth.max()-depth.min()+1e-6)*255).astype(np.uint8)
        return rgb, depth_img

# ======= SLAM (Occupancy Grid) =======
class SLAM:
    def __init__(self, size=300, res=0.05):
        self.size, self.res = size, res
        self.grid = np.full((size, size), 0.5)  # 0.5 = unknown
        self.robot_path = []
        self.max_range = 10.0

    def world_to_grid(self, xy):
        idx = ((np.array(xy)/self.res) + self.size//2).astype(int)
        return np.clip(idx, 0, self.size-1)

    def grid_to_world(self, idx):
        x, y = idx
        wx = (x - self.size//2) * self.res
        wy = (y - self.size//2) * self.res
        return np.array([wx, wy])

    def update(self, pos, points, ranges):
        self.robot_path.append(pos[:2])
        gx, gy = self.world_to_grid(pos[:2])
        self.grid[gy, gx] = 0.0  # Free space at robot position
        
        for pt, r in zip(points, ranges):
            if r < self.max_range * 0.9:
                ex, ey = self.world_to_grid(pt)
                self.grid[ey, ex] = 1.0  # Occupied space
                self._bresenham(gx, gy, ex, ey)

    def _bresenham(self, x0, y0, x1, y1):
        dx, dy = abs(x1-x0), abs(y1-y0)
        sx, sy = (1 if x0<x1 else -1), (1 if y0<y1 else -1)
        err = dx - dy
        x, y = x0, y0
        while True:
            self.grid[y, x] = min(self.grid[y, x], 0.1)  # Free space along line
            if x == x1 and y == y1: break
            e2 = 2*err
            if e2 > -dy: err -= dy; x += sx
            if e2 < dx: err += dx; y += sy
            
    def visualize(self, robot_pos=None, path=None, tree_nodes=None, tree_edges=None):
        """Create a visualization of the occupancy grid with overlays"""
        # Create an RGB image of the grid
        img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        
        # Color mapping:
        # Free space: light gray (200, 200, 200)
        # Unknown: medium gray (128, 128, 128)
        # Occupied: dark gray (50, 50, 50)
        # Robot path: blue
        # Current robot position: red
        # RRT* tree: green
        # Planned path: yellow
        
        # Create base grid
        img[self.grid < 0.4] = [200, 200, 200]  # Free space
        img[(self.grid >= 0.4) & (self.grid <= 0.6)] = [128, 128, 128]  # Unknown
        img[self.grid > 0.6] = [50, 50, 50]  # Occupied
        
        # Draw robot path
        if len(self.robot_path) > 1:
            for i in range(1, len(self.robot_path)):
                start_idx = self.world_to_grid(self.robot_path[i-1])
                end_idx = self.world_to_grid(self.robot_path[i])
                cv2.line(img, (start_idx[0], start_idx[1]), (end_idx[0], end_idx[1]), 
                         (255, 0, 0), 1)  # Blue path
        
        # Draw RRT* tree
        if tree_edges is not None:
            for edge in tree_edges:
                start_idx = self.world_to_grid(edge[0])
                end_idx = self.world_to_grid(edge[1])
                cv2.line(img, (start_idx[0], start_idx[1]), (end_idx[0], end_idx[1]), 
                         (0, 255, 0), 1)  # Green edges
                
        if tree_nodes is not None:
            for node in tree_nodes:
                idx = self.world_to_grid(node)
                cv2.circle(img, (idx[0], idx[1]), 2, (0, 200, 0), -1)  # Green nodes
        
        # Draw planned path
        if path is not None and len(path) > 1:
            for i in range(1, len(path)):
                start_idx = self.world_to_grid(path[i-1])
                end_idx = self.world_to_grid(path[i])
                cv2.line(img, (start_idx[0], start_idx[1]), (end_idx[0], end_idx[1]), 
                         (0, 255, 255), 1)  # Yellow path
        
        # Draw current robot position
        if robot_pos is not None:
            idx = self.world_to_grid(robot_pos)
            cv2.circle(img, (idx[0], idx[1]), 5, (0, 0, 255), -1)  # Red dot
            
        # Draw target position if set
        if hasattr(self, 'target_pos') and self.target_pos is not None:
            idx = self.world_to_grid(self.target_pos)
            cv2.circle(img, (idx[0], idx[1]), 8, (0, 165, 255), -1)  # Orange dot
        
        # Flip the image vertically to match Cartesian coordinates
        img = np.flipud(img)
        img = np.ascontiguousarray(img)  # Make sure array is contiguous
        
        # Resize the image
        img = cv2.resize(img, (600, 600), interpolation=cv2.INTER_NEAREST)
        
        # Add coordinate axes
        center_x, center_y = 300, 300  # Center of 600x600 image
        cv2.line(img, (center_x, 0), (center_x, 600), (255, 255, 255), 1)
        cv2.line(img, (0, center_y), (600, center_y), (255, 255, 255), 1)
        
        # Add text labels
        cv2.putText(img, "X", (590, center_y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, "Y", (center_x+10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add scale indicator (1 meter)
        meter_pixels = int(1.0 / self.res)
        cv2.line(img, (10, 10), (10 + meter_pixels, 10), (255, 255, 255), 2)
        cv2.putText(img, "1m", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add legend
        cv2.putText(img, "Robot", (10, 580), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(img, "Path", (10, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(img, "Tree", (500, 580), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return img

# ======= Improved RRT* Planner =======
class RRTStarPlanner:
    def __init__(self, slam, robot_radius=0.3):
        self.slam = slam
        self.radius = robot_radius
        self.step = 0.5
        self.max_iter = 5000
        self.rewire_radius = 1.0  # Radius for rewiring in RRT*
        self.nodes = []
        self.edges = []

    def plan(self, start, goal):
        # Initialize tree
        self.nodes = [np.array(start)]
        costs = {tuple(start): 0.0}
        parent = {tuple(start): None}
        self.edges = []
        
        goal_reached = False
        goal_node = None
        
        for _ in range(self.max_iter):
            # Sample with goal biasing
            if random.random() < 0.3:  # Increased goal biasing
                rnd = goal
            else:
                # Constrain sampling to explored free areas (light gray regions)
                rnd = self._sample_in_free_space()
            
            # Find nearest node
            nearest = min(self.nodes, key=lambda n: np.linalg.norm(n - rnd))
            dir_vec = rnd - nearest
            dist = np.linalg.norm(dir_vec)
            if dist < 1e-6:  # Avoid division by
                continue
                
            new = nearest + dir_vec/dist * min(self.step, dist)
            
            # Only add if node is in free space (light gray region)
            if self._in_free_space(new) and self._free_line(nearest, new):
                # Find nearby nodes for potential rewiring
                nearby_nodes = [n for n in self.nodes 
                               if np.linalg.norm(n - new) < self.rewire_radius
                               and self._free_line(n, new)]
                
                # Find best parent (lowest cost)
                min_cost = float('inf')
                best_parent = None
                
                for n in nearby_nodes:
                    n_key = tuple(n)
                    cost = costs[n_key] + np.linalg.norm(n - new)
                    if cost < min_cost:
                        min_cost = cost
                        best_parent = n_key
                
                if best_parent is None:
                    # If no nearby nodes, use the nearest node
                    best_parent = tuple(nearest)
                    min_cost = costs[best_parent] + np.linalg.norm(nearest - new)
                
                # Add new node to tree
                new_key = tuple(new)
                self.nodes.append(new)
                parent[new_key] = best_parent
                costs[new_key] = min_cost
                
                # Record edge for visualization
                self.edges.append((np.array(best_parent), new))
                
                # Rewire the tree
                for n in nearby_nodes:
                    n_key = tuple(n)
                    new_cost = min_cost + np.linalg.norm(new - n)
                    if new_cost < costs[n_key]:
                        parent[n_key] = new_key
                        costs[n_key] = new_cost
                        # Update edge for visualization
                        self.edges = [e for e in self.edges if not np.array_equal(e[1], n)]
                        self.edges.append((new, n))
                
                # Check if goal is reached
                if np.linalg.norm(new - goal) < self.radius and self._in_free_space(goal):
                    goal_reached = True
                    goal_node = new
                    break

        # Build path
        path = []
        if goal_reached:
            cur = tuple(goal_node)
        else:
            # Use the closest node to goal that's in free space
            free_nodes = [n for n in self.nodes if self._in_free_space(n)]
            if not free_nodes:
                return []  # No valid path
            closest = min(free_nodes, key=lambda n: np.linalg.norm(n - goal))
            cur = tuple(closest)
        
        # Backtrack to build path
        while cur is not None:
            path.append(np.array(cur))
            cur = parent.get(cur)
        
        path = path[::-1]
        
        # Smooth the path using RRT* nodes
        if len(path) > 2:
            path = self._smooth_path(path)
            
        return path

    def _in_free_space(self, point):
        """Check if a point is in free space (light gray region)"""
        gx, gy = self.slam.world_to_grid(point)
        return self.slam.grid[gy, gx] < 0.4  # Only light gray regions

    def _free_line(self, a, b):
        """Check if straight line between two points is collision-free"""
        # First check endpoints
        if not (self._in_free_space(a) and self._in_free_space(b)):
            return False
            
        # Then check the line
        steps = max(int(np.linalg.norm(b - a) / self.slam.res), 1)
        for t in np.linspace(0, 1, steps):
            pt = a * (1 - t) + b * t
            gx, gy = self.slam.world_to_grid(pt)
            if self.slam.grid[gy, gx] >= 0.4:  # Avoid gray regions (unknown/occupied)
                return False
        return True

    def _smooth_path(self, path):
        """Shortcutting algorithm to smooth the path using RRT* nodes"""
        if len(path) < 3:
            return path
            
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                # Only connect if direct path is collision-free
                if self._free_line(smoothed[-1], path[j]):
                    smoothed.append(path[j])
                    i = j
                    break
                j -= 1
            else:
                # If no direct connection, move to next point
                i += 1
                if i < len(path):
                    smoothed.append(path[i])
        return smoothed

    def _sample_in_free_space(self):
        """Sample points only in known free space (light gray regions)"""
        # Get all free space grid cells (light gray regions)
        free_cells = np.argwhere(self.slam.grid < 0.4)
        if len(free_cells) == 0:
            # Fallback to random sampling
            return np.random.uniform(
                -self.slam.size/2*self.slam.res,
                self.slam.size/2*self.slam.res, 2)
        
        # Randomly select a free cell
        idx = random.choice(free_cells)
        return self.slam.grid_to_world(idx)

# ======= Robot Class =======
class Robot:
    def __init__(self, start=[0,0,0.1], dt=1/120):
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.2, height=0.2)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.2, length=0.2, rgbaColor=[0,0,1,1])
        self.id = p.createMultiBody(1, col, vis, start)
        p.changeDynamics(self.id, -1, lateralFriction=1, angularDamping=1)
        self.dt = dt
        self.imu = MPU6050(self.id, dt)
        self.lidar = LiDAR(self.id)
        self.camera = DepthCamera(self.id)
        self.slam = SLAM()
        self.planner = RRTStarPlanner(self.slam)
        self.path = []
        self.target = None
        self.last_viz_time = time.time()
        self.viz_interval = 0.1  # Update visualization every 0.1 seconds
        self.last_cam_time = time.time()

    def set_target(self, xy):
        self.target = np.array(xy)
        self.slam.target_pos = self.target  # For visualization

    def step_explore(self):
        # clamp orientation roll/pitch
        pos, orn = p.getBasePositionAndOrientation(self.id)
        yaw = p.getEulerFromQuaternion(orn)[2]
        upright = p.getQuaternionFromEuler([0,0,yaw])
        p.resetBasePositionAndOrientation(self.id, pos, upright)
        # zero residual velocities
        p.resetBaseVelocity(self.id, [0,0,0], [0,0,0])

        # Improved obstacle avoidance during exploration
        ranges, pts = self.lidar.scan()
        
        # Check obstacles in all directions
        front = np.min(ranges[:int(len(ranges)*0.15)])
        left = np.min(ranges[45:135])
        right = np.min(ranges[225:315])
        
        # Determine safest direction
        v = 1.0  # default forward speed
        w = 1.0  # default angular speed
        
        if front < 0.6:  # Obstacle close ahead
            if left > right and left > front:  # More space on left
                w = 2 # Turn left
            elif right > left and right > front:  # More space on right
                w = -2 # Turn right
            else:  # Random turn if both sides blocked
                w = random.choice([-2.0, 2.0])
            v = 0.5  # Slow down when obstacle is close
            
        elif left < 0.4:  # Obstacle too close on left
            w = -2.5  # Turn right
            
        elif right < 0.4:  # Obstacle too close on right
            w = 2.5  # Turn left
            
        else:
            # Gentle random exploration
            w += random.uniform(-2.0, 1.0)
            v += random.uniform(0, 1.5)
            
        # apply velocity
        vel = [v*math.cos(yaw), v*math.sin(yaw), 0]
        p.resetBaseVelocity(self.id, vel, [0,0,w])
        p.stepSimulation()
        
        # sensor update
        self.slam.update(np.array(pos), pts, ranges)
        
        # Update visualization periodically
        current_time = time.time()
        if current_time - self.last_viz_time > self.viz_interval:
            grid_img = self.slam.visualize(robot_pos=pos)
            cv2.imshow('Occupancy Grid', grid_img)
            
            # Capture and display camera image
            self.camera.capture()
            
            cv2.waitKey(1)
            self.last_viz_time = current_time
            
        return pos

    def plan_and_execute(self):
        start = np.array(p.getBasePositionAndOrientation(self.id)[0][:2])
        print("Planning path with RRT*...")
        self.path = self.planner.plan(start, self.target)
        
        if len(self.path) < 2:
            print("No valid path found to target!")
            return
            
        print(f"Found path with {len(self.path)} waypoints")
        
        # Show final plan visualization
        grid_img = self.slam.visualize(
            robot_pos=start, 
            path=self.path,
            tree_nodes=self.planner.nodes,
            tree_edges=self.planner.edges
        )
        cv2.imshow('Occupancy Grid', grid_img)
        cv2.waitKey(1)
        
        # Execute the path
        current_waypoint = 1  # Start with first waypoint after current position
        consecutive_obstacles = 0
        mb = 0 
        while current_waypoint < len(self.path):
            wp = self.path[current_waypoint]
            print(f"Moving to waypoint: {wp}")
            
            pos, orn = p.getBasePositionAndOrientation(self.id)
            pos = np.array(pos)
            diff = wp - pos[:2]
            dist = np.linalg.norm(diff)

            if dist < 0.15:  # Waypoint reached
                current_waypoint += 1
                consecutive_obstacles = 0
                continue
                    
            # Calculate desired orientation
            target_yaw = math.atan2(diff[1], diff[0])
            current_yaw = p.getEulerFromQuaternion(orn)[2]
            yaw_error = (target_yaw - current_yaw + math.pi) % (2*math.pi) - math.pi

            # Control gains
            v_gain = 1.0
            w_gain = 2.0

            # Calculate velocities
            v = min(dist * v_gain , 2.0)
            w = yaw_error * (w_gain + v)
            if mb == 1:
                v *= -2

            # Update SLAM with LiDAR
            ranges, pts = self.lidar.scan()
            self.slam.update(np.array(pos), pts, ranges)
            
            # Check for obstacles using LiDAR
            front = np.min(ranges[:int(len(ranges)*0.2)])  # Wider front cone
            if front > 0.6:
                mb = 0

            if front < 0.5:  # Obstacle detected
                consecutive_obstacles += 1
                print(f"LiDAR obstacle detected at {front:.2f}m")
                
                if consecutive_obstacles > 20:
                    mb = 1
                    print("Stuck! Replanning path...")
                    # Replan from current position
                    self.path = self.planner.plan(pos[:2], self.target)
                    if len(self.path) < 2:
                        print("Replanning failed!")
                        return
                    current_waypoint = 1
                    consecutive_obstacles = 0
                    continue
                
                # Obstacle avoidance: steer away from obstacle
                left = np.min(ranges[45:135])
                right = np.min(ranges[225:315])
                
                if left > right:  # More space on left
                    w = 1.5/front  # Turn left
                else:
                    w = -1.5/front  # Turn right
                v *= 1.0  # Slow down
                    
                # Apply avoidance control
                vel = [v * math.cos(current_yaw), v * math.sin(current_yaw), 0]
                p.resetBaseVelocity(self.id, vel, [0,0,w])
                p.stepSimulation()
                
                # Update visualization
                grid_img = self.slam.visualize(
                    robot_pos=pos, 
                    path=self.path,
                    tree_nodes=self.planner.nodes,
                    tree_edges=self.planner.edges
                )
                cv2.imshow('Occupancy Grid', grid_img)
                cv2.waitKey(1)
                continue  # Skip normal control this iteration
            else:
                consecutive_obstacles = 0
            
            # Apply normal control
            vel = [v * math.cos(current_yaw), v * math.sin(current_yaw), 0]
            p.resetBaseVelocity(self.id, vel, [0,0,w])
            p.stepSimulation()
            
            # Update visualization periodically
            current_time = time.time()
            if current_time - self.last_viz_time > self.viz_interval:
                grid_img = self.slam.visualize(
                    robot_pos=pos, 
                    path=self.path,
                    tree_nodes=self.planner.nodes,
                    tree_edges=self.planner.edges
                )
                # Capture and display camera image
                self.camera.capture()
                
                cv2.imshow('Occupancy Grid', grid_img)
                cv2.waitKey(1)
                self.last_viz_time = current_time
                    
        p.resetBaseVelocity(self.id, [0,0,0])
        cv2.destroyAllWindows()
        print("Reached target!")

# ======= Environment Setup =======
def create_environment():
    p.loadURDF('plane.urdf')
    # Spaced obstacles with smaller sizes
    configs = [
        # Create a winding path with obstacles
        ([1.5, 0.0, 0.5], 'cylinder', [0.3, 1.0]),
        ([-1.0, 1.0, 0.5], 'cylinder', [0.3, 1.0]),
        ([0.5, 2.0, 0.5], 'cylinder', [0.3, 1.0]),
        ([-2.0, 2.0, 0.5], 'cylinder', [0.3, 1.0]),
        ([1.0, 3.0, 0.5], 'cylinder', [0.3, 1.0]),
        ([-3.0, 1.0, 0.5], 'cylinder', [0.3, 1.0]),
        
        # Near the target
        ([-2.5, 2.5, 0.5], 'cylinder', [0.3, 1.0]),
        ([-3.5, 3.0, 0.5], 'cylinder', [0.3, 1.0]),
        
        # Near the start
        ([1.5, -1.0, 0.5], 'cylinder', [0.3, 1.0]),
        ([-1.5, -0.5, 0.5], 'cylinder', [0.3, 1.0]),
    ]
    
    for pos, shape, params in configs:
        if shape=='box': 
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=params)
        else: 
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=params[0], height=params[1])
        p.createMultiBody(0, col, col, pos)
    
    # Walls enclosing arena
    arena = 5.0; thickness = 0.1; height = 1.0
    # North wall
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[arena, thickness, height])
    p.createMultiBody(0, col, col, [0, arena+thickness, height])
    # South
    p.createMultiBody(0, col, col, [0, -arena-thickness, height])
    # East
    col2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[thickness, arena, height])
    p.createMultiBody(0, col2, col2, [arena+thickness, 0, height])
    # West
    p.createMultiBody(0, col2, col2, [-arena-thickness,0,height])

# ======= Main =======
def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0,0,-9.8)
    p.setTimeStep(1/240)
    
    create_environment()
    robot = Robot()
    robot.set_target([-4,2.0])
    
    # Create visualization windows
    cv2.namedWindow('Occupancy Grid', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Occupancy Grid', 400, 400)
    # cv2.namedWindow('Camera View', cv2.WINDOW_NORMAL)
    # cv2.resizeWindow('Camera View', 200, 200)
    
    # Exploration phase
    print("Starting exploration phase...")
    for i in range(2000):
        pos = robot.step_explore()
        if i % 100 == 0:
            print(f"Exploration step: {i}/2000")
        if cv2.waitKey(1) == 27:
            break
            
    print("Exploration complete. Starting path planning...")
    
    # Planning and execution phase
    robot.plan_and_execute()
    
    # Final visualization
    occ = robot.slam.grid
    path = robot.slam.robot_path
    plt.figure(figsize=(10,10))
    plt.imshow(occ, origin='lower', cmap='gray', extent=[
        -robot.slam.size/2*robot.slam.res,
        robot.slam.size/2*robot.slam.res,
        -robot.slam.size/2*robot.slam.res,
        robot.slam.size/2*robot.slam.res
    ])
    
    # Convert path to world coordinates
    pts = np.array(path)
    plt.plot(pts[:,0], pts[:,1], 'b-', linewidth=1.5, alpha=0.7, label='Exploration Path')
    
    # Plot obstacles for reference
    obstacles = [
        [1.5, 0.0], [-1.0, 1.0], [0.5, 2.0], [-2.0, 2.0],
        [1.0, 3.0], [-3.0, 1.0], [-2.5, 2.5], [-3.5, 3.0],
        [1.5, -1.0], [-1.5, -0.5]
    ]
    for obs in obstacles:
        plt.plot(obs[0], obs[1], 'rx', markersize=8)
    
    plt.plot(0, 0, 'go', markersize=10, label='Start')
    plt.plot(robot.target[0], robot.target[1], 'ro', markersize=10, label='Target')
    
    plt.title('Occupancy Grid Map with Robot Path')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    main()