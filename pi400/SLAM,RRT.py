import threading
import time
import numpy as np
import matplotlib.pyplot as plt

# Sensor interfaces (placeholders)
class IMUReader:
    def __init__(self, address=0x68, bus=1):
        # initialize MPU6050 over I2C
        from smbus import SMBus
        self.bus = SMBus(bus)
        self.addr = address
        # wake up MPU
        self.bus.write_byte_data(self.addr, 0x6B, 0)

    def read(self):
        # read accelerometer and gyroscope
        def read_word(reg):
            high = self.bus.read_byte_data(self.addr, reg)
            low  = self.bus.read_byte_data(self.addr, reg+1)
            val = (high << 8) + low
            return val if val < 0x8000 else val - 65536
        ax = read_word(0x3B) / 16384.0
        ay = read_word(0x3D) / 16384.0
        az = read_word(0x3F) / 16384.0
        gx = read_word(0x43) / 131.0
        gy = read_word(0x45) / 131.0
        gz = read_word(0x47) / 131.0
        return np.array([ax, ay, az]), np.array([gx, gy, gz])

class LidarReader:
    def __init__(self, port='/dev/ttyUSB0'):
        from rplidar import RPLidar
        self.lidar = RPLidar(port)

    def read(self):
        # returns array of (angle, distance)
        scan = []
        for meas in self.lidar.iter_measures(max_buf_meas=500):
            _, angle, dist = meas
            scan.append((angle, dist))
        return np.array(scan)

class DepthCameraReader:
    def __init__(self):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.pipeline.start(cfg)

    def read(self):
        frames = self.pipeline.wait_for_frames()
        depth = frames.get_depth_frame().get_data()
        return np.asanyarray(depth)

# SLAM implementation (grid-based + EKF localization)
class EKFSLAM:
    def __init__(self, map_size=(500, 500), resolution=0.05):
        self.map_size = map_size
        self.res = resolution
        self.occupancy = np.zeros(map_size, dtype=np.int8)
        # State: x, y, theta
        self.mu = np.zeros(3)
        self.Sigma = np.eye(3) * 1e-3

    def predict(self, imu_acc, imu_gyro, dt):
        # simple 2D motion model
        v = imu_acc[0] * dt  # forward approx
        omega = imu_gyro[2]
        theta = self.mu[2]
        # Jacobians omitted for brevity
        self.mu += np.array([v * np.cos(theta), v * np.sin(theta), omega * dt])
        # increase covariance
        self.Sigma += np.eye(3) * 1e-2

    def update_lidar(self, scan):
        # naive occupancy grid update
        for angle, dist in scan:
            theta = np.deg2rad(angle) + self.mu[2]
            x_end = self.mu[0] + dist * np.cos(theta) * 0.001  # mm to m
            y_end = self.mu[1] + dist * np.sin(theta) * 0.001
            ix = int(x_end / self.res) + self.map_size[0]//2
            iy = int(y_end / self.res) + self.map_size[1]//2
            if 0 <= ix < self.map_size[0] and 0 <= iy < self.map_size[1]:
                self.occupancy[ix, iy] = 100

    def update_depth(self, depth):
        # fuse depth frame into grid (e.g., average over central row)
        h, w = depth.shape
        center_row = depth[h//2]
        for i, d in enumerate(center_row):
            if d == 0: continue
            angle = (i - w/2) * 60.0 / w
            theta = np.deg2rad(angle) + self.mu[2]
            x_end = self.mu[0] + d * np.cos(theta)
            y_end = self.mu[1] + d * np.sin(theta)
            ix = int(x_end / self.res) + self.map_size[0]//2
            iy = int(y_end / self.res) + self.map_size[1]//2
            if 0 <= ix < self.map_size[0] and 0 <= iy < self.map_size[1]:
                self.occupancy[ix, iy] = 100

    def get_map(self):
        return self.occupancy

# RRT planner
def steer(p1, p2, max_step=0.1):
    direction = p2 - p1
    length = np.linalg.norm(direction)
    if length < max_step:
        return p2
    return p1 + direction / length * max_step

class RRTPlanner:
    def __init__(self, occ_grid, start, goal, max_iter=5000):
        self.grid = occ_grid
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.max_iter = max_iter
        self.tree = {tuple(self.start): None}

    def plan(self):
        for i in range(self.max_iter):
            rand = np.random.rand(2) * np.array(self.grid.shape) * 0.05
            nearest = min(self.tree.keys(), key=lambda p: np.linalg.norm(np.array(p)-rand))
            new_pt = steer(np.array(nearest), rand)
            if not self._collides(new_pt):
                self.tree[tuple(new_pt)] = nearest
                if np.linalg.norm(new_pt - self.goal) < 0.1:
                    self.tree[tuple(self.goal)] = tuple(new_pt)
                    break
        return self._reconstruct_path()

    def _collides(self, pt):
        ix, iy = int(pt[0]/0.05)+self.grid.shape[0]//2, int(pt[1]/0.05)+self.grid.shape[1]//2
        if ix<0 or iy<0 or ix>=self.grid.shape[0] or iy>=self.grid.shape[1]:
            return True
        return self.grid[ix, iy] > 50

    def _reconstruct_path(self):
        path = []
        cur = tuple(self.goal)
        while cur is not None:
            path.append(np.array(cur))
            cur = self.tree.get(cur)
        return path[::-1]

# Main loop
if __name__ == '__main__':
    imu = IMUReader()
    lidar = LidarReader()
    depth_cam = DepthCameraReader()
    slam = EKFSLAM()

    def sensor_loop():
        last = time.time()
        while True:
            t = time.time()
            dt = t - last
            last = t
            acc, gyro = imu.read()
            scan = lidar.read()
            depth = depth_cam.read()
            slam.predict(acc, gyro, dt)
            slam.update_lidar(scan)
            slam.update_depth(depth)
            time.sleep(0.05)

    thread = threading.Thread(target=sensor_loop, daemon=True)
    thread.start()

    # Give time to build map
    time.sleep(5)
    occ = slam.get_map()
    start = (0,0)
    goal = (2,2)
    planner = RRTPlanner(occ, start, goal)
    path = planner.plan()
    xs, ys = zip(*path)
    plt.plot(xs, ys)
    plt.imshow(occ.T, origin='lower', cmap='gray')
    plt.show()
