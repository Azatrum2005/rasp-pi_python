import numpy as np
import cv2
import threading
import queue
import time
from scipy.stats import norm
from scipy.spatial import KDTree
from scipy.ndimage import gaussian_filter

class RobotSimulator:
    def __init__(self, world_size=20.0, motion_noise_std=(0.05, 0.02), 
                 lidar_range=10.0, lidar_fov=270, lidar_noise_std=0.05):
        self.world_size = world_size
        self.motion_noise_std = motion_noise_std
        self.lidar_range = lidar_range
        self.lidar_fov = np.radians(lidar_fov)
        self.lidar_noise_std = lidar_noise_std
        self.landmarks = self.create_environment()
        self.landmark_kdtree = KDTree(self.landmarks)  # For fast ray casting
        self.reset()
        
    def create_environment(self):
        """Create a structured environment with walls and obstacles"""
        landmarks = []
        
        # Outer walls
        for x in np.linspace(0, self.world_size, 100):
            landmarks.append((x, 0))
            landmarks.append((x, self.world_size))
            landmarks.append((0, x))
            landmarks.append((self.world_size, x))
        
        # Internal walls and obstacles
        walls = [
            ((5, 5), (5, 15)),   # Vertical wall
            ((5, 15), (15, 15)), # Horizontal wall
            ((15, 15), (15, 5)), # Vertical wall
            ((10, 5), (10, 10)), # Internal wall
            ((7, 7), (13, 7))    # Horizontal obstacle
        ]
        
        for (start, end) in walls:
            x1, y1 = start
            x2, y2 = end
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            points = int(length / 0.1)
            for t in np.linspace(0, 1, points):
                x = x1 + t*(x2-x1)
                y = y1 + t*(y2-y1)
                landmarks.append((x, y))
        
        return np.array(landmarks)

    def reset(self):
        """Reset robot to initial position"""
        self.x = np.array([1.0, 1.0, 0.0])  # [x, y, theta]
        self.true_path = [self.x.copy()]

    def move(self, v, w, dt=0.1):
        """Smooth motion model with velocity-dependent noise"""
        # Apply noise (proportional to velocity magnitude)
        v_noisy = v + np.random.normal(0, self.motion_noise_std[0] * (abs(v)+0.1))
        w_noisy = w + np.random.normal(0, self.motion_noise_std[1] * (abs(w)+0.1))
        
        # Use bicycle model for smoother turns
        if abs(w_noisy) > 1e-5:
            radius = v_noisy / w_noisy
            dtheta = w_noisy * dt
            dx = radius * (np.sin(self.x[2] + dtheta) - np.sin(self.x[2]))
            dy = radius * (np.cos(self.x[2]) - np.cos(self.x[2] + dtheta))
        else:
            dx = v_noisy * np.cos(self.x[2]) * dt
            dy = v_noisy * np.sin(self.x[2]) * dt
            dtheta = 0
            
        self.x[0] += dx
        self.x[1] += dy
        self.x[2] += dtheta
        self.x[2] = self.x[2] % (2 * np.pi)
        
        self.true_path.append(self.x.copy())
        return self.x

    def get_lidar_measurements(self, num_beams=100):
        """Efficient lidar simulation with KDTree ray casting"""
        angles = np.linspace(-self.lidar_fov/2, self.lidar_fov/2, num_beams)
        measurements = []
        
        for angle in angles:
            beam_angle = (self.x[2] + angle) % (2*np.pi)
            dx = np.cos(beam_angle)
            dy = np.sin(beam_angle)
            
            # Ray casting with KDTree
            max_steps = int(self.lidar_range / 0.1)
            for step in range(1, max_steps + 1):
                d = step * 0.1
                x = self.x[0] + d * dx
                y = self.x[1] + d * dy
                
                # Find nearest landmark
                dist, idx = self.landmark_kdtree.query([x, y])
                
                if dist < 0.1:  # Hit tolerance
                    # Add noise
                    d += np.random.normal(0, self.lidar_noise_std)
                    d = min(d, self.lidar_range)
                    measurements.append((angle, d, True))
                    break
            else:
                measurements.append((angle, self.lidar_range, False))
        
        return measurements


class Particle:
    def __init__(self, x, y, theta, weight, map_size, resolution):
        self.pose = np.array([x, y, theta])
        self.weight = weight
        
        # Initialize occupancy grid (log-odds)
        self.map_width = int(map_size[0] / resolution)
        self.map_height = int(map_size[1] / resolution)
        self.resolution = resolution
        self.map = np.zeros((self.map_height, self.map_width))  # Log-odds
        self.origin = (0, 0)  # Map origin at (0,0)

    def update_pose(self, v, w, dt=0.1, motion_noise=(0.05, 0.02)):
        """Smooth motion model matching the robot's"""
        # Apply noise
        v_noisy = v + np.random.normal(0, motion_noise[0] * (abs(v)+0.1))
        w_noisy = w + np.random.normal(0, motion_noise[1] * (abs(w)+0.1))
        
        # Bicycle model
        if abs(w_noisy) > 1e-5:
            radius = v_noisy / w_noisy
            dtheta = w_noisy * dt
            dx = radius * (np.sin(self.pose[2] + dtheta) - np.sin(self.pose[2]))
            dy = radius * (np.cos(self.pose[2]) - np.cos(self.pose[2] + dtheta))
        else:
            dx = v_noisy * np.cos(self.pose[2]) * dt
            dy = v_noisy * np.sin(self.pose[2]) * dt
            dtheta = 0
            
        self.pose[0] += dx
        self.pose[1] += dy
        self.pose[2] += dtheta
        self.pose[2] %= (2 * np.pi)

    def world_to_map(self, x, y):
        """Convert world coordinates to map indices"""
        map_x = int(x / self.resolution)
        map_y = int(y / self.resolution)
        if 0 <= map_x < self.map_width and 0 <= map_y < self.map_height:
            return map_x, map_y
        return None, None

    def update_map(self, measurements, lidar_range, free_update=-0.4, occupied_update=1.5):
        """Update map with lidar measurements using Bresenham ray casting"""
        robot_x, robot_y = self.world_to_map(self.pose[0], self.pose[1])
        if robot_x is None:
            return
        
        for angle, z, detected in measurements:
            beam_angle = self.pose[2] + angle
            end_x = self.pose[0] + z * np.cos(beam_angle)
            end_y = self.pose[1] + z * np.sin(beam_angle)
            end_map_x, end_map_y = self.world_to_map(end_x, end_y)
            
            if end_map_x is None:
                continue
                
            # Update free space along the beam
            for (x, y) in self.bresenham_line(robot_x, robot_y, end_map_x, end_map_y):
                if 0 <= x < self.map_width and 0 <= y < self.map_height:
                    self.map[y, x] = np.clip(self.map[y, x] + free_update, -10, 10)
            
            # Update endpoint if obstacle detected
            if detected and end_map_x is not None:
                self.map[end_map_y, end_map_x] = np.clip(
                    self.map[end_map_y, end_map_x] + occupied_update, -10, 10
                )

    def bresenham_line(self, x0, y0, x1, y1):
        """Bresenham's line algorithm for efficient ray tracing"""
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        
        while True:
            points.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
        return points


class FastSLAM:
    def __init__(self, num_particles=30, map_size=(20, 20), map_resolution=0.05,
                 motion_noise=(0.05, 0.02), lidar_range=10.0):
        self.num_particles = num_particles
        self.map_size = map_size
        self.map_resolution = map_resolution
        self.motion_noise = motion_noise
        self.lidar_range = lidar_range
        self.particles = self.initialize_particles()
        self.best_particle_idx = 0
        self.estimated_path = []
        self.lock = threading.Lock()

    def initialize_particles(self):
        particles = []
        for _ in range(self.num_particles):
            # Start near origin with some variance
            x = np.random.uniform(0.5, 1.5)
            y = np.random.uniform(0.5, 1.5)
            theta = np.random.uniform(0, 2*np.pi)
            p = Particle(x, y, theta, 1.0/self.num_particles, 
                         self.map_size, self.map_resolution)
            particles.append(p)
        return particles

    def predict(self, v, w, dt=0.1):
        with self.lock:
            for p in self.particles:
                p.update_pose(v, w, dt, self.motion_noise)

    def update(self, measurements):
        with self.lock:
            weights = []
            for p in self.particles:
                p.update_map(measurements, self.lidar_range)
                weight = self.calculate_likelihood(p, measurements)
                weights.append(weight)
            
            total_weight = sum(weights)
            if total_weight < 1e-10:
                weights = [1.0 / self.num_particles] * self.num_particles
            else:
                weights = [w / total_weight for w in weights]
            
            for i, p in enumerate(self.particles):
                p.weight = weights[i]
            
            self.best_particle_idx = np.argmax(weights)
            self.estimated_path.append(self.particles[self.best_particle_idx].pose.copy())
            self.resample_particles()

    def calculate_likelihood(self, particle, measurements):
        """Simplified likelihood calculation based on endpoint matching"""
        likelihood = 0.0
        for angle, z, detected in measurements:
            beam_angle = particle.pose[2] + angle
            end_x = particle.pose[0] + z * np.cos(beam_angle)
            end_y = particle.pose[1] + z * np.sin(beam_angle)
            map_x, map_y = particle.world_to_map(end_x, end_y)
            
            if map_x is None:
                continue
                
            # Reward particles where endpoint is marked as occupied
            if detected and particle.map[map_y, map_x] > 0:
                likelihood += 1.0
            # Penalize for false positives
            elif detected and particle.map[map_y, map_x] <= 0:
                likelihood -= 0.5
                
        return np.exp(likelihood)

    def resample_particles(self):
        weights = [p.weight for p in self.particles]
        cumulative_weights = np.cumsum(weights)
        step = cumulative_weights[-1] / self.num_particles
        start = np.random.uniform(0, step)
        
        new_particles = []
        for i in range(self.num_particles):
            threshold = start + i * step
            idx = np.searchsorted(cumulative_weights, threshold) % self.num_particles
            
            p = self.particles[idx]
            # Add small pose noise during resampling
            new_p = Particle(
                p.pose[0] + np.random.normal(0, 0.02),
                p.pose[1] + np.random.normal(0, 0.02),
                p.pose[2] + np.random.normal(0, 0.01),
                p.weight,
                self.map_size,
                self.map_resolution
            )
            new_p.map = p.map.copy()
            new_particles.append(new_p)
        
        self.particles = new_particles

    def get_best_map(self):
        with self.lock:
            return self.particles[self.best_particle_idx].map
    
    def get_best_map_image(self, window_size=800):
        """Convert best map to OpenCV image with visualization overlays"""
        with self.lock:
            grid_map = self.particles[self.best_particle_idx].map
            # Convert log-odds to probability
            prob_map = 1 - 1/(1+np.exp(grid_map))
            # Apply smoothing and enhance contrast
            smoothed_map = gaussian_filter(prob_map, sigma=0.5)
            viz_map = np.clip(2*(smoothed_map - 0.5), -1, 1)
            
            # Convert to color image (0-255)
            norm_map = ((viz_map + 1) * 127.5).astype(np.uint8)
            color_map = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
            
            # Resize for display
            display_size = (window_size, window_size)
            color_map = cv2.resize(color_map, display_size, interpolation=cv2.INTER_NEAREST)
            
            # Draw estimated path
            if self.estimated_path:
                path = np.array(self.estimated_path)
                path_px = (path[:, :2] / self.map_resolution * 
                          (window_size / (self.map_size[0]/self.map_resolution))).astype(int)
                for i in range(1, len(path_px)):
                    cv2.line(color_map, tuple(path_px[i-1]), tuple(path_px[i]), (0, 255, 0), 2)
                
                # Draw current pose
                current_pose = path_px[-1]
                cv2.circle(color_map, tuple(current_pose), 5, (0, 0, 255), -1)
                dx = int(15 * np.cos(self.particles[self.best_particle_idx].pose[2]))
                dy = int(15 * np.sin(self.particles[self.best_particle_idx].pose[2]))
                cv2.line(color_map, tuple(current_pose), 
                        (current_pose[0] + dx, current_pose[1] + dy), (0, 0, 255), 2)
            
            return color_map


def create_robot_view_image(robot, measurements, window_size=600):
    """Create robot-centric view with OpenCV"""
    scale = window_size / (robot.lidar_range * 2.2)  # Scaling factor
    img = np.ones((window_size, window_size, 3), dtype=np.uint8) * 255  # White background
    
    # Draw robot (center of image)
    center = (window_size // 2, window_size // 2)
    cv2.circle(img, center, 8, (255, 0, 0), -1)  # Blue robot
    
    # Draw orientation
    dx = int(20 * np.cos(robot.x[2]))
    dy = int(20 * np.sin(robot.x[2]))
    cv2.line(img, center, (center[0] + dx, center[1] + dy), (255, 0, 0), 2)
    
    # Draw lidar measurements
    for angle, z, detected in measurements:
        if detected:
            beam_angle = robot.x[2] + angle
            end_x = int(z * np.cos(beam_angle) * scale + center[0])
            end_y = int(z * np.sin(beam_angle) * scale + center[1])
            cv2.line(img, center, (end_x, end_y), (0, 255, 0), 1)
            cv2.circle(img, (end_x, end_y), 2, (0, 0, 255), -1)  # Red endpoints
    
    # Draw FOV limits
    cv2.ellipse(img, center, 
               (int(robot.lidar_range * scale), int(robot.lidar_range * scale)),
               0, np.degrees(-robot.lidar_fov/2)-90, np.degrees(robot.lidar_fov/2)-90,
               (200, 200, 200), 1)
    
    # Add info text
    cv2.putText(img, f"Position: ({robot.x[0]:.1f}, {robot.x[1]:.1f})", 
               (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, f"Heading: {np.degrees(robot.x[2]):.0f}", 
               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return img


def simulation_worker(robot, slam, trajectory, data_queue):
    """Thread for running simulation computations"""
    for i, (v, w) in enumerate(trajectory):
        start_time = time.time()
        
        # Update robot state
        robot.move(v, w)
        measurements = robot.get_lidar_measurements(num_beams=60)
        
        # Update SLAM
        slam.predict(v, w)
        slam.update(measurements)
        
        # Prepare data for visualization
        vis_data = {
            'true_pose': robot.x.copy(),
            'measurements': measurements,
            'step': i,
            'compute_time': time.time() - start_time
        }
        data_queue.put(vis_data)
    
    data_queue.put(None)  # Signal completion


def visualization_worker(robot, slam, data_queue):
    """Thread for handling visualization"""
    window_size = 600
    cv2.namedWindow("Robot View", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Occupancy Map", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Robot View", window_size, window_size)
    cv2.resizeWindow("Occupancy Map", window_size, window_size)
    
    while True:
        try:
            vis_data = data_queue.get(timeout=0.1)
            if vis_data is None:  # Simulation complete
                break
                
            # Create visualizations
            robot_view = create_robot_view_image(robot, vis_data['measurements'], window_size)
            occupancy_map = slam.get_best_map_image(window_size)
            
            # Add performance info
            cv2.putText(robot_view, f"Step: {vis_data['step']}", 
                       (10, window_size - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(robot_view, f"Compute: {vis_data['compute_time']*1000:.1f}ms", 
                       (10, window_size - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Show visualizations
            cv2.imshow("Robot View", robot_view)
            cv2.imshow("Occupancy Map", occupancy_map)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        except queue.Empty:
            continue
    
    cv2.destroyAllWindows()


def run_simulation():
    # Optimized parameters
    NUM_PARTICLES = 30
    MAP_SIZE = (20, 20)
    MAP_RESOLUTION = 0.01  # Reduced resolution for performance
    MOTION_NOISE = (0.01, 0.01)
    LIDAR_RANGE = 10.0
    LIDAR_FOV = 180
    
    robot = RobotSimulator(
        world_size=MAP_SIZE[0],
        motion_noise_std=MOTION_NOISE,
        lidar_range=LIDAR_RANGE,
        lidar_fov=LIDAR_FOV
    )
    
    slam = FastSLAM(
        num_particles=NUM_PARTICLES,
        map_size=MAP_SIZE,
        map_resolution=MAP_RESOLUTION,
        motion_noise=MOTION_NOISE,
        lidar_range=LIDAR_RANGE
    )
    
    # Create trajectory
    trajectory = []
    steps_per_loop = 200
    for i in range(steps_per_loop):
        v = 1.5
        w = 0.2 * np.sin(2*np.pi*i/steps_per_loop)
        trajectory.append((v, w))
    trajectory.extend([(0.5, 0)] * 100)
    
    # Setup threading
    data_queue = queue.Queue(maxsize=5)  # Limit queue size to prevent overbuffering
    
    # Create and start threads
    sim_thread = threading.Thread(
        target=simulation_worker, 
        args=(robot, slam, trajectory, data_queue)
    )
    
    vis_thread = threading.Thread(
        target=visualization_worker, 
        args=(robot, slam, data_queue)
    )
    
    sim_thread.start()
    vis_thread.start()
    
    # Wait for threads to complete
    sim_thread.join()
    vis_thread.join()


if __name__ == "__main__":
    run_simulation()