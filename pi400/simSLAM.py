import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.stats import norm
from scipy.ndimage import gaussian_filter
import time

class RobotSimulator:
    def __init__(self, world_size=20.0, motion_noise_std=(0.05, 0.02), 
                 lidar_range=10.0, lidar_fov=270, lidar_noise_std=0.05):
        self.world_size = world_size
        self.motion_noise_std = motion_noise_std
        self.lidar_range = lidar_range
        self.lidar_fov = np.radians(lidar_fov)
        self.lidar_noise_std = lidar_noise_std
        self.landmarks = self.create_environment()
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
        """Efficient lidar simulation with ray casting"""
        angles = np.linspace(-self.lidar_fov/2, self.lidar_fov/2, num_beams)
        measurements = []
        
        for angle in angles:
            beam_angle = (self.x[2] + angle) % (2*np.pi)
            dx = np.cos(beam_angle)
            dy = np.sin(beam_angle)
            
            min_dist = self.lidar_range
            detected = False
            
            # Ray casting algorithm
            step = 0.05
            for d in np.arange(0, self.lidar_range, step):
                x = self.x[0] + d * dx
                y = self.x[1] + d * dy
                
                # Check if point is near any landmark
                distances = np.sqrt((self.landmarks[:,0]-x)**2 + (self.landmarks[:,1]-y)**2)
                if np.any(distances < 0.1):  # Hit tolerance
                    min_dist = d
                    detected = True
                    break
            
            # Add noise
            if detected:
                min_dist += np.random.normal(0, self.lidar_noise_std)
                min_dist = min(min_dist, self.lidar_range)
            
            measurements.append((angle, min_dist, detected))
        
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
    def __init__(self, num_particles=30, map_size=(20, 20), map_resolution=0.1,
                 motion_noise=(0.05, 0.02), lidar_range=10.0):
        self.num_particles = num_particles
        self.map_size = map_size
        self.map_resolution = map_resolution
        self.motion_noise = motion_noise
        self.lidar_range = lidar_range
        self.particles = self.initialize_particles()
        self.best_particle_idx = 0
        self.estimated_path = []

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
        for p in self.particles:
            p.update_pose(v, w, dt, self.motion_noise)

    def update(self, measurements):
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
        return self.particles[self.best_particle_idx].map
    
    def get_estimated_pose(self):
        return self.particles[self.best_particle_idx].pose


def run_simulation():
    # Tuned parameters for better performance
    NUM_PARTICLES = 30
    MAP_SIZE = (20, 20)
    MAP_RESOLUTION = 0.01  # Higher resolution map
    MOTION_NOISE = (0.05, 0.02)
    LIDAR_RANGE = 10.0
    LIDAR_FOV = 180
    LIDAR_NOISE_STD = 0.05
    
    robot = RobotSimulator(
        world_size=MAP_SIZE[0],
        motion_noise_std=MOTION_NOISE,
        lidar_range=LIDAR_RANGE,
        lidar_fov=LIDAR_FOV,
        lidar_noise_std=LIDAR_NOISE_STD
    )
    
    slam = FastSLAM(
        num_particles=NUM_PARTICLES,
        map_size=MAP_SIZE,
        map_resolution=MAP_RESOLUTION,
        motion_noise=MOTION_NOISE,
        lidar_range=LIDAR_RANGE
    )
    
    # Create figure with better layout
    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    fig.suptitle("SLAM Simulation - Visible Obstacles in Robot View", fontsize=16)
    
    # Smoother trajectory: Circular path
    trajectory = []
    steps_per_loop = 100
    for i in range(steps_per_loop):
        # Circular motion: constant forward velocity, varying angular velocity
        v = 0.5
        w = 0.5 * np.sin(2*np.pi*i/steps_per_loop)
        trajectory.append((v, w))
    
    # Add a straight segment after the loop
    trajectory.extend([(0.5, 0)] * 50)
    
    # Animation variables
    path_line, = ax1.plot([], [], 'r-', linewidth=2, label='Estimated Path')
    true_path_line, = ax1.plot([], [], 'b-', alpha=0.7, label='True Path')
    robot_pos = ax1.plot([], [], 'bo', markersize=8)[0]
    lidar_lines = []
    for _ in range(60):
        line, = ax1.plot([], [], 'g-', alpha=0.3, lw=0.8)
        lidar_lines.append(line)
    
    # Plot obstacles in robot view (ax1) - ADDED
    obstacles = ax1.scatter(robot.landmarks[:,0], robot.landmarks[:,1], s=3, c='black', alpha=0.7)
    
    # Map visualization
    map_img = ax2.imshow(np.zeros((200, 200)), cmap='RdYlGn_r', 
                        vmin=-1, vmax=1, origin='lower',
                        extent=[0, MAP_SIZE[0], 0, MAP_SIZE[1]])
    est_robot = ax2.plot([], [], 'ro', markersize=6)[0]
    est_path_line, = ax2.plot([], [], 'r-', linewidth=2, label='Estimated Path')
    
    # Plot landmarks for reference in map view
    ax2.scatter(robot.landmarks[:,0], robot.landmarks[:,1], s=2, c='black', alpha=0.3)
    
    def init_animation():
        ax1.set_title("Robot View (Visible Obstacles)")
        ax1.set_xlim(0, MAP_SIZE[0])
        ax1.set_ylim(0, MAP_SIZE[1])
        ax1.set_aspect('equal')
        ax1.grid(True)
        ax1.legend(loc='upper right')
        
        ax2.set_title("SLAM Occupancy Grid")
        ax2.set_xlim(0, MAP_SIZE[0])
        ax2.set_ylim(0, MAP_SIZE[1])
        ax2.set_aspect('equal')
        ax2.grid(True)
        ax2.legend(loc='upper right')
        return path_line, true_path_line, robot_pos, *lidar_lines, map_img, est_robot, est_path_line
    
    def update(frame):
        if frame < len(trajectory):
            v, w = trajectory[frame]
            true_pose = robot.move(v, w)
            measurements = robot.get_lidar_measurements(num_beams=60)
            
            # Update SLAM
            slam.predict(v, w)
            slam.update(measurements)
            est_pose = slam.get_estimated_pose()
            
            # Update robot view
            true_path = np.array(robot.true_path)
            true_path_line.set_data(true_path[:, 0], true_path[:, 1])
            robot_pos.set_data([true_pose[0]], [true_pose[1]])
            
            # Update lidar visualization
            for i, (angle, z, detected) in enumerate(measurements):
                beam_angle = angle + true_pose[2]
                end_x = true_pose[0] + z * np.cos(beam_angle)
                end_y = true_pose[1] + z * np.sin(beam_angle)
                lidar_lines[i].set_data(
                    [true_pose[0], end_x], [true_pose[1], end_y]
                )
            
            # Update estimated path
            est_path = np.array(slam.estimated_path)
            path_line.set_data(est_path[:, 0], est_path[:, 1])
            
            # Update map visualization
            grid_map = slam.get_best_map()
            # Convert log-odds to probability
            prob_map = 1 - 1/(1+np.exp(grid_map))
            # Apply smoothing for better visualization
            smoothed_map = gaussian_filter(prob_map, sigma=0.8)
            # Enhance contrast
            viz_map = np.clip(2*(smoothed_map - 0.5), -1, 1)
            map_img.set_data(viz_map)
            
            # Update estimated robot position on map
            est_robot.set_data([est_pose[0]], [est_pose[1]])
            
            # Update estimated path on map
            est_path_line.set_data(est_path[:, 0], est_path[:, 1])
        
        return path_line, true_path_line, robot_pos, *lidar_lines, map_img, est_robot, est_path_line
    
    ani = animation.FuncAnimation(
        fig, update, frames=len(trajectory)+10,
        init_func=init_animation, blit=True, interval=50, repeat=False
    )
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_simulation()