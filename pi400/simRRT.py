import numpy as np
import cv2
import math
import random
from collections import deque

# Parameters
GRID_SIZE = (600, 600)  # Height, Width
OBSTACLE_COUNT = 40
OBSTACLE_RADIUS = 20
ROBOT_RADIUS = 10
GOAL_RADIUS = 10
STEP_SIZE = 50
MAX_ITERATIONS = 3000
GOAL_THRESHOLD = 20
REWIRE_RADIUS = 100
GOAL_BIAS = 0.1  

# Colors
BACKGROUND = (240, 240, 240)
OBSTACLE = (50, 50, 150)
ROBOT = (20, 180, 20)
GOAL = (20, 20, 220)
PATH = (220, 50, 50)
TREE = (180, 180, 220)
VISITED = (200, 200, 250)
CURRENT = (250, 150, 50)

class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0.0
        self.children = []

def distance(node1, node2):
    return math.sqrt((node1.x - node2.x)**2 + (node1.y - node2.y)**2)

def is_collision_free(new_node, parent_node, obstacles):
    # Check direct line between nodes
    steps = int(distance(new_node, parent_node) / 1)
    if steps == 0:
        steps = 1
        
    for i in range(steps + 1):
        t = i / steps
        x = int(parent_node.x + t * (new_node.x - parent_node.x))
        y = int(parent_node.y + t * (new_node.y - parent_node.y))
        
        # Check against all obstacles
        for (ox, oy, r) in obstacles:
            if math.sqrt((x - ox)**2 + (y - oy)**2) <= r + ROBOT_RADIUS:
                return False
    return True

def nearest_node(tree, point):
    min_dist = float('inf')
    nearest = None
    for node in tree:
        d = distance(node, point)
        if d < min_dist:
            min_dist = d
            nearest = node
    return nearest

def steer(from_node, to_node, step_size):
    dist = distance(from_node, to_node)
    if dist < step_size:
        return to_node
    else:
        theta = math.atan2(to_node.y - from_node.y, to_node.x - from_node.x)
        return Node(
            from_node.x + step_size * math.cos(theta),
            from_node.y + step_size * math.sin(theta)
        )

def get_random_point(width, height):
    return Node(
        random.randint(ROBOT_RADIUS, width - ROBOT_RADIUS),
        random.randint(ROBOT_RADIUS, height - ROBOT_RADIUS)
    )

def create_obstacles(width, height, start, goal):
    obstacles = []
    for _ in range(OBSTACLE_COUNT):
        valid = False
        while not valid:
            x = random.randint(50, width - 50)
            y = random.randint(50, height - 50)
            # Ensure obstacles don't overlap too much
            valid = True
            for (ox, oy, r) in obstacles:
                ds = math.sqrt((start.x - ox)**2 + (start.y - oy)**2) < (r + OBSTACLE_RADIUS )
                dg = math.sqrt((goal.x - ox)**2 + (goal.y - oy)**2) < (r + OBSTACLE_RADIUS )
                print(ds,dg)
                if ds:
                    valid = False
                    break
        obstacles.append((x, y, OBSTACLE_RADIUS + random.randint(-10, 10)))
    return obstacles

def find_path(tree, goal):
    for node in tree:
        if distance(node, goal) < GOAL_THRESHOLD:
            return node
    return None

def draw_tree(img, tree):
    for node in tree:
        if node.parent:
            # Convert coordinates to integers for OpenCV
            pt1 = (int(node.x), int(node.y))
            pt2 = (int(node.parent.x), int(node.parent.y))
            cv2.line(img, pt1, pt2, TREE, 1)

def draw_path(img, node):
    path = []
    while node:
        path.append((int(node.x), int(node.y)))  # Store integer coordinates
        if node.parent:
            # Convert coordinates to integers for OpenCV
            pt1 = (int(node.x), int(node.y))
            pt2 = (int(node.parent.x), int(node.parent.y))
            cv2.line(img, pt1, pt2, PATH, 2)
        node = node.parent
    return path

def rrt_star(start, goal, obstacles, img):
    tree = [start]
    path_found = False
    path_node = None
    
    for iteration in range(MAX_ITERATIONS):
        # Sample random point (with goal biasing)
        if random.random() < GOAL_BIAS:
            rand_point = goal
        else:
            rand_point = get_random_point(img.shape[1], img.shape[0])
        
        # Find nearest node
        nearest = nearest_node(tree, rand_point)
        
        # Create new node in the direction of random point
        new_node = steer(nearest, rand_point, STEP_SIZE)
        
        # Check collision
        if is_collision_free(new_node, nearest, obstacles):
            # Find nearby nodes for potential rewiring
            nearby_nodes = []
            for node in tree:
                if distance(node, new_node) < REWIRE_RADIUS:
                    nearby_nodes.append(node)
            
            # Choose parent with minimum cost
            min_cost = nearest.cost + distance(nearest, new_node)
            best_parent = nearest
            
            for node in nearby_nodes:
                if node.cost + distance(node, new_node) < min_cost:
                    if is_collision_free(new_node, node, obstacles):
                        min_cost = node.cost + distance(node, new_node)
                        best_parent = node
            
            # Create new node with best parent
            new_node.parent = best_parent
            new_node.cost = min_cost
            tree.append(new_node)
            best_parent.children.append(new_node)
            
            # Rewire the tree
            for node in nearby_nodes:
                if node != best_parent:
                    cost_via_new = new_node.cost + distance(new_node, node)
                    if cost_via_new < node.cost:
                        if is_collision_free(node, new_node, obstacles):
                            # Remove from old parent's children
                            if node.parent:
                                node.parent.children.remove(node)
                            
                            # Update parent and cost
                            node.parent = new_node
                            node.cost = cost_via_new
                            new_node.children.append(node)
            
            # Check if goal is reached
            if distance(new_node, goal) < GOAL_THRESHOLD:
                goal.cost = new_node.cost + distance(new_node, goal)
                goal.parent = new_node
                tree.append(goal)
                path_node = goal
                path_found = True
                break
    
    return tree, path_node, path_found
 
def main():
    # Create empty grid
    grid = np.full((GRID_SIZE[0], GRID_SIZE[1], 3), BACKGROUND, dtype=np.uint8)
    
    # Randomly place start and goal
    start = Node(50, GRID_SIZE[0] // 2)
    goal = Node(GRID_SIZE[1] - 50, GRID_SIZE[0] // 2)

    # Create obstacles
    obstacles = create_obstacles(GRID_SIZE[1], GRID_SIZE[0], start, goal)
    
    # Draw obstacles
    for (x, y, r) in obstacles:
        cv2.circle(grid, (x, y), r, OBSTACLE, -1)
    
    # Draw start and goal
    cv2.circle(grid, (int(start.x), int(start.y)), ROBOT_RADIUS, ROBOT, -1)
    cv2.circle(grid, (int(goal.x), int(goal.y)), GOAL_RADIUS, GOAL, -1)
    
    # Run RRT* algorithm
    tree, goal_node, path_found = rrt_star(start, goal, obstacles, grid)
    
    # Draw tree and path
    draw_tree(grid, tree)
    
    if path_found:
        path_points = draw_path(grid, goal_node)
        path_points.reverse()  # Start to goal order
    else:
        print("Path not found!")
        path_points = []
    
    # Create robot path queue
    robot_path = deque(path_points)
    
    # Animation loop
    current_pos = (int(start.x), int(start.y))
    while True:
        display = grid.copy()
        
        # Move robot along path
        if robot_path:
            current_pos = robot_path.popleft()
        
        # Draw robot
        cv2.circle(display, current_pos, ROBOT_RADIUS, ROBOT, -1)
        cv2.circle(display, current_pos, ROBOT_RADIUS // 2, CURRENT, -1)
        
        # Draw goal
        cv2.circle(display, (int(goal.x), int(goal.y)), GOAL_RADIUS, GOAL, -1)
        
        # Display info
        cv2.putText(display, "RRT* Path Planning", (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        status = "Status: Path Found!" if path_found else "Status: Path Not Found"
        cv2.putText(display, status, (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(display, "Press 'R' to restart, 'Q' to quit", (20, GRID_SIZE[0]-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        
        # Show display
        cv2.imshow("RRT* Path Planning", display)
        
        # Check for key press
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            main()
            break
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()