#!/usr/bin/env python3
import os
import rospy
import numpy as np
import time
import cv2
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PointStamped, PoseStamped
import threading
import heapq

class AStarPlanner:
    def __init__(self, occupancy_grid, resolution=0.05, clearance_radius=2):
        """
        occupancy_grid : np.array
            Binary occupancy map (0=free, 1=obstacle)
        resolution : float
            Size of each grid cell in meters
        clearance_radius : int
            Number of grid cells to keep clear around the robot
        """
        self.grid = (occupancy_grid > 127).astype(np.uint8)  # obstacles=1, free=0
        self.resolution = resolution
        self.height, self.width = self.grid.shape
        self.clearance_radius = clearance_radius

    def heuristic(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def has_clearance(self, point):
        x, y = point
        r = self.clearance_radius
        # Clip patch to map bounds
        x0, x1 = max(0, x - r), min(self.width, x + r + 1)
        y0, y1 = max(0, y - r), min(self.height, y + r + 1)
        patch = self.grid[y0:y1, x0:x1]
        return np.all(patch == 0)  # True if all cells are free

    def plan(self, start_px, goal_px):
        # start_px and goal_px are already in pixels
        if not self.has_clearance(start_px) or not self.has_clearance(goal_px):
            print("Start or goal has insufficient clearance!")
            return None

        open_list = []
        heapq.heappush(open_list, (0, start_px))
        came_from = {}
        g = {start_px: 0}
        directions = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]

        while open_list:
            _, current = heapq.heappop(open_list)
            if current == goal_px:
                return self.reconstruct_path(came_from, current)

            for d in directions:
                neighbor = (current[0]+d[0], current[1]+d[1])
                if (0 <= neighbor[0] < self.width and 
                    0 <= neighbor[1] < self.height and 
                    self.grid[neighbor[1], neighbor[0]] == 0 and 
                    self.has_clearance(neighbor)):
                    
                    step_cost = np.linalg.norm(d)
                    tentative_g = g[current] + step_cost
                    if neighbor not in g or tentative_g < g[neighbor]:
                        g[neighbor] = tentative_g
                        f = tentative_g + self.heuristic(neighbor, goal_px)
                        heapq.heappush(open_list, (f, neighbor))
                        came_from[neighbor] = current

        print("No path found!")
        return None

    def reconstruct_path(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

# ----------------------------
# CleanOnlineMapper
# ----------------------------
class CleanOnlineMapper:
    def __init__(self):
        rospy.init_node("clean_online_mapper", anonymous=False)
        self.grid_resolution = rospy.get_param("~grid_resolution", 0.05)
        self.grid_size_pixels = rospy.get_param("~grid_size_pixels", 500)
        self.vehicle_width = rospy.get_param("~vehicle_width", 0.5)
        self.safety_margin = rospy.get_param("~safety_margin", 0.1)
        self.waypoint_reach_radius = rospy.get_param("~waypoint_reached_radius", 0.3)
        self.waypoint_reach_required = 3
        self.occupancy_img = np.zeros((self.grid_size_pixels, self.grid_size_pixels), dtype=np.uint8)
        self.map_has_data = False
        self.current_pose = None
        self.robot_yaw = 0.0
        self.goal = None
        self.waypoints_to_publish = []
        self.current_waypoint_idx = -1
        self.waypoint_reach_counter = 0
        self.lock = threading.Lock()
        self.waypoint_lock = threading.Lock()
        self.last_robot_pos = None
        self.last_move_time = rospy.Time.now()
        self.min_move_dist = 0.05
        self.stuck_timeout = 2.0
        # --- Create Directory for Maps ---
        self.map_save_dir = os.path.expanduser("~/ros_map") # l1
        if not os.path.exists(self.map_save_dir): # l2
            os.makedirs(self.map_save_dir) # l3

        # Publishers and subscribers
        self.path_pub = rospy.Publisher('/radha', Path, queue_size=1)
        self.waypoint_pub = rospy.Publisher('/wpts', PointStamped, queue_size=5)
        self.sub_scan = rospy.Subscriber('/registered_scan', PointCloud2, self.cloud_callback)
        self.sub_odom = rospy.Subscriber('/state_estimation', Odometry, self.odom_callback)
        self.sub_goal = rospy.Subscriber('/way_point', PointStamped, self.goal_callback)

        # Threads
        self.planning_event = threading.Event()
        self.planner_thread = threading.Thread(target=self.path_planner_worker, daemon=True)
        self.planner_thread.start()
        self.waypoint_thread = threading.Thread(target=self.waypoint_publisher_worker, daemon=True)
        self.waypoint_thread.start()

        self._planning_in_progress = False
        self.last_saved_goal = None

    # ---------------- World <-> Pixel ----------------
    def world_to_pixel(self, pts):
        center = self.grid_size_pixels // 2
        arr = np.array(pts)
        coords = np.floor(arr / self.grid_resolution).astype(int)
        coords[:,0] += center
        coords[:,1] += center
        coords = np.clip(coords, 0, self.grid_size_pixels-1)
        return coords

    def pixel_to_world(self, px, py):
        center = self.grid_size_pixels // 2
        return (px - center) * self.grid_resolution, (py - center) * self.grid_resolution

    # ---------------- Callbacks ----------------
    def odom_callback(self, msg):
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        self.current_pose = (x, y)
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y*q.y + q.z*q.z)
        self.robot_yaw = float(np.arctan2(siny_cosp, cosy_cosp))
        current_pos = np.array([x, y])
        if self.last_robot_pos is not None:
            moved_dist = np.linalg.norm(current_pos - self.last_robot_pos)
            if moved_dist > self.min_move_dist:
                self.last_move_time = rospy.Time.now()
        self.last_robot_pos = current_pos
        # Waypoint reach logic
        with self.waypoint_lock:
            if 0 <= self.current_waypoint_idx < len(self.waypoints_to_publish):
                wx, wy = self.waypoints_to_publish[self.current_waypoint_idx]
                dist = np.linalg.norm(np.array([wx, wy]) - current_pos)
                if dist < self.waypoint_reach_radius:
                    self.waypoint_reach_counter += 1
                    if self.waypoint_reach_counter >= self.waypoint_reach_required:
                        self.current_waypoint_idx += 1
                        self.waypoint_reach_counter = 0
                else:
                    self.waypoint_reach_counter = 0
                # Stuck detection
                elapsed = (rospy.Time.now() - self.last_move_time).to_sec()
                if elapsed > self.stuck_timeout:
                    rospy.logwarn(f"Robot stuck > {self.stuck_timeout}s, advancing waypoint")
                    self.current_waypoint_idx += 1
                    self.last_move_time = rospy.Time.now()
                    self.waypoint_reach_counter = 0

    def goal_callback(self, msg):
        self.goal = (msg.point.x, msg.point.y)
        self.planning_event.set()

    def cloud_callback(self, msg):
        pts = np.array([[p[0], p[1], p[2]] for p in pc2.read_points(msg, field_names=("x","y","z"), skip_nans=True)])
        if pts.size == 0:
            return
        coords = pts[:, :2]
        px_coords = self.world_to_pixel(coords)
        self.occupancy_img[px_coords[:,1], px_coords[:,0]] = 255
        self.map_has_data = True

    # ---------------- Planner ----------------
    def path_planner_worker(self):
        while not rospy.is_shutdown():
            if self.map_has_data and self.current_pose and self.goal and not self._planning_in_progress:
                self._planning_in_progress = True
                try:
                    self.run_path_planner()
                finally:
                    self._planning_in_progress = False
            time.sleep(0.5)

    def porun_path_planner(self):
        if self.goal is None or self.current_pose is None:
            return
        occ = self.occupancy_img.copy()
        planner = AStarPlanner(occ)
        start_px = tuple(self.world_to_pixel([self.current_pose])[0])
        goal_px = tuple(self.world_to_pixel([self.goal])[0])
        path_px = planner.plan(start_px, goal_px)
        if path_px:
            waypoints_world = self.extract_corner_waypoints(path_px)
            start_np = np.array(self.current_pose)
            distances = [np.linalg.norm(np.array(wp) - start_np) for wp in waypoints_world]
            min_idx = int(np.argmin(distances))
            with self.waypoint_lock:
                self.waypoints_to_publish = waypoints_world[min_idx:]
                self.current_waypoint_idx = 0
                self.waypoint_reach_counter = 0
            self.publish_path(path_px)

    def run_path_planner(self):
        if self.goal is None or self.current_pose is None:
            return

        # 1️⃣ Copy occupancy image
        occ = self.occupancy_img.copy()

        # Inflate obstacles
        inflate_radius = int(np.ceil((self.vehicle_width/2 + self.safety_margin)/self.grid_resolution))
        if inflate_radius > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*inflate_radius+1, 2*inflate_radius+1))
            occ = cv2.dilate(occ, kernel)
        
        # --- Save Map to PNG ---
        timestamp = int(rospy.Time.now().to_sec())
        filename = os.path.join(self.map_save_dir, f"map_{timestamp}.png")
        # Save the inflated map (obstacles are white, free space is black)
        cv2.imwrite(filename, occ)
        rospy.loginfo(f"Map saved: {filename}")

        # Path clearance (smaller than inflate)
        path_clearance_cells = max(1, inflate_radius // 2)
        planner = AStarPlanner(occ, resolution=self.grid_resolution, clearance_radius=0)

        # 4️⃣ Convert start/goal to pixels
        start_px = tuple(self.world_to_pixel([self.current_pose])[0])
        goal_px = tuple(self.world_to_pixel([self.goal])[0])

        # 5️⃣ Plan path
        path_px = planner.plan(start_px, goal_px)
        if path_px:
            waypoints_world = self.extract_corner_waypoints(path_px)
            start_np = np.array(self.current_pose)
            distances = [np.linalg.norm(np.array(wp) - start_np) for wp in waypoints_world]
            min_idx = int(np.argmin(distances))
            with self.waypoint_lock:
                self.waypoints_to_publish = waypoints_world[min_idx:]
                self.current_waypoint_idx = 0
                self.waypoint_reach_counter = 0
            self.publish_path(path_px)


    def extract_corner_waypoints(self, path_px, angle_thresh_deg=135):
        if len(path_px) < 3:
            return [self.pixel_to_world(px, py) for px, py in path_px]
        corners = [path_px[0]]
        for i in range(1, len(path_px)-1):
            p_prev = np.array(path_px[i-1])
            p_curr = np.array(path_px[i])
            p_next = np.array(path_px[i+1])
            v1 = p_prev - p_curr
            v2 = p_next - p_curr
            ang = np.degrees(np.arccos(np.clip(np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9), -1,1)))
            if ang < angle_thresh_deg:
                corners.append(tuple(path_px[i]))
        corners.append(path_px[-1])
        corners = list(dict.fromkeys(corners))
        return [self.pixel_to_world(px, py) for px, py in corners]

    def publish_path(self, path_px):
        path_msg = Path()
        path_msg.header.stamp = rospy.Time.now()
        path_msg.header.frame_id = "map"
        for px, py in path_px:
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = "map"
            x, y = self.pixel_to_world(px, py)
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)

    # ---------------- Waypoint publisher ----------------
    def waypoint_publisher_worker(self):
        rate = rospy.Rate(5)
        while not rospy.is_shutdown():
            with self.waypoint_lock:
                if 0 <= self.current_waypoint_idx < len(self.waypoints_to_publish):
                    wx, wy = self.waypoints_to_publish[self.current_waypoint_idx]
                    msg = PointStamped()
                    msg.header.stamp = rospy.Time.now()
                    msg.header.frame_id = "map"
                    msg.point.x = wx
                    msg.point.y = wy
                    msg.point.z = 0.0
                    self.waypoint_pub.publish(msg)
            rate.sleep()

# ---------------- Main ----------------
if __name__ == "__main__":
    try:
        mapper = CleanOnlineMapper()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
