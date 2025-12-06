import cv2
import numpy as np

# ------------------- CONFIG -------------------
MARKER_SIZE_MM = 100          # Real physical size of your marker in mm
DICTIONARY = cv2.aruco.DICT_6X6_250   # Most robust in 2025
MARKER_ID_TO_TRACK = 42       # Change to your marker's ID
# ------------------------------------------------

# 1. Set up dictionary and detector
dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

# 2. Camera calibration (critical for accurate pose!)
# Use your own camera matrix & dist coeffs (get them with ChArUco calibration)
# Example for a typical webcam (replace with your values!)
camera_matrix = np.array([[1000,    0,  640],
                          [   0, 1000,  360],
                          [   0,    0,    1]], dtype=np.float32)
dist_coeffs = np.zeros((4,1))  # assuming no lens distortion (or fill real ones)

# 3. Open camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("ArUco Marker Tracking with Coordinate Labels")
print("Press 'q' to quit")
print("Make sure marker ID", MARKER_ID_TO_TRACK, "is in view")

# Function to draw coordinate labels
def draw_coordinate_labels(frame, rvec, tvec, camera_matrix, dist_coeffs, axis_length):
    """Draw X, Y, Z labels at the ends of coordinate axes"""
    try:
        # Define axis endpoints in 3D (relative to marker center)
        # In OpenCV coordinate system: X=right, Y=down, Z=forward (from camera)
        axis_points_3d = np.array([
            [0, 0, 0],                    # Origin
            [axis_length, 0, 0],          # X-axis end (right)
            [0, axis_length, 0],          # Y-axis end (down)  
            [0, 0, -axis_length]          # Z-axis end (forward)
        ], dtype=np.float32)
        
        # Project 3D points to 2D image plane
        axis_points_2d, _ = cv2.projectPoints(
            axis_points_3d, rvec, tvec, 
            camera_matrix, dist_coeffs
        )
        
        # Reshape and convert to integer coordinates
        axis_points_2d = axis_points_2d.reshape(-1, 2).astype(int)
        
        # Get the projected points
        origin = axis_points_2d[0]
        x_end = axis_points_2d[1]
        y_end = axis_points_2d[2]
        z_end = axis_points_2d[3]
        
        # Debug: Print points to console
        # print(f"Origin: {origin}, X: {x_end}, Y: {y_end}, Z: {z_end}")
        
        # Check if points are within frame bounds
        h, w = frame.shape[:2]
        points_within_bounds = all(0 <= p[0] < w and 0 <= p[1] < h for p in [origin, x_end, y_end, z_end])
        
        if not points_within_bounds:
            print("Warning: Some axis points are outside frame bounds")
        
        # Draw labels with background for better visibility
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        
        # Function to draw text with background
        def draw_text_with_bg(img, text, pos, text_color, bg_color=(0, 0, 0)):
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            # Background rectangle
            bg_rect = (pos[0] - 2, pos[1] - text_size[1] - 2,
                      pos[0] + text_size[0] + 2, pos[1] + 2)
            cv2.rectangle(img, bg_rect[:2], bg_rect[2:], bg_color, -1)
            # Text
            cv2.putText(img, text, pos, font, font_scale, text_color, thickness)
        
        # Draw X label (Red) - positioned slightly beyond the X-axis end
        draw_text_with_bg(frame, "X", (x_end[0] + 8, x_end[1]), (0, 0, 255))
        
        # Draw Y label (Green) - positioned slightly beyond the Y-axis end
        draw_text_with_bg(frame, "Y", (y_end[0], y_end[1] + 25), (0, 255, 0))
        
        # Draw Z label (Blue) - positioned slightly beyond the Z-axis end
        draw_text_with_bg(frame, "Z", (z_end[0] - 25, z_end[1]), (255, 0, 0))
        
        # Draw origin label
        draw_text_with_bg(frame, "O", (origin[0] + 8, origin[1] - 8), (255, 255, 255))
        
        # Draw small colored circles at axis ends for reference
        cv2.circle(frame, tuple(x_end), 5, (0, 0, 255), -1)   # Red for X
        cv2.circle(frame, tuple(y_end), 5, (0, 255, 0), -1)   # Green for Y
        cv2.circle(frame, tuple(z_end), 5, (255, 0, 0), -1)   # Blue for Z
        cv2.circle(frame, tuple(origin), 6, (255, 255, 255), -1)  # White for origin
        
        return True
        
    except Exception as e:
        print(f"Error drawing coordinate labels: {e}")
        return False

while True:
    ret, frame = cap.read()
    if not ret: 
        print("Failed to grab frame")
        break

    # Create a copy for drawing (in case we need it)
    display_frame = frame.copy()
    
    # 4. Detect markers
    corners, ids, rejected = detector.detectMarkers(frame)

    if ids is not None:
        # Draw all detected markers (green outlines)
        cv2.aruco.drawDetectedMarkers(display_frame, corners, ids)
        
        # Debug: Print detected IDs
        # print(f"Detected IDs: {ids.flatten()}")

        # 5. Pose estimation for each detected marker
        rvecs, tvecs, objPoints = cv2.aruco.estimatePoseSingleMarkers(
            corners, MARKER_SIZE_MM, camera_matrix, dist_coeffs
        )

        for i in range(len(ids)):
            marker_id = ids[i][0]  # Flatten for single ID per marker
            if marker_id == MARKER_ID_TO_TRACK:
                rvec, tvec = rvecs[i][0], tvecs[i][0]

                # Draw axis (red=X, green=Y, blue=Z)
                axis_length = MARKER_SIZE_MM * 0.5
                cv2.drawFrameAxes(display_frame, camera_matrix, dist_coeffs, 
                                 rvec, tvec, axis_length)

                # Draw coordinate labels
                labels_drawn = draw_coordinate_labels(
                    display_frame, rvec, tvec, 
                    camera_matrix, dist_coeffs, axis_length
                )
                
                if not labels_drawn:
                    print("Could not draw coordinate labels")

                # Show distance and angles
                distance = np.linalg.norm(tvec) / 1000  # meters
                rotation_matrix = cv2.Rodrigues(rvec)[0]
                
                # Get Euler angles (roll, pitch, yaw)
                # Note: Different methods exist for Euler angle conversion
                # This is a simple approach
                sy = np.sqrt(rotation_matrix[0,0] * rotation_matrix[0,0] + 
                            rotation_matrix[1,0] * rotation_matrix[1,0])
                
                singular = sy < 1e-6
                
                if not singular:
                    roll = np.arctan2(rotation_matrix[2,1], rotation_matrix[2,2])
                    pitch = np.arctan2(-rotation_matrix[2,0], sy)
                    yaw = np.arctan2(rotation_matrix[1,0], rotation_matrix[0,0])
                else:
                    roll = np.arctan2(-rotation_matrix[1,2], rotation_matrix[1,1])
                    pitch = np.arctan2(-rotation_matrix[2,0], sy)
                    yaw = 0
                
                # Convert to degrees
                roll_deg = roll * 180 / np.pi
                pitch_deg = pitch * 180 / np.pi
                yaw_deg = yaw * 180 / np.pi

                # Display information at the top of the frame
                text1 = f"ID:{marker_id}  Distance: {distance:.2f}m"
                text2 = f"Position: X:{tvec[0]/1000:.2f}m Y:{tvec[1]/1000:.2f}m Z:{tvec[2]/1000:.2f}m"
                text3 = f"Orientation: Roll:{roll_deg:.0f}° Pitch:{pitch_deg:.0f}° Yaw:{yaw_deg:.0f}°"
                
                cv2.putText(display_frame, text1, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_frame, text2, (10, 65), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                cv2.putText(display_frame, text3, (10, 95), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 1)
                
                # Draw a rectangle around the detected marker
                corner_points = corners[i][0].astype(int)
                cv2.polylines(display_frame, [corner_points], True, (0, 255, 255), 2)
                
    else:
        # Display message when no markers detected
        cv2.putText(display_frame, "No markers detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(display_frame, f"Looking for ID: {MARKER_ID_TO_TRACK}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)

    # Display instructions at bottom
    cv2.putText(display_frame, "Press 'q' to quit | 'd' to toggle debug info", 
               (10, display_frame.shape[0] - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Show frame
    cv2.imshow("ArUco Detection with Coordinate Labels", display_frame)
    
    # Check for quit key
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("Quitting...")
        break
    elif key == ord(' '):  # Spacebar to pause
        print("Paused. Press any key to continue...")
        cv2.waitKey(0)
    elif key == ord('d'):  # Debug mode
        debug_mode = not debug_mode
        print(f"Debug mode: {debug_mode}")

cap.release()
cv2.destroyAllWindows()
print("Program ended")