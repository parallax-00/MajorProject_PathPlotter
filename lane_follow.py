import cv2
import numpy as np

# =====================
# Region of interest mask
# =====================
def region_of_interest(img):
    height, width = img.shape[:2]
    polygons = np.array([[
        (int(0.1 * width), height),
        (int(0.9 * width), height),
        (int(0.55 * width), int(height * 0.6)),
        (int(0.45 * width), int(height * 0.6))
    ]])
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, polygons, 255)
    return cv2.bitwise_and(img, mask)

# =====================
# Make coordinates for a line from slope/intercept
# =====================
def make_coordinates(image, slope, intercept):
    y1 = image.shape[0]
    y2 = int(y1 * 0.6)
    if slope == 0:  # avoid div by zero
        slope = 0.1
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])

# =====================
# Average left & right lane lines
# =====================
def average_slope_intercept(image, lines):
    left_fit = []
    right_fit = []
    if lines is None:
        return None

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:  # skip vertical lines
            continue
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        length = np.hypot(x2 - x1, y2 - y1)

        # classify lines by slope
        if slope < -0.5:
            left_fit.append((slope, intercept, length))
        elif slope > 0.5:
            right_fit.append((slope, intercept, length))

    left_line, right_line = None, None

    if left_fit:
        slopes, intercepts, weights = zip(*left_fit)
        slope = np.dot(slopes, weights) / np.sum(weights)
        intercept = np.dot(intercepts, weights) / np.sum(weights)
        left_line = make_coordinates(image, slope, intercept)

    if right_fit:
        slopes, intercepts, weights = zip(*right_fit)
        slope = np.dot(slopes, weights) / np.sum(weights)
        intercept = np.dot(intercepts, weights) / np.sum(weights)
        right_line = make_coordinates(image, slope, intercept)

    return np.array([left_line, right_line], dtype=object)

# =====================
# Draw dotted or dashed lines
# =====================
def draw_dotted_line(img, line, color=(0, 255, 0), thickness=10, gap=30, style='dots'):
    if line is None:
        return img

    x1, y1, x2, y2 = line
    length = int(np.hypot(x2 - x1, y2 - y1))
    if length == 0:
        return img

    num_dots = max(length // gap, 1)

    if style == 'dots':
        for i in range(num_dots + 1):
            t = i / num_dots
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            cv2.circle(img, (x, y), thickness // 2, color, -1)
    elif style == 'dashes':
        dash_length = gap // 2
        for i in range(num_dots):
            start_t = i / num_dots
            end_t = min((i + dash_length / length), 1)
            start_x = int(x1 + start_t * (x2 - x1))
            start_y = int(y1 + start_t * (y2 - y1))
            end_x = int(x1 + end_t * (x2 - x1))
            end_y = int(y1 + end_t * (y2 - y1))
            cv2.line(img, (start_x, start_y), (end_x, end_y), color, thickness)

    return img

# =====================
# Process each frame
# =====================
def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    cropped_edges = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=2,
        theta=np.pi/180,
        threshold=50,
        minLineLength=50,
        maxLineGap=150
    )

    averaged_lines = average_slope_intercept(frame, lines)
    line_img = np.zeros_like(frame)

    if averaged_lines is not None:
        for line in averaged_lines:
            line_img = draw_dotted_line(line_img, line, (0, 255, 0), thickness=12, gap=40, style='dashes')

    return cv2.addWeighted(frame, 0.8, line_img, 1, 1)

# =====================
# Main video loop
# =====================
def main():
    cap = cv2.VideoCapture("road_video.mp4")  # change to your video path

    # Optional: save output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter("lane_output.mp4", fourcc, 20.0,
                          (int(cap.get(3)), int(cap.get(4))))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        combo = process_frame(frame)
        out.write(combo)

        cv2.imshow("Lane Detection", combo)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()