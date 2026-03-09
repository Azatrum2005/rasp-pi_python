import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Set up serial connection
ser = serial.Serial('/dev/serial0', 115200, timeout=1)

# Buffers for data
distances = []
times = []
start_time = time.time()

# Matplotlib figure setup
fig, ax = plt.subplots()
line, = ax.plot([], [], lw=2)
ax.set_title('Live TF Mini-S Distance')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Distance (cm)')
ax.grid(True)

def init():
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 400)  # Adjust based on expected range
    line.set_data([], [])
    return line,

def update(frame):
    global start_time
    # Try to read a full 9-byte frame
    while ser.in_waiting >= 9:
        bytes_serial = ser.read(9)
        if bytes_serial[0] == 89 and bytes_serial[1] == 89:
            distance = bytes_serial[2] + bytes_serial[3] * 256
            current_time = time.time() - start_time
            distances.append(distance)
            times.append(current_time)

            # Keep only the last 10 seconds of data
            while times and (current_time - times[0] > 10):
                times.pop(0)
                distances.pop(0)

            ax.set_xlim(max(0, current_time - 10), current_time + 1)
            line.set_data(times, distances)

    return line,

ani = animation.FuncAnimation(fig, update, init_func=init, interval=10, blit=True)
plt.tight_layout()
plt.show()

ser.close()
