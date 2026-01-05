# Number of peripheral nodes (legs), randomly chosen for each crawler within this range
NODE_COUNT_RANGE = (5, 10)

# Radius (in pixels) of each circular node (used for both drawing and physical collision shape)
NODE_RADIUS = 5

# Minimum distance of a peripheral node from the center node (in pixels)
DIST_MIN = 30

# Maximum distance of a peripheral node from the center node (in pixels)
DIST_MAX = 80

# Spring stiffness (Hooke’s constant k), affects how much force is generated per unit extension
K_RANGE = (200, 800)  # Higher k → stiffer springs

# Damping coefficient for the spring (affects how fast oscillations die out)
DAMPING_RANGE = (1.0, 10.0)

# Coefficient of friction per node (used when sliding against the floor)
FRICTION_RANGE = (0.3, 2.0)

# Amplitude of the sinusoidal change in spring rest length (as a fraction of base length)
AMPLITUDE_RANGE = (0.1, 0.3)

# Phase offset for the spring oscillation, randomly initialized (in radians)
PHASE_RANGE = (0, 2 * 3.1415)

# Width and height of the simulation screen (in pixels)
SIM_WIDTH = 1400
SIM_HEIGHT = 700

# Gravity vector, -ve vertical gravity for pulling objects downward (into the screen in pymunk)
GRAVITY = (0,-980) # (X,Y) = (Horizontal gravity, Vertical gravity) 


