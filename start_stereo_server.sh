#!/bin/bash
# Start the FFS stereo depth estimation server.
# Requires the 'ffs' conda environment.
#
# Usage: ./start_stereo_server.sh [--port 8443] [--host 0.0.0.0]

cd "$(dirname "$0")/Fast-FoundationStereoPose/ffsd_demos"
conda activate ffs
exec python stereo_server.py "$@"
