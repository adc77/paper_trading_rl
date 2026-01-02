#!/bin/bash

echo "Setting up Cross-Market State Fusion Paper Trading RL..."
echo ""

# Check for Apple Silicon
if [[ $(uname -m) != 'arm64' ]]; then
    echo "ERROR: This system requires Apple Silicon (M1/M2/M3/M4)"
    echo "Current architecture: $(uname -m)"
    exit 1
fi

echo "✓ Apple Silicon detected"

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $PYTHON_VERSION"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Verify MLX installation
echo ""
echo "Verifying MLX installation..."
if ! python3 - << 'EOF'
import mlx.core as mx
a = mx.array([1, 2, 3])
print("✓ MLX functional:", a)
EOF
then
    echo "ERROR: MLX installation failed"
    exit 1
fi

# Verify other dependencies
echo ""
echo "Verifying other dependencies..."
python3 -c "import websockets, flask, flask_socketio, numpy, requests, aiohttp; print('✓ All dependencies installed')"

# Create logs directory
mkdir -p logs

echo ""
echo "========================================"
echo "Setup complete!"
echo "========================================"
echo ""
echo "To start training:"
echo "  source venv/bin/activate"
echo "  python run.py rl --train --size 5"
echo ""
echo "For full scale ($500):"
echo "  python run.py rl --train --size 500"
echo ""
echo "To load a saved model:"
echo "  python run.py rl --load rl_model --size 100"
echo ""
echo "Available strategies: rl, momentum, mean_revert, random"
echo ""
