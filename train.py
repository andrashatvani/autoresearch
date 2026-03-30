"""
Compatibility entrypoint for the Apple Silicon rewrite.

Usage:
    uv run train.py
"""

from train_mlx import main


if __name__ == "__main__":
    main()
