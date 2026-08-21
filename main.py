"""Panorama-Perspective Converter
Main entry point for the application.
"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui import run_gui

if __name__ == "__main__":
    run_gui()
