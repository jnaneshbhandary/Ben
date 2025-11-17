"""
Real-time gesture prediction using adapted EMG model.

This script:
1. Loads the adapted model
2. Connects to EMG sensor via serial
3. Processes incoming EMG data in real-time
4. Predicts gestures and displays results
5. Handles streaming data with buffering and windowing
"""

import os
import re
import time
import serial
import numpy as np
import pickle
from collections import deque
from typing import Tuple, Optional

import torch
import torch.nn as nn

# Import model architecture
from train_base_model import EMGGestureNet, GESTURES, SAMPLING_RATE, DEVICE

# ============================================
# CONFIGURATION
# ============================================
MODEL_DIR = "models"
ADAPTED_MODELS_DIR = os.path.join(MODEL_DIR, "adapted_models")
DEFAULT_MODEL = "session_1_adapted_model.pth"

# Serial connection
SENSOR_PORT = "COM5"
SENSOR_BAUD = 115200

# Real-time processing
WINDOW_SIZE = int(SAMPLING_RATE * 0.5)  # 0.5 second window
WINDOW_STRIDE = int(SAMPLING_RATE * 0.25)  # 0.25 second stride (4x overlap)
CONFIDENCE_THRESHOLD = 0.6  # Min confidence for prediction

print(f"🔧 Using device: {DEVICE}")


# ============================================
# HELPERS
# ============================================

def parse_dual_channel(line: str) -> Tuple[Optional[int], Optional[int]]:
	"""Extract two integers from serial line."""
	nums = re.findall(r"\d+", line)
	if len(nums) >= 2:
		try:
			return int(nums[0]), int(nums[1])
		except ValueError:
			return None, None
	return None, None


def load_model(model_path: str) -> EMGGestureNet:
	"""Load the adapted model."""
	model = EMGGestureNet(num_gestures=len(GESTURES)).to(DEVICE)
	
	if not os.path.exists(model_path):
		raise FileNotFoundError(f"Model not found: {model_path}")
	
	model.load_state_dict(torch.load(model_path, map_location=DEVICE))
	model.eval()
	
	print(f"✅ Loaded model: {model_path}")
	return model


def normalize_channels(ch1: np.ndarray, ch2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
	"""Normalize EMG channels independently."""
	ch1_norm = (ch1 - np.mean(ch1)) / (np.std(ch1) + 1e-8)
	ch2_norm = (ch2 - np.mean(ch2)) / (np.std(ch2) + 1e-8)
	return ch1_norm, ch2_norm


def predict_gesture(model: EMGGestureNet, ch1: np.ndarray, ch2: np.ndarray) -> Tuple[str, float]:
	"""
	Predict gesture from EMG window.
	
	Returns: (gesture_name, confidence)
	"""
	# Normalize
	ch1_norm, ch2_norm = normalize_channels(ch1, ch2)
	
	# Stack channels
	X = np.vstack([ch1_norm, ch2_norm])  # (2, window_size)
	X = torch.from_numpy(X).float().unsqueeze(0).to(DEVICE)  # (1, 2, window_size)
	
	with torch.no_grad():
		outputs = model(X)
		probs = torch.softmax(outputs, dim=1)
		confidence, pred_idx = torch.max(probs, 1)
	
	pred_gesture = GESTURES[pred_idx.item()]
	confidence = confidence.item()
	
	return pred_gesture, confidence


# ============================================
# REAL-TIME PREDICTION ENGINE
# ============================================

class EMGPredictor:
	"""Real-time EMG gesture predictor."""
	
	def __init__(self, model_path: str, port: str = SENSOR_PORT, baud: int = SENSOR_BAUD):
		self.model = load_model(model_path)
		self.port = port
		self.baud = baud
		self.ser = None
		
		# Buffers for streaming data
		self.ch1_buffer = deque(maxlen=WINDOW_SIZE)
		self.ch2_buffer = deque(maxlen=WINDOW_SIZE)
		
		# Prediction history for smoothing
		self.pred_history = deque(maxlen=5)
		self.gesture_gesture_map = {g: i for i, g in enumerate(GESTURES)}
	
	def connect(self):
		"""Connect to EMG sensor."""
		try:
			self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
			time.sleep(1)
			print(f"✅ Connected to {self.port} at {self.baud} baud")
			return True
		except Exception as e:
			print(f"❌ Could not connect to {self.port}: {e}")
			return False
	
	def disconnect(self):
		"""Disconnect from sensor."""
		if self.ser:
			self.ser.close()
			print("Disconnected from sensor")
	
	def process_frame(self) -> bool:
		"""
		Process one frame of data from serial.
		
		Returns: True if a complete window is ready for prediction
		"""
		try:
			if self.ser.in_waiting:
				raw_line = self.ser.readline().decode(errors="ignore").strip()
				if not raw_line:
					return False
				
				ch1, ch2 = parse_dual_channel(raw_line)
				if ch1 is None or ch2 is None:
					return False
				
				# Add to buffers
				self.ch1_buffer.append(ch1)
				self.ch2_buffer.append(ch2)
				
				# Check if we have enough data for a prediction
				return len(self.ch1_buffer) == WINDOW_SIZE
			
			return False
		
		except Exception as e:
			print(f"⚠️ Error: {e}")
			return False
	
	def predict(self) -> Tuple[str, float]:
		"""Get prediction from current buffer."""
		if len(self.ch1_buffer) < WINDOW_SIZE:
			return "waiting", 0.0
		
		ch1 = np.array(self.ch1_buffer)
		ch2 = np.array(self.ch2_buffer)
		
		gesture, confidence = predict_gesture(self.model, ch1, ch2)
		
		# Add to history for smoothing
		self.pred_history.append((gesture, confidence))
		
		return gesture, confidence
	
	def get_smoothed_prediction(self) -> Tuple[str, float]:
		"""Get smoothed prediction from history (majority vote + avg confidence)."""
		if not self.pred_history:
			return "waiting", 0.0
		
		# Majority vote on gesture
		gesture_votes = {}
		for gesture, conf in self.pred_history:
			gesture_votes[gesture] = gesture_votes.get(gesture, 0) + 1
		
		best_gesture = max(gesture_votes, key=gesture_votes.get)
		best_count = gesture_votes[best_gesture]
		
		# Average confidence for best gesture
		confs = [conf for g, conf in self.pred_history if g == best_gesture]
		avg_conf = np.mean(confs)
		
		return best_gesture, avg_conf
	
	def run(self, duration: Optional[float] = None, verbose: bool = True):
		"""
		Run continuous prediction.
		
		Args:
			duration: Run for N seconds (None = infinite)
			verbose: Print predictions
		"""
		if not self.connect():
			return
		
		try:
			print("\n" + "=" * 60)
			print("🎯 REAL-TIME GESTURE PREDICTION")
			print("=" * 60)
			print(f"Window size: {WINDOW_SIZE} samples ({WINDOW_SIZE/SAMPLING_RATE:.2f}s)")
			print(f"Stride: {WINDOW_STRIDE} samples ({WINDOW_STRIDE/SAMPLING_RATE:.2f}s)")
			print("Press Ctrl+C to stop\n")
			
			start_time = time.time()
			frame_count = 0
			last_pred_time = 0
			
			while True:
				# Check duration
				if duration and (time.time() - start_time) > duration:
					print("\n⏱️ Duration reached, stopping...")
					break
				
				# Process incoming data
				ready = self.process_frame()
				
				# Make prediction at stride intervals
				if ready and (time.time() - last_pred_time) >= (WINDOW_STRIDE / SAMPLING_RATE):
					gesture, confidence = self.predict()
					
					if confidence >= CONFIDENCE_THRESHOLD:
						if verbose:
							elapsed = time.time() - start_time
							print(f"[{elapsed:.1f}s] {gesture.upper():15s} ({confidence:.1%})")
					
					# Slide window by stride
					for _ in range(WINDOW_STRIDE):
						if self.ser.in_waiting:
							raw_line = self.ser.readline().decode(errors="ignore").strip()
							ch1, ch2 = parse_dual_channel(raw_line)
							if ch1 is not None and ch2 is not None:
								self.ch1_buffer.append(ch1)
								self.ch2_buffer.append(ch2)
					
					last_pred_time = time.time()
					frame_count += 1
				
				time.sleep(0.001)
		
		except KeyboardInterrupt:
			print("\n\n⏹️ Stopped by user")
		
		finally:
			self.disconnect()
			print("=" * 60)


# ============================================
# MAIN
# ============================================

def main():
	print("\n" + "=" * 60)
	print("EMG GESTURE RECOGNITION - REAL-TIME PREDICTION")
	print("=" * 60)
	
	# Find adapted model
	model_path = os.path.join(ADAPTED_MODELS_DIR, DEFAULT_MODEL)
	
	if not os.path.exists(model_path):
		print(f"\n❌ Model not found: {model_path}")
		print("\nAvailable models:")
		if os.path.exists(ADAPTED_MODELS_DIR):
			for f in os.listdir(ADAPTED_MODELS_DIR):
				print(f"  - {f}")
		print("\nPlease run: python calibrate_model.py")
		return
	
	# Create predictor
	predictor = EMGPredictor(model_path, port=SENSOR_PORT)
	
	# Run continuous prediction
	predictor.run(duration=None, verbose=True)


if __name__ == "__main__":
	main()
