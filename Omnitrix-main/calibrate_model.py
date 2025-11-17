"""
Fast calibration and model adaptation script.

This script handles inter-session variability by:
1. Loading the pre-trained base model
2. Collecting quick calibration data (3-5 seconds per gesture)
3. Fine-tuning the last layers of the model on calibration data
4. Saving the adapted model for real-time prediction

The key insight: Instead of retraining from scratch, we only fine-tune
the last fully connected layers while keeping the CNN+LSTM feature extractors
mostly frozen. This adapts the model to new electrode positions in seconds.
"""

import os
import numpy as np
import pandas as pd
import pickle
import time
import re
from pathlib import Path
from typing import Tuple, Optional

import serial
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# Import model architecture
from train_base_model import (
	EMGGestureNet, EMGDataset, GESTURES, SAMPLING_RATE, 
	DEVICE, extract_time_domain_features, extract_freq_domain_features
)

# ============================================
# CONFIGURATION
# ============================================
MODEL_DIR = "models"
BASE_MODEL_PATH = os.path.join(MODEL_DIR, "base_model_best.pth")
ADAPTATION_DIR = os.path.join(MODEL_DIR, "adapted_models")
CALIBRATION_PORT = "COM5"
CALIBRATION_BAUD = 115200

# Calibration parameters
CALIBRATION_DURATION = 3  # seconds per gesture (can be 3-5 seconds)
CALIBRATION_REPETITIONS = 1  # Just 1 repetition per gesture for fast calibration
ADAPTATION_EPOCHS = 20  # Quick fine-tuning (fewer epochs)
ADAPTATION_LR = 0.0001  # Lower learning rate for fine-tuning
BATCH_SIZE = 8

print(f"🔧 Using device: {DEVICE}")


# ============================================
# SERIAL DATA COLLECTION (CALIBRATION)
# ============================================

def parse_dual_channel(line):
	"""Extract two integers from serial line."""
	nums = re.findall(r"\d+", line)
	if len(nums) >= 2:
		try:
			return int(nums[0]), int(nums[1])
		except ValueError:
			return None, None
	return None, None


def collect_calibration_data(gesture_name: str, ser: serial.Serial, 
							   duration: int = CALIBRATION_DURATION) -> Tuple[np.ndarray, np.ndarray]:
	"""
	Collect quick calibration data for a single gesture.
	
	Returns: (ch1_data, ch2_data) as numpy arrays
	"""
	print(f"\n📡 Collecting calibration data for '{gesture_name}'...")
	print(f"   Duration: {duration} seconds")
	input(f"👉 Prepare gesture. Press Enter to start...")
	
	ch1_data = []
	ch2_data = []
	
	ser.reset_input_buffer()
	start_time = time.time()
	
	while (time.time() - start_time) < duration:
		try:
			if ser.in_waiting:
				raw_line = ser.readline().decode(errors="ignore").strip()
				if not raw_line:
					continue
				ch1, ch2 = parse_dual_channel(raw_line)
				if ch1 is None or ch2 is None:
					continue
				
				ch1_data.append(ch1)
				ch2_data.append(ch2)
			
			time.sleep(0.001)
		
		except Exception as e:
			print(f"⚠️ Error reading serial: {e}")
			continue
	
	ch1_data = np.array(ch1_data)
	ch2_data = np.array(ch2_data)
	
	print(f"✅ Collected {len(ch1_data)} samples ({len(ch1_data) / SAMPLING_RATE:.2f}s actual)")
	
	return ch1_data, ch2_data


def collect_all_calibration_data(user_id: str = "default", port: str = CALIBRATION_PORT) -> dict:
	"""
	Collect quick calibration data for all gestures.
	
	Returns: dict with gesture -> (ch1, ch2) arrays
	"""
	print("=" * 60)
	print("CALIBRATION MODE - Quick gesture recording")
	print("=" * 60)
	print(f"📊 Quick calibration: {CALIBRATION_DURATION}s per gesture")
	print(f"   Total time: ~{len(GESTURES) * CALIBRATION_DURATION}s\n")
	
	try:
		ser = serial.Serial(port, CALIBRATION_BAUD, timeout=0.1)
		time.sleep(1)
		print(f"✅ Connected to {port} at {CALIBRATION_BAUD} baud\n")
	except Exception as e:
		print(f"❌ Could not open serial port: {e}")
		return {}
	
	calibration_data = {}
	
	try:
		for gesture in GESTURES:
			ch1, ch2 = collect_calibration_data(gesture, ser, duration=CALIBRATION_DURATION)
			calibration_data[gesture] = (ch1, ch2)
	
	finally:
		ser.close()
	
	print("\n" + "=" * 60)
	print("✅ Calibration data collection complete!")
	print("=" * 60)
	
	return calibration_data


# ============================================
# DATA PREPROCESSING FOR ADAPTATION
# ============================================

def preprocess_calibration_data(calibration_data: dict) -> Tuple[np.ndarray, np.ndarray]:
	"""
	Preprocess calibration data and create training dataset for adaptation.
	
	Returns: (X, y) arrays ready for training
	"""
	all_X = []
	all_y = []
	
	gesture_to_idx = {g: i for i, g in enumerate(GESTURES)}
	
	for gesture, (ch1, ch2) in calibration_data.items():
		gesture_idx = gesture_to_idx[gesture]
		
		# Normalize per-channel
		ch1_norm = (ch1 - np.mean(ch1)) / (np.std(ch1) + 1e-8)
		ch2_norm = (ch2 - np.mean(ch2)) / (np.std(ch2) + 1e-8)
		
		# Pad or trim to standard length (600 samples for 3 seconds at 200Hz)
		standard_length = SAMPLING_RATE * CALIBRATION_DURATION
		if len(ch1_norm) < standard_length:
			ch1_norm = np.pad(ch1_norm, (0, standard_length - len(ch1_norm)), mode='edge')
			ch2_norm = np.pad(ch2_norm, (0, standard_length - len(ch2_norm)), mode='edge')
		else:
			ch1_norm = ch1_norm[:standard_length]
			ch2_norm = ch2_norm[:standard_length]
		
		# Stack channels
		X_rep = np.vstack([ch1_norm, ch2_norm])  # (2, 600)
		
		all_X.append(X_rep)
		all_y.append(gesture_idx)
	
	X = np.array(all_X)
	y = np.array(all_y)
	
	print(f"\n✅ Calibration data preprocessed: {len(X)} samples")
	
	return X, y


# ============================================
# ADAPTATION TRAINING
# ============================================

def adapt_model(model: EMGGestureNet, calibration_loader: DataLoader, 
				 adaptation_epochs: int = ADAPTATION_EPOCHS) -> float:
	"""
	Fine-tune the model on calibration data.
	
	Strategy:
	- Freeze CNN and LSTM layers (feature extractors)
	- Only train the final fully connected layers
	- This allows quick adaptation to new electrode positions
	"""
	# Freeze feature extraction layers
	for name, param in model.named_parameters():
		if 'fc' not in name:  # Only unfreeze FC layers
			param.requires_grad = False
	
	print(f"\n🧊 Freezing feature extraction layers (CNN + LSTM)")
	print(f"🔥 Training only: FC layers ({sum(p.numel() for p in model.parameters() if p.requires_grad):,} params)")
	
	criterion = nn.CrossEntropyLoss()
	optimizer = optim.Adam(
		[p for p in model.parameters() if p.requires_grad],
		lr=ADAPTATION_LR
	)
	
	best_acc = 0
	
	for epoch in range(adaptation_epochs):
		model.train()
		train_loss = 0
		correct = 0
		total = 0
		
		for X, y in calibration_loader:
			X, y = X.to(DEVICE), y.to(DEVICE)
			
			optimizer.zero_grad()
			outputs = model(X)
			loss = criterion(outputs, y)
			loss.backward()
			optimizer.step()
			
			train_loss += loss.item()
			_, predicted = torch.max(outputs, 1)
			correct += (predicted == y).sum().item()
			total += y.size(0)
		
		train_loss /= len(calibration_loader)
		train_acc = 100 * correct / total
		
		if (epoch + 1) % 5 == 0:
			print(f"   Epoch [{epoch+1}/{adaptation_epochs}] Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
		
		best_acc = max(best_acc, train_acc)
	
	return best_acc


# ============================================
# MODEL MANAGEMENT
# ============================================

def load_base_model() -> EMGGestureNet:
	"""Load the pre-trained base model."""
	model = EMGGestureNet(num_gestures=len(GESTURES)).to(DEVICE)
	
	if not os.path.exists(BASE_MODEL_PATH):
		raise FileNotFoundError(
			f"Base model not found at {BASE_MODEL_PATH}\n"
			f"Please run: python train_base_model.py"
		)
	
	model.load_state_dict(torch.load(BASE_MODEL_PATH, map_location=DEVICE))
	print(f"✅ Loaded base model from: {BASE_MODEL_PATH}")
	
	return model


def save_adapted_model(model: EMGGestureNet, user_id: str = "default"):
	"""Save the adapted model for later use in real-time prediction."""
	os.makedirs(ADAPTATION_DIR, exist_ok=True)
	
	adapted_path = os.path.join(ADAPTATION_DIR, f"{user_id}_adapted_model.pth")
	torch.save(model.state_dict(), adapted_path)
	print(f"💾 Adapted model saved to: {adapted_path}")
	
	return adapted_path


# ============================================
# MAIN ADAPTATION WORKFLOW
# ============================================

def main():
	print("\n" + "=" * 60)
	print("FAST CALIBRATION & MODEL ADAPTATION")
	print("=" * 60)
	
	# Create directories
	os.makedirs(MODEL_DIR, exist_ok=True)
	os.makedirs(ADAPTATION_DIR, exist_ok=True)
	
	# Load base model
	print("\n🧠 Loading base model...")
	model = load_base_model()
	
	# Collect calibration data
	print("\n📊 Starting calibration data collection...")
	calibration_data = collect_all_calibration_data(user_id="session_1")
	
	if not calibration_data:
		print("❌ No calibration data collected")
		return
	
	# Preprocess calibration data
	X_calib, y_calib = preprocess_calibration_data(calibration_data)
	
	# Create dataloader
	calib_dataset = EMGDataset(X_calib, y_calib)
	calib_loader = DataLoader(calib_dataset, batch_size=BATCH_SIZE, shuffle=True)
	
	# Adapt model
	print("\n🚀 Adapting model to user...")
	adapt_acc = adapt_model(model, calib_loader, adaptation_epochs=ADAPTATION_EPOCHS)
	
	# Save adapted model
	print(f"\n✅ Adaptation complete! (Calibration accuracy: {adapt_acc:.2f}%)")
	save_adapted_model(model, user_id="session_1")
	
	print("\n" + "=" * 60)
	print("✅ Ready for real-time prediction!")
	print("   Run: python predict_realtime.py")
	print("=" * 60)


if __name__ == "__main__":
	main()
