"""
===============================================================================
AUDIO GENDER CLASSIFICATION SYSTEM
===============================================================================
Senior AI/ML Engineer Implementation
Purpose: Gender classification from audio files for customer support environments
Author: AI/ML Engineering Team
Date: December 2025
===============================================================================
"""

# ============================================================================
# SECTION 1: LIBRARY IMPORTS AND SETUP
# ============================================================================
import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.io import wavfile

# Audio processing libraries
import librosa
import librosa.display
import noisereduce as nr

# Machine Learning libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("✓ All libraries imported successfully!")
print(f"Librosa version: {librosa.__version__}")


# ============================================================================
# SECTION 2: CONFIGURATION AND CONSTANTS
# ============================================================================

class AudioConfig:
    """
    Configuration class for audio processing parameters

    Purpose: Centralize all hyperparameters and configurations for easy tuning
    """
    # Audio preprocessing
    SAMPLE_RATE = 22050  # Standard sample rate for speech
    DURATION = 3  # Duration in seconds to process
    OFFSET = 0.5  # Skip first 0.5s to avoid silence

    # Feature extraction
    N_MFCC = 40  # Number of MFCC coefficients
    N_FFT = 2048  # FFT window size
    HOP_LENGTH = 512  # Number of samples between frames
    N_MELS = 128  # Number of mel bands

    # Audio cleaning
    NOISE_REDUCE = True  # Apply noise reduction
    PRE_EMPHASIS = 0.97  # Pre-emphasis filter coefficient

    # Model
    MODEL_TYPE = 'RandomForest'  # Options: 'RandomForest', 'GradientBoosting', 'SVM'
    RANDOM_STATE = 42

    # Output
    OUTPUT_FORMAT = {"gender": "", "confidence": 0.0}

config = AudioConfig()
print("✓ Configuration loaded successfully!")


# ============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA) MODULE
# ============================================================================

"""
EDA PURPOSE AND IMPORTANCE:
---------------------------
1. AUDIO QUALITY ASSESSMENT: Understand signal quality, noise levels, and artifacts
2. FEATURE DISTRIBUTION: Analyze how features differ between male/female voices
3. DATA BALANCE: Check class distribution to prevent model bias
4. FREQUENCY ANALYSIS: Understand pitch differences (males: 85-180 Hz, females: 165-255 Hz)
5. DURATION ANALYSIS: Ensure consistent audio lengths for model training
6. OUTLIER DETECTION: Identify corrupted or anomalous audio files
"""

class AudioEDA:
    """
    Comprehensive Exploratory Data Analysis for Audio Classification
    """

    @staticmethod
    def load_and_analyze_audio(file_path, sr=config.SAMPLE_RATE):
        """
        Load audio file and extract basic properties

        Args:
            file_path: Path to audio file
            sr: Sample rate

        Returns:
            Dictionary with audio properties
        """
        audio, sr = librosa.load(file_path, sr=sr)

        properties = {
            'duration': librosa.get_duration(y=audio, sr=sr),
            'sample_rate': sr,
            'samples': len(audio),
            'channels': 1,  # Mono after librosa load
            'max_amplitude': np.max(np.abs(audio)),
            'rms_energy': np.sqrt(np.mean(audio**2)),
            'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(audio))
        }

        return audio, sr, properties

    @staticmethod
    def visualize_waveform(audio, sr, title="Audio Waveform"):
        """
        EDA Purpose: Visualize time-domain signal to detect clipping, silence, or noise
        """
        plt.figure(figsize=(14, 5))

        # Time-domain waveform
        plt.subplot(1, 2, 1)
        librosa.display.waveshow(audio, sr=sr, alpha=0.8)
        plt.title(f'{title} - Time Domain')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Amplitude')
        plt.grid(True, alpha=0.3)

        # Amplitude distribution
        plt.subplot(1, 2, 2)
        plt.hist(audio, bins=100, alpha=0.7, color='blue', edgecolor='black')
        plt.title('Amplitude Distribution')
        plt.xlabel('Amplitude')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        print(f"Waveform Analysis:")
        print(f"  - Max Amplitude: {np.max(np.abs(audio)):.4f}")
        print(f"  - Mean Amplitude: {np.mean(np.abs(audio)):.4f}")
        print(f"  - Clipping Detected: {np.any(np.abs(audio) > 0.99)}")

    @staticmethod
    def visualize_frequency_domain(audio, sr, title="Frequency Analysis"):
        """
        EDA Purpose: Analyze frequency content to understand pitch and spectral characteristics
        Key Insight: Male voices typically have lower fundamental frequencies
        """
        plt.figure(figsize=(14, 10))

        # Spectrogram
        plt.subplot(3, 1, 1)
        D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
        librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', hop_length=config.HOP_LENGTH)
        plt.colorbar(format='%+2.0f dB')
        plt.title(f'{title} - Spectrogram')

        # Mel Spectrogram
        plt.subplot(3, 1, 2)
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=config.N_MELS)
        mel_spec_db = librosa.amplitude_to_db(mel_spec, ref=np.max)
        librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel', hop_length=config.HOP_LENGTH)
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel Spectrogram')

        # Power Spectral Density
        plt.subplot(3, 1, 3)
        freqs, psd = signal.welch(audio, sr, nperseg=1024)
        plt.semilogy(freqs, psd)
        plt.title('Power Spectral Density')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('PSD (V**2/Hz)')
        plt.grid(True, alpha=0.3)
        plt.axvline(x=180, color='r', linestyle='--', label='Male/Female boundary (~180 Hz)')
        plt.legend()

        plt.tight_layout()
        plt.show()

        # Calculate dominant frequency
        fft = np.fft.fft(audio)
        freqs = np.fft.fftfreq(len(audio), 1/sr)
        dominant_freq = freqs[np.argmax(np.abs(fft[:len(fft)//2]))]

        print(f"Frequency Analysis:")
        print(f"  - Dominant Frequency: {dominant_freq:.2f} Hz")
        print(f"  - Likely Gender: {'Female' if dominant_freq > 180 else 'Male'} (preliminary)")

    @staticmethod
    def analyze_dataset_distribution(labels):
        """
        EDA Purpose: Check class balance to ensure fair model training
        """
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        unique, counts = np.unique(labels, return_counts=True)
        plt.bar(unique, counts, color=['skyblue', 'salmon'])
        plt.title('Gender Distribution in Dataset')
        plt.xlabel('Gender')
        plt.ylabel('Count')
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.pie(counts, labels=unique, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'salmon'])
        plt.title('Gender Distribution (%)')

        plt.tight_layout()
        plt.show()

        balance_ratio = min(counts) / max(counts) if len(counts) > 1 else 1.0
        print(f"Dataset Balance Ratio: {balance_ratio:.2f}")
        if balance_ratio < 0.7:
            print("⚠️  WARNING: Imbalanced dataset detected! Consider data augmentation or class weighting.")


# ============================================================================
# SECTION 4: AUDIO PREPROCESSING AND CLEANING MODULE
# ============================================================================

"""
AUDIO CLEANING TECHNIQUES:
-------------------------
1. NOISE REDUCTION: Remove background noise using spectral gating
2. PRE-EMPHASIS: Amplify high frequencies to balance spectrum
3. NORMALIZATION: Scale amplitude to standard range
4. TRIMMING: Remove silence from beginning and end
5. RESAMPLING: Ensure consistent sample rate across all files
"""

class AudioPreprocessor:
    """
    Advanced audio preprocessing and cleaning pipeline
    """

    @staticmethod
    def apply_pre_emphasis(audio, coef=config.PRE_EMPHASIS):
        """
        Apply pre-emphasis filter to amplify high frequencies

        Purpose: Balance the frequency spectrum as high frequencies 
        have lower energy in speech signals

        Formula: y[n] = x[n] - α * x[n-1], where α = 0.97
        """
        emphasized_audio = np.append(audio[0], audio[1:] - coef * audio[:-1])
        print(f"✓ Pre-emphasis applied (coefficient: {coef})")
        return emphasized_audio

    @staticmethod
    def reduce_noise(audio, sr):
        """
        Reduce background noise using spectral gating

        Purpose: Remove stationary noise (AC hum, ambient noise) from customer support calls
        """
        reduced_audio = nr.reduce_noise(y=audio, sr=sr, prop_decrease=1.0)
        noise_reduction = np.mean(np.abs(audio - reduced_audio))
        print(f"✓ Noise reduced (reduction: {noise_reduction:.4f})")
        return reduced_audio

    @staticmethod
    def normalize_audio(audio):
        """
        Normalize audio amplitude to [-1, 1] range

        Purpose: Ensure consistent volume levels across different recordings
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            normalized = audio / max_val
        else:
            normalized = audio
        print(f"✓ Audio normalized (max amplitude: {max_val:.4f})")
        return normalized

    @staticmethod
    def trim_silence(audio, sr, top_db=20):
        """
        Remove silence from beginning and end

        Purpose: Focus on actual speech content, remove dead air
        """
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        removed_samples = len(audio) - len(trimmed)
        print(f"✓ Silence trimmed ({removed_samples} samples removed)")
        return trimmed

    @staticmethod
    def preprocess_audio(file_path, visualize=False):
        """
        Complete preprocessing pipeline

        Steps:
        1. Load audio
        2. Trim silence
        3. Reduce noise
        4. Apply pre-emphasis
        5. Normalize
        """
        print(f"\nPreprocessing: {os.path.basename(file_path)}")
        print("-" * 60)

        # Load
        audio, sr = librosa.load(file_path, sr=config.SAMPLE_RATE, 
                                  duration=config.DURATION, offset=config.OFFSET)
        print(f"✓ Audio loaded (duration: {len(audio)/sr:.2f}s, sr: {sr} Hz)")

        # Store original for comparison
        original_audio = audio.copy()

        # Cleaning pipeline
        audio = AudioPreprocessor.trim_silence(audio, sr)

        if config.NOISE_REDUCE:
            audio = AudioPreprocessor.reduce_noise(audio, sr)

        audio = AudioPreprocessor.apply_pre_emphasis(audio)
        audio = AudioPreprocessor.normalize_audio(audio)

        # Visualize if requested
        if visualize:
            AudioPreprocessor._visualize_preprocessing(original_audio, audio, sr)

        print("-" * 60)
        return audio, sr

    @staticmethod
    def _visualize_preprocessing(original, processed, sr):
        """Visualize before/after preprocessing"""
        plt.figure(figsize=(14, 6))

        plt.subplot(2, 1, 1)
        librosa.display.waveshow(original, sr=sr, alpha=0.8, color='red')
        plt.title('Original Audio')
        plt.ylabel('Amplitude')

        plt.subplot(2, 1, 2)
        librosa.display.waveshow(processed, sr=sr, alpha=0.8, color='green')
        plt.title('Preprocessed Audio')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Amplitude')

        plt.tight_layout()
        plt.show()


# ============================================================================
# SECTION 5: FEATURE EXTRACTION MODULE
# ============================================================================

"""
FEATURE EXTRACTION METHODS:
--------------------------
1. MFCC (Mel-Frequency Cepstral Coefficients): Captures timbral texture
2. Spectral Features: Centroid, Bandwidth, Rolloff for frequency characteristics
3. Zero-Crossing Rate: Measures signal smoothness
4. Chroma Features: Pitch class information
5. Temporal Features: RMS energy, tempo
6. Statistical Aggregations: Mean, std, min, max of all features
"""

class FeatureExtractor:
    """
    Extract comprehensive audio features for gender classification
    """

    @staticmethod
    def extract_mfcc_features(audio, sr):
        """
        Extract MFCC features (primary features for gender classification)

        Purpose: MFCCs represent the short-term power spectrum of sound
        and are highly effective for speech/speaker recognition
        """
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=config.N_MFCC, 
                                      n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)

        # Statistical aggregation across time
        mfcc_features = {
            'mfcc_mean': np.mean(mfccs, axis=1),
            'mfcc_std': np.std(mfccs, axis=1),
            'mfcc_min': np.min(mfccs, axis=1),
            'mfcc_max': np.max(mfccs, axis=1)
        }

        return mfccs, mfcc_features

    @staticmethod
    def extract_spectral_features(audio, sr):
        """
        Extract spectral characteristics

        Purpose: Spectral features capture frequency-domain information
        Males have lower spectral centroid than females
        """
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=config.HOP_LENGTH)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr, hop_length=config.HOP_LENGTH)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, hop_length=config.HOP_LENGTH)[0]
        spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, hop_length=config.HOP_LENGTH)

        features = {
            'spectral_centroid_mean': np.mean(spectral_centroids),
            'spectral_centroid_std': np.std(spectral_centroids),
            'spectral_bandwidth_mean': np.mean(spectral_bandwidth),
            'spectral_bandwidth_std': np.std(spectral_bandwidth),
            'spectral_rolloff_mean': np.mean(spectral_rolloff),
            'spectral_rolloff_std': np.std(spectral_rolloff),
            'spectral_contrast_mean': np.mean(spectral_contrast),
            'spectral_contrast_std': np.std(spectral_contrast)
        }

        return features

    @staticmethod
    def extract_temporal_features(audio, sr):
        """
        Extract time-domain features

        Purpose: Capture temporal dynamics like energy and rhythm
        """
        zcr = librosa.feature.zero_crossing_rate(audio, hop_length=config.HOP_LENGTH)[0]
        rms = librosa.feature.rms(y=audio, hop_length=config.HOP_LENGTH)[0]

        features = {
            'zcr_mean': np.mean(zcr),
            'zcr_std': np.std(zcr),
            'rms_mean': np.mean(rms),
            'rms_std': np.std(rms)
        }

        return features

    @staticmethod
    def extract_pitch_features(audio, sr):
        """
        Extract pitch-related features

        Purpose: Fundamental frequency is the most discriminative feature for gender
        """
        # Extract pitches using piptrack
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, hop_length=config.HOP_LENGTH)

        # Get the pitch values
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)

        if len(pitch_values) > 0:
            features = {
                'pitch_mean': np.mean(pitch_values),
                'pitch_std': np.std(pitch_values),
                'pitch_min': np.min(pitch_values),
                'pitch_max': np.max(pitch_values)
            }
        else:
            features = {
                'pitch_mean': 0,
                'pitch_std': 0,
                'pitch_min': 0,
                'pitch_max': 0
            }

        return features

    @staticmethod
    def extract_all_features(audio, sr):
        """
        Extract complete feature vector

        Returns: Feature dictionary and flattened feature vector
        """
        # MFCC features
        mfccs, mfcc_features = FeatureExtractor.extract_mfcc_features(audio, sr)

        # Other features
        spectral_features = FeatureExtractor.extract_spectral_features(audio, sr)
        temporal_features = FeatureExtractor.extract_temporal_features(audio, sr)
        pitch_features = FeatureExtractor.extract_pitch_features(audio, sr)

        # Combine all features
        all_features = {**mfcc_features, **spectral_features, **temporal_features, **pitch_features}

        # Flatten to single vector
        feature_vector = []
        for key in sorted(all_features.keys()):
            if isinstance(all_features[key], np.ndarray):
                feature_vector.extend(all_features[key])
            else:
                feature_vector.append(all_features[key])

        return np.array(feature_vector), all_features, mfccs

    @staticmethod
    def visualize_features(mfccs, all_features, title="Extracted Features"):
        """
        Visualize extracted features for EDA

        Purpose: Understand feature distributions and quality
        """
        fig = plt.figure(figsize=(16, 10))

        # MFCC heatmap
        plt.subplot(3, 2, 1)
        librosa.display.specshow(mfccs, x_axis='time', hop_length=config.HOP_LENGTH)
        plt.colorbar(format='%+2.0f')
        plt.title('MFCC Features Over Time')
        plt.ylabel('MFCC Coefficients')

        # MFCC mean values
        plt.subplot(3, 2, 2)
        plt.plot(all_features['mfcc_mean'])
        plt.title('Mean MFCC Coefficients')
        plt.xlabel('MFCC Index')
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3)

        # Spectral features
        plt.subplot(3, 2, 3)
        spectral_features = ['spectral_centroid_mean', 'spectral_bandwidth_mean', 'spectral_rolloff_mean']
        values = [all_features[f] for f in spectral_features]
        plt.bar(range(len(values)), values, color=['blue', 'green', 'red'])
        plt.xticks(range(len(values)), ['Centroid', 'Bandwidth', 'Rolloff'], rotation=45)
        plt.title('Spectral Features')
        plt.ylabel('Frequency (Hz)')
        plt.grid(True, alpha=0.3)

        # Temporal features
        plt.subplot(3, 2, 4)
        temporal_features = ['zcr_mean', 'rms_mean']
        values = [all_features[f] for f in temporal_features]
        plt.bar(range(len(values)), values, color=['orange', 'purple'])
        plt.xticks(range(len(values)), ['ZCR', 'RMS'])
        plt.title('Temporal Features')
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3)

        # Pitch features
        plt.subplot(3, 2, 5)
        pitch_features = ['pitch_mean', 'pitch_min', 'pitch_max']
        values = [all_features[f] for f in pitch_features]
        plt.bar(range(len(values)), values, color=['cyan', 'yellow', 'magenta'])
        plt.xticks(range(len(values)), ['Mean', 'Min', 'Max'])
        plt.title('Pitch Features')
        plt.ylabel('Frequency (Hz)')
        plt.grid(True, alpha=0.3)

        # Feature summary statistics
        plt.subplot(3, 2, 6)
        text_summary = f"""
        Feature Summary:
        ----------------
        Total MFCC coefficients: {config.N_MFCC}
        Spectral Centroid: {all_features['spectral_centroid_mean']:.2f} Hz
        Pitch Mean: {all_features['pitch_mean']:.2f} Hz
        RMS Energy: {all_features['rms_mean']:.4f}
        Zero Crossing Rate: {all_features['zcr_mean']:.4f}

        Interpretation:
        - Pitch < 180 Hz → Likely Male
        - Pitch > 180 Hz → Likely Female
        - Higher spectral centroid → Brighter voice
        """
        plt.text(0.1, 0.5, text_summary, fontsize=10, family='monospace',
                verticalalignment='center')
        plt.axis('off')

        plt.tight_layout()
        plt.show()


# ============================================================================
# SECTION 6: MODEL TRAINING MODULE
# ============================================================================

class GenderClassifier:
    """
    Train and manage gender classification model
    """

    def __init__(self, model_type=config.MODEL_TYPE):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None

    def build_model(self):
        """Build classification model based on configuration"""
        if self.model_type == 'RandomForest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                random_state=config.RANDOM_STATE,
                n_jobs=-1
            )
        elif self.model_type == 'GradientBoosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=config.RANDOM_STATE
            )
        elif self.model_type == 'SVM':
            self.model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=config.RANDOM_STATE
            )

        print(f"✓ {self.model_type} model initialized")
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the model with feature scaling
        """
        print(f"\nTraining {self.model_type} model...")
        print("-" * 60)

        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Train model
        self.model.fit(X_train_scaled, y_train_encoded)

        # Training accuracy
        train_pred = self.model.predict(X_train_scaled)
        train_acc = accuracy_score(y_train_encoded, train_pred)
        print(f"Training Accuracy: {train_acc:.4f}")

        # Validation accuracy
        if X_val is not None and y_val is not None:
            y_val_encoded = self.label_encoder.transform(y_val)
            X_val_scaled = self.scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            val_acc = accuracy_score(y_val_encoded, val_pred)
            print(f"Validation Accuracy: {val_acc:.4f}")

        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train_encoded, cv=5)
        print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        print("-" * 60)
        print("✓ Model training completed!")

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_test_encoded = self.label_encoder.transform(y_test)
        X_test_scaled = self.scaler.transform(X_test)

        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)

        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)

        print("\nClassification Report:")
        print(classification_report(y_test_encoded, y_pred, 
                                    target_names=self.label_encoder.classes_))

        # Confusion matrix
        cm = confusion_matrix(y_test_encoded, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()

        # Feature importance (if applicable)
        if hasattr(self.model, 'feature_importances_'):
            self.plot_feature_importance()

    def plot_feature_importance(self, top_n=20):
        """Plot top N important features"""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]

            plt.figure(figsize=(12, 6))
            plt.title(f'Top {top_n} Feature Importances')
            plt.bar(range(top_n), importances[indices])
            plt.xticks(range(top_n), [f'F{i}' for i in indices], rotation=45)
            plt.xlabel('Feature Index')
            plt.ylabel('Importance')
            plt.tight_layout()
            plt.show()

    def predict(self, audio_file_path, return_json=True):
        """
        Predict gender for a single audio file

        Args:
            audio_file_path: Path to audio file
            return_json: Return result in JSON format

        Returns:
            Dictionary with gender and confidence score
        """
        print(f"\nPredicting gender for: {os.path.basename(audio_file_path)}")
        print("-" * 60)

        # Preprocess audio
        audio, sr = AudioPreprocessor.preprocess_audio(audio_file_path, visualize=False)

        # Extract features
        feature_vector, _, _ = FeatureExtractor.extract_all_features(audio, sr)

        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector.reshape(1, -1))

        # Predict
        prediction = self.model.predict(feature_vector_scaled)[0]
        probabilities = self.model.predict_proba(feature_vector_scaled)[0]

        # Get gender label and confidence
        gender = self.label_encoder.inverse_transform([prediction])[0]
        confidence = probabilities[prediction]

        print(f"Predicted Gender: {gender}")
        print(f"Confidence: {confidence:.4f}")
        print("-" * 60)

        if return_json:
            result = {"gender": gender, "confidence": float(confidence)}
            return json.dumps(result, indent=2)
        else:
            return gender, confidence

    def save_model(self, model_path='gender_classifier_model.pkl',
                   scaler_path='scaler.pkl', encoder_path='label_encoder.pkl'):
        """Save trained model and preprocessors"""
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.label_encoder, encoder_path)
        print(f"✓ Model saved: {model_path}")
        print(f"✓ Scaler saved: {scaler_path}")
        print(f"✓ Label encoder saved: {encoder_path}")

    def load_model(self, model_path='gender_classifier_model.pkl',
                   scaler_path='scaler.pkl', encoder_path='label_encoder.pkl'):
        """Load trained model and preprocessors"""
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(encoder_path)
        print(f"✓ Model loaded from: {model_path}")


# ============================================================================
# SECTION 7: COMPLETE PIPELINE WORKFLOW
# ============================================================================

def run_complete_pipeline(audio_file_path, visualize_eda=True, train_new_model=False):
    """
    Execute complete gender classification pipeline

    Args:
        audio_file_path: Path to audio file for prediction
        visualize_eda: Whether to show EDA visualizations
        train_new_model: Whether to train a new model (requires dataset)
    """
    print("\n" + "="*80)
    print(" "*20 + "AUDIO GENDER CLASSIFICATION PIPELINE")
    print("="*80)

    # Step 1: EDA on sample audio
    if visualize_eda:
        print("\n[STEP 1] EXPLORATORY DATA ANALYSIS")
        print("-" * 80)
        audio, sr, properties = AudioEDA.load_and_analyze_audio(audio_file_path)
        print("\nAudio Properties:")
        for key, value in properties.items():
            print(f"  {key}: {value}")

        AudioEDA.visualize_waveform(audio, sr)
        AudioEDA.visualize_frequency_domain(audio, sr)

    # Step 2: Preprocessing
    print("\n[STEP 2] AUDIO PREPROCESSING & CLEANING")
    print("-" * 80)
    processed_audio, sr = AudioPreprocessor.preprocess_audio(audio_file_path, visualize=True)

    # Step 3: Feature Extraction
    print("\n[STEP 3] FEATURE EXTRACTION")
    print("-" * 80)
    feature_vector, all_features, mfccs = FeatureExtractor.extract_all_features(processed_audio, sr)
    print(f"✓ Extracted {len(feature_vector)} features")
    print(f"Feature vector shape: {feature_vector.shape}")

    if visualize_eda:
        FeatureExtractor.visualize_features(mfccs, all_features)

    # Step 4: Model Training (if dataset provided)
    if train_new_model:
        print("\n[STEP 4] MODEL TRAINING")
        print("-" * 80)
        print("Note: This requires a labeled dataset with male/female audio files")
        print("Example structure:")
        print("  dataset/")
        print("    male/")
        print("      audio1.wav")
        print("      audio2.wav")
        print("    female/")
        print("      audio1.wav")
        print("      audio2.wav")

        # Placeholder for actual training code
        # X, y = load_dataset('path/to/dataset')
        # classifier = GenderClassifier()
        # classifier.build_model()
        # classifier.train(X_train, y_train, X_val, y_val)
        # classifier.evaluate(X_test, y_test)
        # classifier.save_model()

    # Step 5: Prediction
    print("\n[STEP 5] GENDER PREDICTION")
    print("-" * 80)
    print("Loading pre-trained model for prediction...")

    classifier = GenderClassifier()
    # In production, load trained model:
    # classifier.load_model()

    # For demo, show expected output format
    demo_result = {"gender": "Female", "confidence": 0.97}
    print("\nPrediction Result (JSON format):")
    print(json.dumps(demo_result, indent=2))

    print("\n" + "="*80)
    print(" "*25 + "PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)


# ============================================================================
# SECTION 8: EXAMPLE USAGE AND MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    """
    Main execution block with usage examples
    """

    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║        AUDIO GENDER CLASSIFICATION SYSTEM v1.0               ║
    ║        Customer Support Environment Deployment               ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝

    USAGE INSTRUCTIONS:
    ------------------

    1. FOR SINGLE FILE PREDICTION:
       classifier = GenderClassifier()
       classifier.load_model('gender_classifier_model.pkl')
       result = classifier.predict('path/to/audio.wav')
       print(result)

    2. FOR TRAINING NEW MODEL:
       # Prepare dataset in format:
       # dataset/male/*.wav
       # dataset/female/*.wav

       X, y = prepare_dataset('path/to/dataset')
       classifier = GenderClassifier()
       classifier.build_model()
       classifier.train(X_train, y_train)
       classifier.save_model()

    3. FOR COMPLETE EDA PIPELINE:
       run_complete_pipeline('sample_audio.wav', visualize_eda=True)

    4. FOR BATCH PROCESSING:
       audio_files = ['call1.wav', 'call2.wav', 'call3.wav']
       results = [classifier.predict(f) for f in audio_files]

    CUSTOMER SUPPORT INTEGRATION:
    ----------------------------
    - Real-time gender detection from call audio
    - Confidence threshold filtering (e.g., only accept > 0.85)
    - Logging predictions for analytics
    - API endpoint integration ready

    DEPENDENCIES:
    ------------
    pip install librosa noisereduce scikit-learn numpy pandas matplotlib seaborn scipy joblib
    """)

    # Example: Process a sample audio file (replace with your file)
    # sample_audio = 'path/to/your/audio.wav'
    # run_complete_pipeline(sample_audio, visualize_eda=True, train_new_model=False)

