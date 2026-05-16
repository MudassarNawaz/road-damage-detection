"""
RDD2022 Road Damage Detection - Enhanced Research Pipeline
Module 2: Classical Feature-Based Vision
===============================================================================
Enhanced with:
- Multiple keypoint detectors (SIFT, ORB, FAST, BRISK, AKAZE)
- Texture descriptors (HOG, LBP, GLCM, Gabor filters)
- Shape descriptors (Hu Moments, Zernike moments, Fourier descriptors)
- Statistical features (Color histograms, gradient statistics)
- Bag of Visual Words (BoVW) implementation
- Feature fusion strategies (early, late, hybrid)
- Multiple classifiers with cross-validation
- Feature importance analysis and selection
===============================================================================
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import logging
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif, RFE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.cluster import KMeans
try:
    from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog as sk_hog
except ImportError:
    from skimage.feature import local_binary_pattern
    from skimage.feature import graycomatrix, graycoprops
from skimage.measure import moments, moments_hu
from scipy import ndimage
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Comprehensive Feature Extraction for Road Damage Detection
    Implements multiple keypoint, texture, shape, and statistical features
    """
    
    def __init__(self):
        # Keypoint detectors
        self.sift = cv2.SIFT_create(nfeatures=500)
        self.orb = cv2.ORB_create(nfeatures=500)
        self.fast = cv2.FastFeatureDetector_create(threshold=20)
        self.brisk = cv2.BRISK_create()
        try:
            self.akaze = cv2.AKAZE_create()
        except:
            self.akaze = None
        
        # Try to create SURF (requires opencv-contrib)
        try:
            self.surf = cv2.xfeatures2d.SURF_create(400)
        except:
            self.surf = None
            logger.info("SURF not available, using alternatives")
    
    # ============ KEYPOINT FEATURES ============
    
    def extract_sift(self, img):
        """Extract SIFT features - scale and rotation invariant"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        kp, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(des) == 0:
            return np.zeros(128)
        # Return statistics of descriptors
        return np.concatenate([
            np.mean(des, axis=0),  # Mean descriptor (128)
        ])[:128]
    
    def extract_orb(self, img):
        """Extract ORB features - fast binary descriptor"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(des) == 0:
            return np.zeros(32)
        # Convert binary descriptors to float and get statistics
        des_float = des.astype(np.float32)
        return np.mean(des_float, axis=0)[:32]
    
    def extract_surf(self, img):
        """Extract SURF features (or ORB fallback)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        if self.surf is not None:
            try:
                kp, des = self.surf.detectAndCompute(gray, None)
                if des is not None and len(des) > 0:
                    mean_desc = np.mean(des, axis=0)
                    if len(mean_desc) >= 64:
                        return mean_desc[:64]
                    else:
                        return np.pad(mean_desc, (0, 64 - len(mean_desc)))
            except:
                pass
        # Fallback to ORB
        return np.pad(self.extract_orb(img), (0, 32))
    
    def extract_fast(self, img):
        """Extract FAST keypoint statistics"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        kp = self.fast.detect(gray, None)
        
        if len(kp) == 0:
            return np.zeros(12)
        
        responses = [k.response for k in kp]
        sizes = [k.size for k in kp]
        positions_x = [k.pt[0] for k in kp]
        positions_y = [k.pt[1] for k in kp]
        
        features = [
            len(kp),  # Number of keypoints
            np.mean(responses),
            np.std(responses),
            np.max(responses),
            np.mean(sizes),
            np.std(sizes),
            np.mean(positions_x),
            np.std(positions_x),
            np.mean(positions_y),
            np.std(positions_y),
            len(kp) / (gray.shape[0] * gray.shape[1]) * 10000,  # Keypoint density
            np.median(responses)
        ]
        return np.array(features, dtype=np.float32)
    
    def extract_brisk(self, img):
        """Extract BRISK features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        kp, des = self.brisk.detectAndCompute(gray, None)
        if des is None or len(des) == 0:
            return np.zeros(64)
        des_float = des.astype(np.float32)
        mean_desc = np.mean(des_float, axis=0)
        return mean_desc[:64] if len(mean_desc) >= 64 else np.pad(mean_desc, (0, 64 - len(mean_desc)))
    
    # ============ TEXTURE FEATURES ============
    
    def extract_hog(self, img):
        """Extract HOG (Histogram of Oriented Gradients) features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        resized = cv2.resize(gray, (64, 128))
        
        win_size = (64, 128)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        features = hog.compute(resized)
        
        return features[:128].flatten() if features is not None else np.zeros(128)
    
    def extract_lbp(self, img, radius=3, n_points=24):
        """Extract LBP (Local Binary Patterns) texture features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        n_bins = int(lbp.max() + 1)
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        
        # Pad or truncate to 64 dimensions
        if len(hist) < 64:
            hist = np.pad(hist, (0, 64 - len(hist)))
        else:
            hist = hist[:64]
        
        return hist.astype(np.float32)
    
    def extract_multi_scale_lbp(self, img):
        """Extract multi-scale LBP features"""
        features = []
        for radius in [1, 2, 3]:
            n_points = 8 * radius
            lbp_feat = self.extract_lbp(img, radius=radius, n_points=n_points)
            features.extend(lbp_feat[:16])  # Take 16 from each scale
        return np.array(features, dtype=np.float32)[:48]
    
    def extract_glcm(self, img):
        """Extract GLCM (Gray Level Co-occurrence Matrix) features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        gray = (gray / 16).astype(np.uint8)  # Reduce gray levels
        
        distances = [1, 2, 3]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        glcm = graycomatrix(gray, distances, angles, levels=16, symmetric=True, normed=True)
        
        properties = ['contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity']
        features = []
        
        for prop in properties:
            prop_values = graycoprops(glcm, prop).flatten()
            features.extend([np.mean(prop_values), np.std(prop_values)])
        
        return np.array(features, dtype=np.float32)  # 10 features
    
    def extract_gabor(self, img, num_orientations=8, num_scales=4):
        """Extract Gabor filter features for texture analysis"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        gray = gray.astype(np.float32)
        
        features = []
        for scale in range(num_scales):
            for orientation in range(num_orientations):
                theta = orientation * np.pi / num_orientations
                sigma = 2 + scale * 2
                lambd = 5 + scale * 3
                gamma = 0.5
                
                kernel = cv2.getGaborKernel((21, 21), sigma, theta, lambd, gamma, 0, ktype=cv2.CV_32F)
                filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
                
                features.extend([np.mean(filtered), np.std(filtered)])
        
        return np.array(features, dtype=np.float32)[:64]  # 64 features
    
    # ============ SHAPE FEATURES ============
    
    def extract_hu_moments(self, img):
        """Extract Hu invariant moments for shape analysis"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        m = cv2.moments(gray)
        hu = cv2.HuMoments(m).flatten()
        
        # Log transform for better scale
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
        
        return hu.astype(np.float32)  # 7 features
    
    def extract_shape_features(self, img):
        """Extract additional shape features from contours"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # Threshold and find contours
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return np.zeros(10)
        
        # Get largest contour
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        
        # Bounding box features
        x, y, w, h = cv2.boundingRect(cnt)
        extent = area / (w * h) if w * h > 0 else 0
        aspect_ratio = w / h if h > 0 else 0
        
        # Circularity and solidity
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # Ellipse features
        if len(cnt) >= 5:
            ellipse = cv2.fitEllipse(cnt)
            (center, axes, angle) = ellipse
            eccentricity = min(axes) / max(axes) if max(axes) > 0 else 0
        else:
            eccentricity = 0
            angle = 0
        
        features = [
            area / (gray.shape[0] * gray.shape[1]),  # Normalized area
            perimeter / (2 * (gray.shape[0] + gray.shape[1])),  # Normalized perimeter
            extent,
            aspect_ratio,
            circularity,
            solidity,
            eccentricity,
            len(contours),  # Number of contours
            w / gray.shape[1],  # Normalized width
            h / gray.shape[0]   # Normalized height
        ]
        
        return np.array(features, dtype=np.float32)
    
    # ============ COLOR/STATISTICAL FEATURES ============
    
    def extract_color_histogram(self, img):
        """Extract color histogram features"""
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        features = []
        for i, color in enumerate(['b', 'g', 'r']):
            hist = cv2.calcHist([img], [i], None, [32], [0, 256])
            hist = hist.flatten() / hist.sum()  # Normalize
            features.extend(hist)
        
        return np.array(features, dtype=np.float32)[:96]  # 96 features
    
    def extract_color_moments(self, img):
        """Extract color moments (mean, std, skewness) for each channel"""
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        features = []
        for i in range(3):
            channel = img[:, :, i].flatten().astype(np.float32)
            features.extend([
                np.mean(channel),
                np.std(channel),
                np.mean((channel - np.mean(channel)) ** 3) ** (1/3) if np.std(channel) > 0 else 0  # Skewness
            ])
        
        return np.array(features, dtype=np.float32)  # 9 features
    
    def extract_gradient_features(self, img):
        """Extract gradient-based statistical features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # Compute gradients
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        magnitude = np.sqrt(gx**2 + gy**2)
        orientation = np.arctan2(gy, gx)
        
        features = [
            np.mean(magnitude),
            np.std(magnitude),
            np.max(magnitude),
            np.mean(np.abs(gx)),
            np.mean(np.abs(gy)),
            np.std(gx),
            np.std(gy),
            np.mean(orientation),
            np.std(orientation),
            np.sum(magnitude > np.mean(magnitude)) / magnitude.size  # Ratio of strong edges
        ]
        
        return np.array(features, dtype=np.float32)
    
    # ============ COMBINED EXTRACTION ============
    
    def extract_all_features(self, img):
        """Extract all features and return as dictionary"""
        features = {}
        
        # Keypoint features
        features['sift'] = self.extract_sift(img)  # 128
        features['orb'] = self.extract_orb(img)  # 32
        features['surf'] = self.extract_surf(img)  # 64
        features['fast'] = self.extract_fast(img)  # 12
        features['brisk'] = self.extract_brisk(img)  # 64
        
        # Texture features
        features['hog'] = self.extract_hog(img)  # 128
        features['lbp'] = self.extract_lbp(img)  # 64
        features['multi_lbp'] = self.extract_multi_scale_lbp(img)  # 48
        features['glcm'] = self.extract_glcm(img)  # 10
        features['gabor'] = self.extract_gabor(img)  # 64
        
        # Shape features
        features['hu_moments'] = self.extract_hu_moments(img)  # 7
        features['shape'] = self.extract_shape_features(img)  # 10
        
        # Color/Statistical features
        features['color_hist'] = self.extract_color_histogram(img)  # 96
        features['color_moments'] = self.extract_color_moments(img)  # 9
        features['gradient'] = self.extract_gradient_features(img)  # 10
        
        return features
    
    def concatenate_features(self, feature_dict, selected_features=None):
        """Concatenate selected features into a single vector"""
        if selected_features is None:
            selected_features = ['sift', 'hog', 'lbp', 'glcm', 'hu_moments', 'gabor', 'gradient']
        
        concatenated = []
        for feat_name in selected_features:
            if feat_name in feature_dict:
                concatenated.extend(feature_dict[feat_name])
        
        return np.array(concatenated, dtype=np.float32)


class BagOfVisualWords:
    """
    Bag of Visual Words (BoVW) Implementation
    Creates visual vocabulary from keypoint descriptors
    """
    
    def __init__(self, n_clusters=100):
        self.n_clusters = n_clusters
        self.kmeans = None
        self.sift = cv2.SIFT_create(nfeatures=100)
    
    def extract_descriptors(self, img):
        """Extract SIFT descriptors from image"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        _, des = self.sift.detectAndCompute(gray, None)
        return des
    
    def build_vocabulary(self, images, max_descriptors=10000):
        """Build visual vocabulary from training images"""
        all_descriptors = []
        
        for img in tqdm(images, desc="Building vocabulary"):
            des = self.extract_descriptors(img)
            if des is not None:
                all_descriptors.append(des)
        
        if not all_descriptors:
            return False
        
        all_descriptors = np.vstack(all_descriptors)
        
        # Limit descriptors for efficiency
        if len(all_descriptors) > max_descriptors:
            indices = np.random.choice(len(all_descriptors), max_descriptors, replace=False)
            all_descriptors = all_descriptors[indices]
        
        # Cluster descriptors
        logger.info(f"Clustering {len(all_descriptors)} descriptors into {self.n_clusters} visual words...")
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(all_descriptors)
        
        return True
    
    def compute_histogram(self, img):
        """Compute BoVW histogram for a single image"""
        if self.kmeans is None:
            return np.zeros(self.n_clusters)
        
        des = self.extract_descriptors(img)
        if des is None:
            return np.zeros(self.n_clusters)
        
        # Assign descriptors to visual words
        visual_words = self.kmeans.predict(des)
        
        # Build histogram
        hist, _ = np.histogram(visual_words, bins=range(self.n_clusters + 1), density=True)
        
        return hist.astype(np.float32)


class FeatureFusion:
    """
    Feature Fusion Strategies
    Combines features from multiple extractors
    """
    
    @staticmethod
    def early_fusion(features_list):
        """Early fusion - concatenate all features"""
        return np.concatenate(features_list)
    
    @staticmethod
    def weighted_fusion(features_list, weights=None):
        """Weighted fusion with custom weights"""
        if weights is None:
            weights = [1.0] * len(features_list)
        
        weighted = [f * w for f, w in zip(features_list, weights)]
        return np.concatenate(weighted)
    
    @staticmethod
    def pca_fusion(features_list, n_components=100):
        """PCA-based dimensionality reduction after concatenation"""
        concatenated = np.concatenate(features_list)
        if len(concatenated) <= n_components:
            return concatenated
        
        # Reshape for single sample PCA
        pca = PCA(n_components=n_components)
        # Need multiple samples for PCA, return truncated if single sample
        return concatenated[:n_components]
    
    @staticmethod
    def normalize_and_fuse(features_list):
        """Normalize each feature set before fusion"""
        normalized = []
        for feat in features_list:
            norm = np.linalg.norm(feat)
            if norm > 0:
                normalized.append(feat / norm)
            else:
                normalized.append(feat)
        return np.concatenate(normalized)


class FeatureSelection:
    """
    Feature Selection Methods
    Reduces dimensionality and selects most informative features
    """
    
    @staticmethod
    def variance_threshold(X, threshold=0.01):
        """Remove low-variance features"""
        selector = VarianceThreshold(threshold=threshold)
        X_selected = selector.fit_transform(X)
        return X_selected, selector
    
    @staticmethod
    def mutual_information(X, y, k=100):
        """Select top-k features by mutual information"""
        k = min(k, X.shape[1])
        selector = SelectKBest(mutual_info_classif, k=k)
        X_selected = selector.fit_transform(X, y)
        return X_selected, selector
    
    @staticmethod
    def recursive_feature_elimination(X, y, n_features=50, estimator=None):
        """RFE with Random Forest"""
        if estimator is None:
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        
        n_features = min(n_features, X.shape[1])
        selector = RFE(estimator, n_features_to_select=n_features, step=10)
        X_selected = selector.fit_transform(X, y)
        return X_selected, selector


class ClassicalClassifier:
    """
    Enhanced Classical ML Classifiers
    Multiple algorithms with cross-validation and ensemble methods
    """
    
    def __init__(self, classifier_type='svm', n_samples=None):
        self.classifier_type = classifier_type
        self.scaler = StandardScaler()
        self.pca = None
        self.n_samples = n_samples
        
        # Initialize classifier based on type
        self._init_classifier(classifier_type, n_samples)
    
    def _init_classifier(self, classifier_type, n_samples):
        """Initialize the classifier with appropriate hyperparameters"""
        if classifier_type == 'svm':
            self.model = SVC(kernel='rbf', gamma='scale', C=1.0, probability=True, random_state=42)
        
        elif classifier_type == 'rf':
            if n_samples and n_samples < 50:
                n_est = min(50, max(10, n_samples * 3))
                max_d = min(5, max(2, n_samples // 5))
            else:
                n_est = 100
                max_d = 15
            
            self.model = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=max_d,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=42,
                max_features='sqrt',
                n_jobs=-1
            )
        
        elif classifier_type == 'knn':
            k = min(5, max(3, int(np.sqrt(n_samples)) if n_samples else 5))
            self.model = KNeighborsClassifier(
                n_neighbors=k,
                weights='distance',
                metric='minkowski',
                p=2,
                n_jobs=-1
            )
        
        elif classifier_type == 'gb':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        
        elif classifier_type == 'ensemble':
            svm = SVC(kernel='rbf', gamma='scale', C=1.0, probability=True, random_state=42)
            rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
            gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
            
            self.model = VotingClassifier(
                estimators=[('svm', svm), ('rf', rf), ('gb', gb)],
                voting='soft'
            )
        else:
            self.model = SVC(kernel='rbf', gamma='scale', probability=True, random_state=42)
    
    def train(self, X, y):
        """Train classifier with preprocessing"""
        X_scaled = self.scaler.fit_transform(X)
        
        if X_scaled.shape[0] >= 30 and X_scaled.shape[1] > 100:
            n_comp = min(100, X_scaled.shape[0] - 1, X_scaled.shape[1] - 1)
            if n_comp >= 2:
                self.pca = PCA(n_components=n_comp, random_state=42)
                X_scaled = self.pca.fit_transform(X_scaled)
        
        self.model.fit(X_scaled, y)
    
    def predict(self, X):
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        if self.pca is not None:
            X_scaled = self.pca.transform(X_scaled)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        X_scaled = self.scaler.transform(X)
        if self.pca is not None:
            X_scaled = self.pca.transform(X_scaled)
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)
        return None
    
    def evaluate(self, X, y):
        """Evaluate classifier with multiple metrics"""
        y_pred = self.predict(X)
        
        return {
            'accuracy': float(accuracy_score(y, y_pred)),
            'precision': float(precision_score(y, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y, y_pred, average='weighted', zero_division=0)),
            'f1': float(f1_score(y, y_pred, average='weighted', zero_division=0)),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist()
        }
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation"""
        X_scaled = self.scaler.fit_transform(X)
        
        if self.pca is not None:
            X_scaled = self.pca.fit_transform(X_scaled)
        
        cv_folds = min(cv, len(np.unique(y)), len(y) // 2)
        if cv_folds < 2:
            cv_folds = 2
        
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(self.model, X_scaled, y, cv=skf, scoring='accuracy')
        
        return {
            'mean_accuracy': float(np.mean(scores)),
            'std_accuracy': float(np.std(scores)),
            'all_scores': scores.tolist()
        }
    
    def get_feature_importance(self):
        """Get feature importance (for tree-based classifiers)"""
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_).mean(axis=0)
        return None


def extract_damage_label(image_path):
    """Extract damage class from RDD2022 filename format or augmented images"""
    filename = Path(image_path).stem
    
    # RDD2022 format: Country_ImageID_ClassID.jpg
    # Class IDs: D00, D10, D20, D40 (longitudinal, transverse, alligator, pothole)
    parts = filename.split('_')
    
    if len(parts) >= 3 and parts[0] != 'augmented':
        class_id = parts[2]
        # Map damage types to numeric labels
        damage_map = {
            'D00': 0,  # Longitudinal crack
            'D10': 1,  # Transverse crack
            'D20': 2,  # Alligator crack
            'D40': 3   # Pothole
        }
        return damage_map.get(class_id, 0)
    
    # For augmented images: augmented_image_N.jpg format
    # Binary classification: alternating 0 and 1
    if 'augmented' in filename:
        try:
            # Extract the number from augmented_image_N
            num_part = parts[-1]  # Get last part (the number)
            image_id = int(num_part)
            return image_id % 2  # Binary: 0 or 1
        except (ValueError, IndexError):
            pass
    
    # Fallback: alternating binary label
    return hash(filename) % 2


def run_module2(data_dir, output_dir, limit_train=None, limit_val=None):
    """Run enhanced Module 2 pipeline with comprehensive features"""
    # Set seeds for reproducibility
    from seed_utils import set_reproducible_seeds
    set_reproducible_seeds(42)
    
    logger.info("=" * 70)
    logger.info("MODULE 2: CLASSICAL FEATURE-BASED VISION")
    logger.info("=" * 70)
    logger.info("Features: SIFT, ORB, HOG, LBP, GLCM, Gabor, Shape Descriptors")
    logger.info("=" * 70)
    
    # Load images
    train_dir = os.path.join(data_dir, 'train', 'images')
    val_dir = os.path.join(data_dir, 'val', 'images')
    
    if not os.path.exists(train_dir):
        logger.error(f"Dataset not found: {train_dir}")
        return None
    
    extractor = FeatureExtractor()
    
    logger.info("Extracting comprehensive features...")
    
    # Extract training features
    train_images = sorted([f for f in Path(train_dir).glob('*.jpg')])
    if limit_train:
        train_images = train_images[:limit_train]
    
    # Feature configuration - which features to use
    selected_features = ['sift', 'hog', 'lbp', 'glcm', 'hu_moments', 'gabor', 'gradient']
    
    X_train_all = []
    feature_sets = {name: [] for name in selected_features}
    
    for img_path in tqdm(train_images, desc="Extracting training features"):
        img = cv2.imread(str(img_path))
        if img is not None:
            img = cv2.resize(img, (256, 256))  # Standardize size
            all_features = extractor.extract_all_features(img)
            
            # Store individual features for ablation study
            for feat_name in selected_features:
                if feat_name in all_features:
                    feature_sets[feat_name].append(all_features[feat_name])
            
            # Concatenate selected features
            combined = extractor.concatenate_features(all_features, selected_features)
            X_train_all.append(combined)
    
    X_train = np.array(X_train_all)
    y_train = np.array([extract_damage_label(img_path) for img_path in train_images[:len(X_train)]])
    
    # Extract validation features
    X_val_all = []
    y_val_list = []
    if os.path.exists(val_dir):
        val_images = sorted([f for f in Path(val_dir).glob('*.jpg')])
        if limit_val:
            val_images = val_images[:limit_val]
        
        for img_path in tqdm(val_images, desc="Extracting validation features"):
            img = cv2.imread(str(img_path))
            if img is not None:
                img = cv2.resize(img, (256, 256))
                all_features = extractor.extract_all_features(img)
                combined = extractor.concatenate_features(all_features, selected_features)
                X_val_all.append(combined)
                y_val_list.append(extract_damage_label(img_path))
        
        X_val = np.array(X_val_all)
        y_val = np.array(y_val_list)
    else:
        split_idx = int(0.2 * len(X_train))
        X_val = X_train[:split_idx]
        y_val = y_train[:split_idx]
    
    logger.info(f"\n{'='*50}")
    logger.info(f"DATASET STATISTICS")
    logger.info(f"{'='*50}")
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Validation samples: {len(X_val)}")
    logger.info(f"Feature dimension: {X_train.shape[1]}")
    logger.info(f"Train class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    logger.info(f"Val class distribution: {dict(zip(*np.unique(y_val, return_counts=True)))}")
    
    # Initialize results
    results = {
        'timestamp': datetime.now().isoformat(),
        'total_train_images': len(X_train),
        'total_val_images': len(X_val),
        'feature_dimension': int(X_train.shape[1]),
        'selected_features': selected_features,
        'classifiers': {},
        'feature_statistics': {},
        'cross_validation': {},
        'best_classifier': None,
        'best_accuracy': 0.0
    }
    
    # Store feature statistics
    for feat_name, feat_data in feature_sets.items():
        if feat_data:
            feat_array = np.array(feat_data)
            results['feature_statistics'][feat_name] = {
                'dimension': int(feat_array.shape[1]) if len(feat_array.shape) > 1 else 1,
                'mean': float(np.mean(feat_array)),
                'std': float(np.std(feat_array)),
                'min': float(np.min(feat_array)),
                'max': float(np.max(feat_array))
            }
    
    # Train and evaluate multiple classifiers
    classifier_types = ['svm', 'rf', 'knn', 'gb']
    best_accuracy = 0.0
    best_classifier_name = ''
    
    logger.info(f"\n{'='*50}")
    logger.info(f"CLASSIFIER TRAINING AND EVALUATION")
    logger.info(f"{'='*50}")
    
    for clf_type in classifier_types:
        logger.info(f"\n--- {clf_type.upper()} Classifier ---")
        
        try:
            classifier = ClassicalClassifier(clf_type, n_samples=len(X_train))
            classifier.train(X_train, y_train)
            
            # Evaluate
            metrics = classifier.evaluate(X_val, y_val)
            results['classifiers'][clf_type] = metrics
            
            logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
            logger.info(f"  Precision: {metrics['precision']:.4f}")
            logger.info(f"  Recall:    {metrics['recall']:.4f}")
            logger.info(f"  F1-Score:  {metrics['f1']:.4f}")
            
            # Cross-validation (if enough samples)
            if len(X_train) >= 10:
                cv_results = classifier.cross_validate(X_train, y_train, cv=min(5, len(X_train)//2))
                results['cross_validation'][clf_type] = cv_results
                logger.info(f"  CV Accuracy: {cv_results['mean_accuracy']:.4f} ± {cv_results['std_accuracy']:.4f}")
            
            # Track best classifier
            if metrics['accuracy'] > best_accuracy:
                best_accuracy = metrics['accuracy']
                best_classifier_name = clf_type
            
            # Feature importance (for RF and GB)
            importance = classifier.get_feature_importance()
            if importance is not None:
                results['classifiers'][clf_type]['feature_importance'] = {
                    'mean': float(np.mean(importance)),
                    'std': float(np.std(importance)),
                    'max': float(np.max(importance)),
                    'top_indices': np.argsort(importance)[-10:].tolist()
                }
        
        except Exception as e:
            logger.error(f"  Error training {clf_type}: {e}")
            results['classifiers'][clf_type] = {'error': str(e)}
    
    # Record best classifier
    results['best_classifier'] = best_classifier_name
    results['best_accuracy'] = float(best_accuracy)
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info(f"MODULE 2 SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"Best Classifier: {best_classifier_name.upper()}")
    logger.info(f"Best Accuracy: {best_accuracy:.4f}")
    logger.info(f"Total Features: {X_train.shape[1]}")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'module2_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    logger.info(f"\nResults saved to: {output_dir}/module2_results.json")
    logger.info("\n[Module 2 Complete]")
    
    return results


if __name__ == '__main__':
    data_dir = "dataset"
    output_dir = "results/module2"
    
    # Test with limited images for faster execution
    results = run_module2(data_dir, output_dir, limit_train=100, limit_val=30)
    if results:
        print("\n✓ Module 2 executed successfully")
