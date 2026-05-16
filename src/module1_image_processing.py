"""
RDD2022 Road Damage Detection - Enhanced Research Pipeline
Module 1: Foundations of Vision and Image Analysis
===============================================================================
Enhanced with:
- Multiple noise models (Gaussian, Salt & Pepper, Speckle, Poisson, Motion Blur)
- Advanced restoration techniques (NLM, Bilateral, Wiener, Morphological)
- Comprehensive edge detection (Canny, Sobel, Prewitt, Laplacian, LoG, Roberts, Scharr)
- Frequency domain analysis (FFT, DFT filtering)
- Morphological operations for road damage detection
- Image quality metrics (PSNR, SSIM, MSE, BRISQUE-like)
- Histogram analysis and equalization methods
- Geometric transformations with analysis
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
from scipy import stats, ndimage
from scipy.fftpack import fft2, ifft2, fftshift
from skimage.metrics import structural_similarity as ssim
from skimage.restoration import denoise_nl_means, estimate_sigma
from skimage.morphology import disk, square, opening, closing, erosion, dilation
from skimage.filters import threshold_otsu, sobel as sk_sobel
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NoiseModel:
    """
    Comprehensive Noise Modeling for Real-World Visual Degradation
    Simulates various types of noise encountered in road imaging scenarios
    """
    
    @staticmethod
    def add_gaussian_noise(img, mean=0, sigma=25):
        """Add Gaussian noise - common in low-light conditions"""
        noise = np.random.normal(mean, sigma, img.shape).astype(np.float32)
        noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return noisy
    
    @staticmethod
    def add_salt_pepper_noise(img, amount=0.05):
        """Add salt and pepper (impulse) noise - simulates sensor defects"""
        noisy = img.copy()
        num_salt = int(amount * img.size * 0.5)
        num_pepper = int(amount * img.size * 0.5)
        
        # Salt (white pixels)
        coords = [np.random.randint(0, i-1, num_salt) for i in img.shape[:2]]
        noisy[coords[0], coords[1]] = 255
        
        # Pepper (black pixels)
        coords = [np.random.randint(0, i-1, num_pepper) for i in img.shape[:2]]
        noisy[coords[0], coords[1]] = 0
        
        return noisy
    
    @staticmethod
    def add_speckle_noise(img, variance=0.1):
        """Add speckle (multiplicative) noise - common in radar/sonar images"""
        noise = np.random.randn(*img.shape) * variance
        noisy = img + img * noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    @staticmethod
    def add_poisson_noise(img):
        """Add Poisson noise - models photon counting in sensors"""
        # Scale to positive values for Poisson distribution
        vals = len(np.unique(img))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(img.astype(np.float32) * vals / 255.0) / vals * 255
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    @staticmethod
    def add_motion_blur(img, kernel_size=15, angle=0):
        """Add motion blur - simulates camera movement during capture"""
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        # Rotate kernel for different angles
        if angle != 0:
            M = cv2.getRotationMatrix2D((kernel_size/2, kernel_size/2), angle, 1)
            kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        
        return cv2.filter2D(img, -1, kernel)
    
    @staticmethod
    def add_periodic_noise(img, frequency=10):
        """Add periodic noise - simulates interference patterns"""
        rows, cols = img.shape[:2]
        x = np.arange(cols)
        y = np.arange(rows)
        X, Y = np.meshgrid(x, y)
        
        # Create sinusoidal pattern
        pattern = 30 * np.sin(2 * np.pi * frequency * X / cols)
        
        if len(img.shape) == 3:
            pattern = np.stack([pattern] * 3, axis=-1)
        
        noisy = np.clip(img.astype(np.float32) + pattern, 0, 255).astype(np.uint8)
        return noisy


class ImageRestoration:
    """
    Advanced Image Restoration and Denoising Techniques
    Implements multiple filtering strategies for different noise types
    """
    
    @staticmethod
    def gaussian_filter(img, kernel_size=5):
        """Gaussian blur filtering - smooths image, reduces Gaussian noise"""
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
    
    @staticmethod
    def median_filter(img, kernel_size=5):
        """Median filtering - highly effective for salt & pepper noise"""
        return cv2.medianBlur(img, kernel_size)
    
    @staticmethod
    def bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
        """Bilateral filtering - edge-preserving smoothing"""
        return cv2.bilateralFilter(img, d, sigma_color, sigma_space)
    
    @staticmethod
    def nlm_denoise(img):
        """Non-local means denoising - state-of-the-art noise reduction"""
        try:
            img_float = img.astype(np.float32) / 255.0
            
            if len(img.shape) == 3:
                sigma_est = np.mean(estimate_sigma(img_float, channel_axis=-1))
                denoised = denoise_nl_means(img_float, h=1.15 * sigma_est, fast_mode=True,
                                           patch_size=5, patch_distance=6, channel_axis=-1)
            else:
                sigma_est = estimate_sigma(img_float)
                denoised = denoise_nl_means(img_float, h=1.15 * sigma_est, fast_mode=True,
                                           patch_size=5, patch_distance=6)
            
            return (denoised * 255).astype(np.uint8)
        except Exception:
            if len(img.shape) == 3:
                return cv2.bilateralFilter(img, 9, 75, 75)
            else:
                return cv2.bilateralFilter(img, 9, 75, 75)
    
    @staticmethod
    def morphological_filter(img, operation='open', kernel_size=5):
        """Morphological operations for noise removal and feature enhancement"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        if operation == 'open':
            return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        elif operation == 'close':
            return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        elif operation == 'gradient':
            return cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)
        elif operation == 'tophat':
            return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
        elif operation == 'blackhat':
            return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)
        else:
            return img
    
    @staticmethod
    def wiener_filter(img, noise_var=25):
        """Wiener filter for deconvolution - optimal for motion blur"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # FFT of image
        f = fft2(gray.astype(np.float64))
        f_shift = fftshift(f)
        
        # Simple Wiener filter in frequency domain
        power_spectrum = np.abs(f_shift) ** 2
        wiener = power_spectrum / (power_spectrum + noise_var)
        
        # Apply filter and inverse FFT
        filtered = f_shift * wiener
        f_ishift = fftshift(filtered)
        img_back = np.abs(ifft2(f_ishift))
        
        return np.clip(img_back, 0, 255).astype(np.uint8)
    
    @staticmethod
    def adaptive_threshold_filter(img, block_size=11, C=2):
        """Adaptive thresholding for crack detection enhancement"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block_size, C)


class FrequencyDomainAnalysis:
    """
    Frequency Domain Analysis for Road Damage Detection
    FFT-based filtering and spectral analysis
    """
    
    @staticmethod
    def compute_fft(img):
        """Compute FFT and return magnitude spectrum"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        return magnitude_spectrum, fshift
    
    @staticmethod
    def low_pass_filter(img, cutoff=30):
        """Low-pass filter - removes high-frequency noise"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create mask
        mask = np.zeros((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), cutoff, 1, -1)
        
        # Apply FFT and filter
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)
        fshift_filtered = fshift * mask
        
        # Inverse FFT
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        
        return np.clip(img_back, 0, 255).astype(np.uint8)
    
    @staticmethod
    def high_pass_filter(img, cutoff=30):
        """High-pass filter - enhances edges and cracks"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create inverse mask (high-pass)
        mask = np.ones((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), cutoff, 0, -1)
        
        # Apply FFT and filter
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)
        fshift_filtered = fshift * mask
        
        # Inverse FFT
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        
        return np.clip(img_back, 0, 255).astype(np.uint8)
    
    @staticmethod
    def band_pass_filter(img, low_cutoff=10, high_cutoff=50):
        """Band-pass filter - isolates specific frequency range"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create band-pass mask
        mask = np.zeros((rows, cols), np.uint8)
        cv2.circle(mask, (ccol, crow), high_cutoff, 1, -1)
        cv2.circle(mask, (ccol, crow), low_cutoff, 0, -1)
        
        # Apply FFT and filter
        f = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(f)
        fshift_filtered = fshift * mask
        
        # Inverse FFT
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        
        return np.clip(img_back, 0, 255).astype(np.uint8)


class HistogramAnalysis:
    """
    Histogram Analysis and Enhancement
    Statistical analysis of pixel distributions
    """
    
    @staticmethod
    def compute_histogram(img, bins=256):
        """Compute histogram for grayscale or color image"""
        if len(img.shape) == 3:
            histograms = {}
            colors = ('b', 'g', 'r')
            for i, color in enumerate(colors):
                hist = cv2.calcHist([img], [i], None, [bins], [0, 256])
                histograms[color] = hist.flatten()
            return histograms
        else:
            hist = cv2.calcHist([img], [0], None, [bins], [0, 256])
            return {'gray': hist.flatten()}
    
    @staticmethod
    def histogram_equalization(img):
        """Global histogram equalization"""
        if len(img.shape) == 3:
            # Convert to LAB and equalize L channel
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            return cv2.equalizeHist(img)
    
    @staticmethod
    def clahe(img, clip_limit=2.0, tile_size=(8, 8)):
        """Contrast Limited Adaptive Histogram Equalization"""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        
        if len(img.shape) == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            return clahe.apply(img)
    
    @staticmethod
    def compute_histogram_statistics(img):
        """Compute statistical measures from histogram"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        return {
            'mean': float(np.mean(gray)),
            'std': float(np.std(gray)),
            'median': float(np.median(gray)),
            'min': int(np.min(gray)),
            'max': int(np.max(gray)),
            'skewness': float(stats.skew(gray.flatten())),
            'kurtosis': float(stats.kurtosis(gray.flatten())),
            'entropy': float(-np.sum(gray/255 * np.log2(gray/255 + 1e-10)) / gray.size)
        }


class EdgeDetector:
    """
    Comprehensive Edge Detection Methods
    Multiple algorithms for detecting road cracks and damage boundaries
    """
    
    @staticmethod
    def canny_edges(img, low=50, high=150):
        """Canny edge detection - optimal for crack detection"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        return cv2.Canny(gray, low, high)
    
    @staticmethod
    def sobel_edges(img):
        """Sobel edge detection (gradient-based)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    @staticmethod
    def prewitt_edges(img):
        """Prewitt edge detection"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        kernelx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        kernely = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
        prewittx = cv2.filter2D(gray, cv2.CV_64F, kernelx)
        prewitty = cv2.filter2D(gray, cv2.CV_64F, kernely)
        magnitude = np.sqrt(prewittx**2 + prewitty**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    @staticmethod
    def laplacian_edges(img):
        """Laplacian edge detection (second derivative)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return np.uint8(np.clip(np.abs(laplacian), 0, 255))
    
    @staticmethod
    def log_edges(img, sigma=1.0):
        """Laplacian of Gaussian edge detection"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        log = cv2.Laplacian(blurred, cv2.CV_64F)
        return np.uint8(np.clip(np.abs(log), 0, 255))
    
    @staticmethod
    def roberts_edges(img):
        """Roberts cross edge detection"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        kernelx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        kernely = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        robertsx = cv2.filter2D(gray, cv2.CV_64F, kernelx)
        robertsy = cv2.filter2D(gray, cv2.CV_64F, kernely)
        magnitude = np.sqrt(robertsx**2 + robertsy**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    @staticmethod
    def scharr_edges(img):
        """Scharr edge detection - more accurate than Sobel"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        magnitude = np.sqrt(scharrx**2 + scharry**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    @staticmethod
    def zero_crossing_edges(img, sigma=1.0):
        """Zero-crossing edge detection"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
        
        # Find zero crossings
        zero_cross = np.zeros_like(laplacian)
        zero_cross[:-1, :] = np.logical_xor(laplacian[:-1, :] > 0, laplacian[1:, :] > 0)
        zero_cross[:, :-1] |= np.logical_xor(laplacian[:, :-1] > 0, laplacian[:, 1:] > 0)
        
        return (zero_cross * 255).astype(np.uint8)
    
    @staticmethod
    def multi_scale_edges(img, scales=[1, 2, 4]):
        """Multi-scale edge detection for different crack sizes"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        combined = np.zeros_like(gray, dtype=np.float64)
        for scale in scales:
            blurred = cv2.GaussianBlur(gray, (0, 0), scale)
            edges = cv2.Canny(blurred, 50, 150)
            combined += edges.astype(np.float64)
        
        combined = combined / len(scales)
        return np.uint8(np.clip(combined, 0, 255))


class ImageQualityMetrics:
    """
    Comprehensive Image Quality Assessment
    Metrics for evaluating restoration and processing quality
    """
    
    @staticmethod
    def compute_psnr(original, processed):
        """Peak Signal-to-Noise Ratio"""
        if original is None or processed is None:
            return None
        mse = np.mean((original.astype(float) - processed.astype(float)) ** 2)
        if mse == 0:
            return 100.0
        return 20 * np.log10(255.0 / np.sqrt(mse))
    
    @staticmethod
    def compute_ssim(original, processed):
        """Structural Similarity Index"""
        if original is None or processed is None:
            return None
        if len(original.shape) == 3:
            original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            processed_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        else:
            original_gray = original
            processed_gray = processed
        return ssim(original_gray, processed_gray, data_range=255)
    
    @staticmethod
    def compute_mse(original, processed):
        """Mean Squared Error"""
        if original is None or processed is None:
            return None
        return np.mean((original.astype(float) - processed.astype(float)) ** 2)
    
    @staticmethod
    def compute_mae(original, processed):
        """Mean Absolute Error"""
        if original is None or processed is None:
            return None
        return np.mean(np.abs(original.astype(float) - processed.astype(float)))
    
    @staticmethod
    def compute_ncc(original, processed):
        """Normalized Cross-Correlation"""
        if original is None or processed is None:
            return None
        orig_flat = original.flatten().astype(float)
        proc_flat = processed.flatten().astype(float)
        
        orig_norm = (orig_flat - np.mean(orig_flat)) / (np.std(orig_flat) + 1e-10)
        proc_norm = (proc_flat - np.mean(proc_flat)) / (np.std(proc_flat) + 1e-10)
        
        return np.mean(orig_norm * proc_norm)
    
    @staticmethod
    def compute_brisque_like(img):
        """BRISQUE-like blind image quality metric (simplified)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # Compute local mean and variance
        kernel_size = 7
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size ** 2)
        
        local_mean = cv2.filter2D(gray.astype(np.float64), -1, kernel)
        local_sq_mean = cv2.filter2D(gray.astype(np.float64) ** 2, -1, kernel)
        local_var = local_sq_mean - local_mean ** 2
        
        # Compute MSCN coefficients
        sigma = np.sqrt(np.maximum(local_var, 0)) + 1e-10
        mscn = (gray.astype(np.float64) - local_mean) / sigma
        
        # Features from MSCN
        return {
            'mean': float(np.mean(mscn)),
            'variance': float(np.var(mscn)),
            'skewness': float(stats.skew(mscn.flatten())),
            'kurtosis': float(stats.kurtosis(mscn.flatten())),
            'score': float(100 - abs(stats.skew(mscn.flatten())) * 10 - abs(stats.kurtosis(mscn.flatten())) * 5)
        }
    
    @staticmethod
    def compute_sharpness(img):
        """Compute image sharpness using Laplacian variance"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    
    @staticmethod
    def compute_contrast(img):
        """Compute image contrast (RMS contrast)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        return float(np.std(gray.astype(float)))


class ImageProcessor:
    """
    Enhanced Image Processing Pipeline for Road Damage Detection Research
    Comprehensive processing with noise modeling, restoration, and analysis
    """
    
    def __init__(self):
        self.results = {}
        self.noise_model = NoiseModel()
        self.restoration = ImageRestoration()
        self.edge_detector = EdgeDetector()
        self.freq_analysis = FrequencyDomainAnalysis()
        self.histogram = HistogramAnalysis()
        self.quality_metrics = ImageQualityMetrics()
        
    def load_image(self, path, size=(256, 256)):
        """Load and resize image efficiently"""
        try:
            img = cv2.imread(str(path))
            if img is None:
                return None
            return cv2.resize(img, size)
        except:
            return None
    
    def compute_psnr(self, original, processed):
        """Calculate PSNR metric"""
        return self.quality_metrics.compute_psnr(original, processed)
    
    def compute_ssim(self, original, processed):
        """Calculate SSIM metric"""
        return self.quality_metrics.compute_ssim(original, processed)
    
    def compute_mse(self, original, processed):
        """Calculate Mean Squared Error"""
        return self.quality_metrics.compute_mse(original, processed)
    
    def geometric_transform(self, img, transform_type='rotation', **kwargs):
        """Apply various geometric transformations"""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        if transform_type == 'rotation':
            angle = kwargs.get('angle', 15)
            scale = kwargs.get('scale', 0.9)
            M = cv2.getRotationMatrix2D(center, angle, scale)
            return cv2.warpAffine(img, M, (w, h))
        
        elif transform_type == 'affine':
            pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
            pts2 = np.float32([[10, 100], [200, 50], [100, 250]])
            M = cv2.getAffineTransform(pts1, pts2)
            return cv2.warpAffine(img, M, (w, h))
        
        elif transform_type == 'perspective':
            pts1 = np.float32([[56, 65], [200, 52], [28, 200], [200, 200]])
            pts2 = np.float32([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
            M = cv2.getPerspectiveTransform(pts1, pts2)
            return cv2.warpPerspective(img, M, (w, h))
        
        elif transform_type == 'flip_horizontal':
            return cv2.flip(img, 1)
        
        elif transform_type == 'flip_vertical':
            return cv2.flip(img, 0)
        
        elif transform_type == 'scale':
            scale = kwargs.get('scale', 1.5)
            return cv2.resize(img, None, fx=scale, fy=scale)
        
        else:
            return img
    
    def intensity_transform(self, img, method='clahe'):
        """Apply intensity transformations"""
        if method == 'clahe':
            return self.histogram.clahe(img)
        elif method == 'histogram':
            return self.histogram.histogram_equalization(img)
        elif method == 'gamma':
            gamma = 1.5
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 
                             for i in np.arange(0, 256)]).astype(np.uint8)
            return cv2.LUT(img, table)
        elif method == 'log':
            c = 255 / np.log(1 + np.max(img))
            log_img = c * np.log(1 + img.astype(np.float64))
            return np.uint8(np.clip(log_img, 0, 255))
        else:
            return img
    
    def process_single_image(self, img):
        """Process a single image with comprehensive techniques"""
        results = {}
        
        # ============ NOISE MODELING ============
        gaussian_noisy = self.noise_model.add_gaussian_noise(img)
        sp_noisy = self.noise_model.add_salt_pepper_noise(img)
        speckle_noisy = self.noise_model.add_speckle_noise(img)
        poisson_noisy = self.noise_model.add_poisson_noise(img)
        motion_blur = self.noise_model.add_motion_blur(img)
        
        # Store noise effects
        results['noise_effects'] = {
            'gaussian': {
                'psnr': float(self.compute_psnr(img, gaussian_noisy)),
                'ssim': float(self.compute_ssim(img, gaussian_noisy))
            },
            'salt_pepper': {
                'psnr': float(self.compute_psnr(img, sp_noisy)),
                'ssim': float(self.compute_ssim(img, sp_noisy))
            },
            'speckle': {
                'psnr': float(self.compute_psnr(img, speckle_noisy)),
                'ssim': float(self.compute_ssim(img, speckle_noisy))
            },
            'poisson': {
                'psnr': float(self.compute_psnr(img, poisson_noisy)),
                'ssim': float(self.compute_ssim(img, poisson_noisy))
            },
            'motion_blur': {
                'psnr': float(self.compute_psnr(img, motion_blur)),
                'ssim': float(self.compute_ssim(img, motion_blur))
            }
        }
        
        # ============ RESTORATION ============
        restored_gaussian = self.restoration.gaussian_filter(gaussian_noisy)
        restored_median = self.restoration.median_filter(gaussian_noisy)
        restored_bilateral = self.restoration.bilateral_filter(gaussian_noisy)
        restored_nlm = self.restoration.nlm_denoise(gaussian_noisy)
        restored_morph = self.restoration.morphological_filter(gaussian_noisy, 'open')
        
        results['restoration_metrics'] = {
            'gaussian_filter': {
                'psnr': float(self.compute_psnr(img, restored_gaussian)),
                'ssim': float(self.compute_ssim(img, restored_gaussian)),
                'mse': float(self.compute_mse(img, restored_gaussian))
            },
            'median_filter': {
                'psnr': float(self.compute_psnr(img, restored_median)),
                'ssim': float(self.compute_ssim(img, restored_median)),
                'mse': float(self.compute_mse(img, restored_median))
            },
            'bilateral_filter': {
                'psnr': float(self.compute_psnr(img, restored_bilateral)),
                'ssim': float(self.compute_ssim(img, restored_bilateral)),
                'mse': float(self.compute_mse(img, restored_bilateral))
            },
            'nlm_denoise': {
                'psnr': float(self.compute_psnr(img, restored_nlm)),
                'ssim': float(self.compute_ssim(img, restored_nlm)),
                'mse': float(self.compute_mse(img, restored_nlm))
            },
            'morphological': {
                'psnr': float(self.compute_psnr(img, restored_morph)),
                'ssim': float(self.compute_ssim(img, restored_morph)),
                'mse': float(self.compute_mse(img, restored_morph))
            }
        }
        
        # ============ EDGE DETECTION ============
        edges_canny = self.edge_detector.canny_edges(img)
        edges_sobel = self.edge_detector.sobel_edges(img)
        edges_prewitt = self.edge_detector.prewitt_edges(img)
        edges_laplacian = self.edge_detector.laplacian_edges(img)
        edges_log = self.edge_detector.log_edges(img)
        edges_roberts = self.edge_detector.roberts_edges(img)
        edges_scharr = self.edge_detector.scharr_edges(img)
        edges_multi = self.edge_detector.multi_scale_edges(img)
        
        results['edge_pixels'] = {
            'canny': int(np.sum(edges_canny > 0)),
            'sobel': int(np.sum(edges_sobel > 0)),
            'prewitt': int(np.sum(edges_prewitt > 0)),
            'laplacian': int(np.sum(edges_laplacian > 0)),
            'log': int(np.sum(edges_log > 0)),
            'roberts': int(np.sum(edges_roberts > 0)),
            'scharr': int(np.sum(edges_scharr > 0)),
            'multi_scale': int(np.sum(edges_multi > 0))
        }
        
        # ============ FREQUENCY DOMAIN ============
        magnitude_spectrum, _ = self.freq_analysis.compute_fft(img)
        low_pass = self.freq_analysis.low_pass_filter(img)
        high_pass = self.freq_analysis.high_pass_filter(img)
        
        results['frequency_analysis'] = {
            'spectrum_mean': float(np.mean(magnitude_spectrum)),
            'spectrum_std': float(np.std(magnitude_spectrum)),
            'low_pass_psnr': float(self.compute_psnr(img, cv2.cvtColor(low_pass, cv2.COLOR_GRAY2BGR) if len(img.shape) == 3 else low_pass)),
            'high_pass_mean': float(np.mean(high_pass))
        }
        
        # ============ HISTOGRAM ANALYSIS ============
        hist_stats = self.histogram.compute_histogram_statistics(img)
        results['histogram_statistics'] = hist_stats
        
        # ============ QUALITY METRICS ============
        results['quality_metrics'] = {
            'sharpness': self.quality_metrics.compute_sharpness(img),
            'contrast': self.quality_metrics.compute_contrast(img),
            'brisque_score': self.quality_metrics.compute_brisque_like(img)['score']
        }
        
        # ============ GEOMETRIC TRANSFORMS ============
        rotated = self.geometric_transform(img, 'rotation', angle=15, scale=0.9)
        results['geometric_psnr'] = float(self.compute_psnr(img, rotated))
        results['geometric_ssim'] = float(self.compute_ssim(img, rotated))
        
        return results
    
    def process_dataset(self, image_dir, limit=None):
        """Process dataset efficiently with comprehensive analysis"""
        image_files = sorted([f for f in Path(image_dir).glob('*.jpg') if f.is_file()])
        if limit:
            image_files = image_files[:limit]
        
        logger.info(f"Processing {len(image_files)} images...")
        
        results = []
        for img_path in tqdm(image_files, desc="Module 1 Processing"):
            original = self.load_image(img_path)
            if original is None:
                continue
            
            img_results = self.process_single_image(original)
            img_results['image'] = str(img_path.name)
            results.append(img_results)
        
        return results
    
    def generate_report(self, results, output_dir):
        """Generate comprehensive analysis report with all metrics"""
        if not results:
            return None
        
        # ============ RESTORATION STATISTICS ============
        restoration_stats = {}
        for method in ['gaussian_filter', 'median_filter', 'bilateral_filter', 'nlm_denoise', 'morphological']:
            psnr_values = [r['restoration_metrics'][method]['psnr'] for r in results if method in r['restoration_metrics']]
            ssim_values = [r['restoration_metrics'][method]['ssim'] for r in results if method in r['restoration_metrics']]
            mse_values = [r['restoration_metrics'][method]['mse'] for r in results if method in r['restoration_metrics']]
            
            if psnr_values:
                restoration_stats[method] = {
                    'psnr_mean': float(np.mean(psnr_values)),
                    'psnr_std': float(np.std(psnr_values)),
                    'psnr_min': float(np.min(psnr_values)),
                    'psnr_max': float(np.max(psnr_values)),
                    'ssim_mean': float(np.mean(ssim_values)),
                    'ssim_std': float(np.std(ssim_values)),
                    'mse_mean': float(np.mean(mse_values)),
                    'mse_std': float(np.std(mse_values))
                }
        
        # ============ NOISE EFFECT STATISTICS ============
        noise_stats = {}
        for noise_type in ['gaussian', 'salt_pepper', 'speckle', 'poisson', 'motion_blur']:
            psnr_values = [r['noise_effects'][noise_type]['psnr'] for r in results if noise_type in r.get('noise_effects', {})]
            ssim_values = [r['noise_effects'][noise_type]['ssim'] for r in results if noise_type in r.get('noise_effects', {})]
            
            if psnr_values:
                noise_stats[noise_type] = {
                    'psnr_mean': float(np.mean(psnr_values)),
                    'psnr_std': float(np.std(psnr_values)),
                    'ssim_mean': float(np.mean(ssim_values)),
                    'ssim_std': float(np.std(ssim_values))
                }
        
        # ============ EDGE DETECTION STATISTICS ============
        edge_stats = {}
        for method in ['canny', 'sobel', 'prewitt', 'laplacian', 'log', 'roberts', 'scharr', 'multi_scale']:
            edge_pixels = [r['edge_pixels'].get(method, 0) for r in results]
            if edge_pixels:
                edge_stats[method] = {
                    'mean': float(np.mean(edge_pixels)),
                    'std': float(np.std(edge_pixels)),
                    'min': int(np.min(edge_pixels)),
                    'max': int(np.max(edge_pixels))
                }
        
        # ============ HISTOGRAM STATISTICS ============
        hist_stats = {
            'mean': float(np.mean([r.get('histogram_statistics', {}).get('mean', 0) for r in results])),
            'std': float(np.mean([r.get('histogram_statistics', {}).get('std', 0) for r in results])),
            'skewness': float(np.mean([r.get('histogram_statistics', {}).get('skewness', 0) for r in results])),
            'kurtosis': float(np.mean([r.get('histogram_statistics', {}).get('kurtosis', 0) for r in results]))
        }
        
        # ============ QUALITY METRICS ============
        quality_stats = {
            'avg_sharpness': float(np.mean([r.get('quality_metrics', {}).get('sharpness', 0) for r in results])),
            'avg_contrast': float(np.mean([r.get('quality_metrics', {}).get('contrast', 0) for r in results])),
            'avg_brisque': float(np.mean([r.get('quality_metrics', {}).get('brisque_score', 0) for r in results]))
        }
        
        # ============ FREQUENCY ANALYSIS ============
        freq_stats = {
            'avg_spectrum_mean': float(np.mean([r.get('frequency_analysis', {}).get('spectrum_mean', 0) for r in results])),
            'avg_spectrum_std': float(np.mean([r.get('frequency_analysis', {}).get('spectrum_std', 0) for r in results]))
        }
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(results),
            'noise_effects': noise_stats,
            'restoration_techniques': restoration_stats,
            'edge_detection_methods': edge_stats,
            'histogram_statistics': hist_stats,
            'quality_metrics': quality_stats,
            'frequency_analysis': freq_stats,
            'geometric_transforms': {
                'psnr_mean': float(np.mean([r['geometric_psnr'] for r in results])),
                'ssim_mean': float(np.mean([r['geometric_ssim'] for r in results]))
            },
            'best_restoration_method': max(restoration_stats.keys(), 
                                          key=lambda x: restoration_stats[x]['psnr_mean']) if restoration_stats else 'N/A',
            'best_edge_detector': max(edge_stats.keys(),
                                     key=lambda x: edge_stats[x]['mean']) if edge_stats else 'N/A'
        }
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save detailed results
        with open(os.path.join(output_dir, 'module1_results.json'), 'w') as f:
            json.dump(report, f, indent=4)
        
        logger.info("Module 1 report generated")
        return report


class RoadDamageAnalyzer:
    """
    Specialized analyzer for road damage detection preprocessing
    Combines multiple techniques optimized for crack and pothole detection
    """
    
    def __init__(self):
        self.processor = ImageProcessor()
    
    def enhance_cracks(self, img):
        """Enhanced crack detection preprocessing"""
        # CLAHE for contrast enhancement
        enhanced = self.processor.histogram.clahe(img, clip_limit=3.0)
        
        # Convert to grayscale
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY) if len(enhanced.shape) == 3 else enhanced
        
        # Apply morphological top-hat for crack enhancement
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        
        # Threshold
        _, binary = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def detect_potholes(self, img):
        """Pothole detection preprocessing"""
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        # Apply bilateral filter to smooth while preserving edges
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Detect dark regions (potholes are usually darker)
        _, dark_regions = cv2.threshold(bilateral, 80, 255, cv2.THRESH_BINARY_INV)
        
        # Morphological closing to fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(dark_regions, cv2.MORPH_CLOSE, kernel)
        
        return closed
    
    def segment_damage(self, img):
        """Combined damage segmentation"""
        cracks = self.enhance_cracks(img)
        potholes = self.detect_potholes(img)
        
        # Combine both masks
        combined = cv2.bitwise_or(cracks, potholes)
        
        return combined, cracks, potholes
    
    def analyze_damage_region(self, img, mask):
        """Analyze detected damage regions"""
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        damage_info = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area > 100:  # Filter small regions
                x, y, w, h = cv2.boundingRect(cnt)
                perimeter = cv2.arcLength(cnt, True)
                circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                
                damage_info.append({
                    'id': i,
                    'area': int(area),
                    'bbox': [int(x), int(y), int(w), int(h)],
                    'perimeter': float(perimeter),
                    'circularity': float(circularity),
                    'aspect_ratio': float(w / h) if h > 0 else 0
                })
        
        return damage_info


def run_module1(data_dir, output_dir, limit=None):
    """Run enhanced Module 1 pipeline with comprehensive analysis"""
    logger.info("=" * 70)
    logger.info("MODULE 1: FOUNDATIONS OF VISION AND IMAGE ANALYSIS")
    logger.info("=" * 70)
    logger.info("Features: Noise Modeling, Restoration, Edge Detection, FFT Analysis")
    logger.info("=" * 70)
    
    processor = ImageProcessor()
    
    # Process training images
    train_dir = os.path.join(data_dir, 'train', 'images')
    if os.path.exists(train_dir):
        results = processor.process_dataset(train_dir, limit=limit)
        report = processor.generate_report(results, output_dir)
        
        logger.info(f"\n[Module 1 Complete]")
        logger.info(f"Processed: {len(results)} images")
        
        logger.info("\n" + "=" * 50)
        logger.info("NOISE EFFECTS ANALYSIS")
        logger.info("=" * 50)
        for noise_type, stats in report.get('noise_effects', {}).items():
            logger.info(f"  {noise_type:15s}: PSNR={stats['psnr_mean']:.2f}dB, SSIM={stats['ssim_mean']:.4f}")
        
        logger.info("\n" + "=" * 50)
        logger.info("RESTORATION PERFORMANCE (PSNR)")
        logger.info("=" * 50)
        for method, stats in report['restoration_techniques'].items():
            logger.info(f"  {method:20s}: {stats['psnr_mean']:.2f} ± {stats['psnr_std']:.2f} dB")
        
        logger.info("\n" + "=" * 50)
        logger.info("EDGE DETECTION (Average Pixels)")
        logger.info("=" * 50)
        for method, stats in report['edge_detection_methods'].items():
            logger.info(f"  {method:15s}: {stats['mean']:.0f} pixels")
        
        logger.info("\n" + "=" * 50)
        logger.info("IMAGE QUALITY METRICS")
        logger.info("=" * 50)
        logger.info(f"  Average Sharpness: {report['quality_metrics']['avg_sharpness']:.2f}")
        logger.info(f"  Average Contrast:  {report['quality_metrics']['avg_contrast']:.2f}")
        logger.info(f"  BRISQUE Score:     {report['quality_metrics']['avg_brisque']:.2f}")
        
        logger.info("\n" + "=" * 50)
        logger.info(f"Best Restoration Method: {report['best_restoration_method']}")
        logger.info(f"Best Edge Detector: {report['best_edge_detector']}")
        logger.info("=" * 50)
        
        return report
    else:
        logger.error(f"Dataset not found: {train_dir}")
        return None


if __name__ == '__main__':
    data_dir = "dataset"
    output_dir = "results/module1"
    
    # Test with limited images
    report = run_module1(data_dir, output_dir, limit=50)
    if report:
        print("\n✓ Module 1 executed successfully")
